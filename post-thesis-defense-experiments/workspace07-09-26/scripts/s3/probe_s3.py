#!/usr/bin/env python3
"""Per-layer linear probing on S3 state tracking (Li/Surya method).

For each decoder layer (and the embedding layer), fits logistic regression on
residual-stream activations taken at every action position across held-out
stories; reports accuracy for:
  - state probe (6-way: current permutation state after each action)
  - parity probe (2-way: state parity)

Conditions:
  vanilla  : plain SmolLM2-135M-Instruct (untrained baseline)
  ft       : full-FT S3-trained vanilla checkpoint
  reine    : frozen host + S3-trained MicroAdapter
  composed : frozen host + S3 MicroAdapter + persona MicroAdapter (Arm B —
             does persona steering distort the task circuit?)

Outputs per condition (into runs/run-s3-probe-<cond>/):
  probe_accuracy.csv, probe_curves.png, probe_summary.json
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s3lib import (HiddenCapture, PERMS, encode_story, load_base,
                   load_reine, load_vanilla, parity, setup_tokenizer,
                   states_after)

WORKSPACE = Path(__file__).resolve().parent.parent.parent


def resolve_model(cond, args, dev):
    """Return (forward_model, tok). forward_model is the module run through."""
    if cond == "vanilla":
        tok = setup_tokenizer()
        model = load_base(dtype=torch.float16, device=dev)
        model.resize_token_embeddings(len(tok))
        model.eval()
        return model, tok
    if cond == "ft":
        model, tok = load_vanilla(args.ft_dir, device=dev)
        model.eval()
        return model, tok
    if cond == "reine":
        wrapper, tok = load_reine(args.reine_ckpt, device=dev)
        wrapper.eval()
        return wrapper.base, tok
    if cond == "composed":
        # two DeepAdapterWrappers share ONE frozen host: S3 adapter hooks +
        # persona adapter hooks compose additively on the same blocks
        s3w, tok = load_reine(args.reine_ckpt, device=dev)
        host = s3w.base
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        import adapter as adapter_mod
        pers_ckpt = torch.load(args.persona_ckpt, map_location="cpu",
                               weights_only=False)
        pers_layers = pers_ckpt["target_layers"]
        pers2 = adapter_mod.DeepAdapterWrapper(
            base_model=host, tokenizer=tok, rank=16, alpha=16.0, dropout=0.0,
            target_layers=pers_layers,
            layer_scale_init={int(k): 1.0 for k in pers_layers},
            capture_layers=[],
        )
        pers2.load_state_dict(pers_ckpt["state"], strict=False)
        for p in pers2.adapters.parameters():
            p.data = p.data.float()
        for p in pers2.layer_scales.parameters():
            p.data = p.data.float()
        pers2.to(dev)
        pers2.eval()
        return host, tok
    raise ValueError(cond)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True,
                    choices=["vanilla", "ft", "reine", "composed"])
    ap.add_argument("--ft-dir", default="")
    ap.add_argument("--reine-ckpt", default="")
    ap.add_argument("--persona-ckpt", default="")
    ap.add_argument("--n-probe-stories", type=int, default=200)
    ap.add_argument("--story-len", type=int, default=100)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    out = Path(args.out_dir) if args.out_dir else \
        WORKSPACE / "runs" / f"run-s3-probe-{args.condition}"
    out.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    stories = [[tuple(rng.choice(PERMS)) for _ in range(args.story_len)]
               for _ in range(args.n_probe_stories)]

    dev = args.device
    model, tok = resolve_model(args.condition, args, dev)
    blocks = model.model.layers
    n_layers = len(blocks)
    cap = HiddenCapture(model)

    X_layers = {i: [] for i in range(n_layers)}
    X_embed_rows = []
    y_state, y_parity = [], []

    def emb_hook(_m, _i, output):
        emb_h[0] = output.detach()

    emb_h = [None]
    emb_handle = model.model.embed_tokens.register_forward_hook(emb_hook)

    with torch.no_grad():
        for acts in stories:
            ids = torch.tensor([encode_story(tok, acts)], device=dev)
            cap.clear()
            model(input_ids=ids)
            sts = states_after(acts)                      # [init, s1..sL]
            emb_h[0]  # populated by hook
            emb_np = emb_h[0][0].float().cpu().numpy()    # [L, H]
            for layer in range(n_layers):
                h = cap.cache[layer][0].float().cpu().numpy()
                for pos in range(len(acts)):
                    X_layers[layer].append(h[pos])
            for pos in range(len(acts)):
                s = sts[pos + 1]                          # state after act pos
                y_state.append(PERMS.index(s))
                y_parity.append(parity(s))
                X_embed_rows.append(emb_np[pos])

    cap.remove()
    emb_handle.remove()

    X_embed_rows = np.stack(X_embed_rows)
    y_state = np.array(y_state)
    y_parity = np.array(y_parity)
    H = len(y_state)
    split = max(1, int(H * 0.8))
    print(f"[probe:{args.condition}] {H} samples, {n_layers} layers, "
          f"train/test {split}/{H - split}")

    from sklearn.linear_model import LogisticRegression

    def probe_acc(X, y):
        clf = LogisticRegression(max_iter=5000)
        clf.fit(X[:split], y[:split])
        return clf.score(X[split:], y[split:])

    rows = []
    sa = probe_acc(X_embed_rows, y_state)
    pa = probe_acc(X_embed_rows, y_parity)
    rows.append(("embed", sa, pa))
    print(f"  embed : state {sa:.3f} parity {pa:.3f}")
    for layer in range(n_layers):
        Xl = np.stack(X_layers[layer])
        sa = probe_acc(Xl, y_state)
        pa = probe_acc(Xl, y_parity)
        rows.append((layer, sa, pa))
        print(f"  layer {layer:>2}: state {sa:.3f} parity {pa:.3f}")

    with open(out / "probe_accuracy.csv", "w", encoding="utf-8") as f:
        f.write("layer,state_acc,parity_acc\n")
        for name, sa, pa in rows:
            f.write(f"{name},{sa:.4f},{pa:.4f}\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [str(r[0]) for r in rows]
    sas = [r[1] for r in rows]
    pas = [r[2] for r in rows]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(names, sas, marker="o", label="state (6-way)")
    ax.plot(names, pas, marker="s", label="parity (2-way)")
    ax.set_xlabel("layer (embed + 0..29)")
    ax.set_ylabel("probe accuracy")
    ax.set_title(f"S3 state-tracking probes — {args.condition}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "probe_curves.png", dpi=130)

    (out / "probe_summary.json").write_text(json.dumps({
        "condition": args.condition,
        "state_acc": {str(r[0]): r[1] for r in rows},
        "parity_acc": {str(r[0]): r[2] for r in rows},
        "n_samples": H, "n_stories": args.n_probe_stories,
        "story_len": args.story_len, "seed": args.seed,
    }, indent=1))
    print(f"[probe:{args.condition}] wrote results to {out}")


if __name__ == "__main__":
    main()

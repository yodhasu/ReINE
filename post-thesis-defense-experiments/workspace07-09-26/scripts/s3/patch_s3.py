#!/usr/bin/env python3
"""Activation patching on S3 minimal pairs (Li/Surya method, hook replica).

Minimal pairs: two stories differing ONLY at action 0.
  clean run    = alt story (action 0 differs)      -> "new" logits
  corrupt run  = base story                        -> "base" logits
  patched run  = corrupt forward with ONE hook that replaces layer-l's
                  representation at position 0 with the clean run's value.

For each action position j, target = clean story's state-after-action-j
token (spaced perm token). NLD(l, j) = (patched − base) / (new − base),
clipped to [0, 1], on the target-token logit. Averaged over pairs:
  - nld_heatmap.png : mean NLD, rows = patch source (embed..29), cols = j
  - patch_layer_means.csv : per-layer mean NLD (final position + all-pos mean)
  - patch_summary.json

Patch source "-1" = embedding output at position 0.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s3lib import (HiddenCapture, PERMS, PERM_STR, encode_story, load_base,
                   load_reine, load_vanilla, setup_tokenizer, states_after)

WORKSPACE = Path(__file__).resolve().parent.parent.parent


def resolve_model(cond, args, dev):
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


def perm_logits(out, tok, T):
    """[T, 6] next-state (spaced) perm-token logits from a forward output."""
    ids = [tok.convert_tokens_to_ids(f" {p}") for p in PERM_STR]
    ids = torch.tensor([i for i in ids if i is not None and i >= 0],
                       device=out.logits.device)
    return out.logits[0, :, ids].float().cpu()          # [T, 6]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True,
                    choices=["vanilla", "ft", "reine", "composed"])
    ap.add_argument("--ft-dir", default="")
    ap.add_argument("--reine-ckpt", default="")
    ap.add_argument("--persona-ckpt", default="")
    ap.add_argument("--n-pairs", type=int, default=20)
    ap.add_argument("--story-len", type=int, default=100)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    out = Path(args.out_dir) if args.out_dir else \
        WORKSPACE / "runs" / f"run-s3-patch-{args.condition}"
    out.mkdir(parents=True, exist_ok=True)

    dev = args.device
    model, tok = resolve_model(args.condition, args, dev)
    blocks = model.model.layers
    n_layers = len(blocks)
    cap = HiddenCapture(model)
    rng = random.Random(args.seed)

    spaced_ids = {p: tok.convert_tokens_to_ids(f" {p}") for p in PERM_STR}

    # minimal pairs: differ only at action 0
    pairs = []
    for _ in range(args.n_pairs):
        acts = [tuple(rng.choice(PERMS)) for _ in range(args.story_len)]
        alt0 = rng.choice([p for p in PERMS if p != acts[0]])
        pairs.append((acts, [alt0] + acts[1:]))

    L = args.story_len
    # patch sources: -1 (embed) .. n_layers-1
    sources = list(range(-1, n_layers))
    # NLD[source, j] accumulators
    nld_sum = np.zeros((len(sources), L))
    nld_cnt = np.zeros((len(sources), L))

    for base_acts, alt_acts in pairs:
        base_ids = torch.tensor([encode_story(tok, base_acts)], device=dev)
        alt_ids = torch.tensor([encode_story(tok, alt_acts)], device=dev)
        # target per position j: clean state after action j (spaced token)
        clean_states = states_after(alt_acts)[1:]          # [s1..sL]
        tgt_idx = [PERMS.index(s) for s in clean_states]   # index into PERM order

        # clean run
        cap.clear()
        with torch.no_grad():
            new_lg = perm_logits(model(input_ids=alt_ids), tok, L)
        clean_h = {i: cap.cache[i][0].clone() for i in range(n_layers)}

        # corrupt run
        with torch.no_grad():
            base_lg = perm_logits(model(input_ids=base_ids), tok, L)

        # NLD denominators per position
        new_t = np.array([new_lg[j, tgt_idx[j]].item() for j in range(L)])
        base_t = np.array([base_lg[j, tgt_idx[j]].item() for j in range(L)])
        denom = new_t - base_t
        ok = np.abs(denom) > 1e-3                            # avoid /0 blowups

        # patched runs, one per patch source
        for si, src in enumerate(sources):
            if src == -1:
                clean_val = None  # embed: capture from clean forward? embed
                # rerun clean with embed capture
                # (cheap: reuse alt_ids forward, capture embed via hook)
                pass

        # embed capture via one-off hook on the clean run
        emb_store = {}

        def emb_hook(_m, _i, o):
            emb_store["h"] = o.detach().clone()

        h_emb = model.model.embed_tokens.register_forward_hook(emb_hook)
        with torch.no_grad():
            model(input_ids=alt_ids)
        h_emb.remove()
        clean_emb = emb_store["h"]              # [1, T, H]

        for si, src in enumerate(sources):
            if src == -1:
                patch_val = clean_emb[0, 0]
                target_module = model.model.embed_tokens
            else:
                patch_val = clean_h[src][0, 0]
                target_module = blocks[src]

            def make_patch(val):
                def hook(_m, _i, output):
                    if isinstance(output, tuple):
                        h = output[0]
                        h = h.clone()
                        h[:, 0] = val.to(h.dtype)
                        return (h,) + tuple(output[1:])
                    h = output.clone()
                    h[:, 0] = val.to(h.dtype)
                    return h
                return hook

            ph = target_module.register_forward_hook(make_patch(patch_val))
            with torch.no_grad():
                patched_lg = perm_logits(model(input_ids=base_ids), tok, L)
            ph.remove()

            patched_t = np.array(
                [patched_lg[j, tgt_idx[j]].item() for j in range(L)])
            nld = np.where(
                ok,
                np.clip((patched_t - base_t) / np.where(ok, denom, 1.0), 0, 1),
                0.0)
            nld_sum[si] += nld
            nld_cnt[si] += 1

    mean_nld = nld_sum / np.maximum(nld_cnt, 1)             # [S, L]

    # CSV: per-source mean at final position + overall mean
    with open(out / "patch_layer_means.csv", "w", encoding="utf-8") as f:
        f.write("patch_source,nld_final,nld_mean_all_positions\n")
        for si, src in enumerate(sources):
            f.write(f"{src if src >= 0 else 'embed'},"
                    f"{mean_nld[si, -1]:.4f},{mean_nld[si].mean():.4f}\n")

    # heatmap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 7))
    im = ax.imshow(mean_nld, aspect="auto", cmap="viridis",
                   vmin=0, vmax=1, origin="upper")
    ax.set_yticks(range(len(sources)))
    ax.set_yticklabels(["embed"] + [str(i) for i in range(n_layers)])
    ax.set_xlabel("read position (action index j)")
    ax.set_ylabel("patch source (layer, pos 0)")
    ax.set_title(f"NLD heatmap — patch layer × read position — {args.condition}")
    fig.colorbar(im, ax=ax, label="mean NLD")
    fig.tight_layout()
    fig.savefig(out / "nld_heatmap.png", dpi=130)

    (out / "patch_summary.json").write_text(json.dumps({
        "condition": args.condition,
        "n_pairs": args.n_pairs, "story_len": L, "seed": args.seed,
        "nld_final": {str(s if s >= 0 else "embed"):
                      round(float(mean_nld[si, -1]), 4)
                      for si, s in enumerate(sources)},
        "nld_mean": {str(s if s >= 0 else "embed"):
                     round(float(mean_nld[si].mean()), 4)
                     for si, s in enumerate(sources)},
    }, indent=1))
    print(f"[patch:{args.condition}] wrote results to {out}")
    print("top-5 final-position NLD sources:")
    order = np.argsort(-mean_nld[:, -1])[:5]
    for si in order:
        print(f"  {sources[si] if sources[si] >= 0 else 'embed'}: "
              f"{mean_nld[si, -1]:.3f}")

    cap.remove()


if __name__ == "__main__":
    main()

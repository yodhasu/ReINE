#!/usr/bin/env python3
"""S3 permutation-task trainer — vanilla (full-FT) vs ReINE (frozen + adapters).

Two arms, identical data/optimizer/epochs:
  --arm vanilla : all params trainable, fp32 (full fine-tune reference circuit)
  --arm reine   : host FROZEN in fp16; MicroAdapter rank16/alpha16 on bands
                  [0-4][12-16][25-29] + layer scales (fp32, as in persona
                  training). The ONLY host-side trainable tensors are the 12
                  added perm-token embedding rows (tied lm_head requires it),
                  updated via fp32 master copy + manual AdamW outside the main
                  optimizer so frozen rows are never weight-decayed.

Supervision: direct_state — logits at action i predict state after action i
(shifted-CE pairing: labels[j] = state after acts[j-1], incl. init at j=0).
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s3lib import (PERMS, encode_story, encode_states, load_base,
                   setup_tokenizer, states_after)

WORKSPACE = Path(__file__).resolve().parent.parent.parent


def make_stories(n_stories, story_len, seed):
    rng = random.Random(seed)
    return [[tuple(rng.choice(PERMS)) for _ in range(story_len)]
            for _ in range(n_stories)]


def collate(batch, tok):
    input_ids, labels = [], []
    for acts in batch:
        ids = encode_story(tok, acts)
        # labels[j] = state after acts[j-1] (j=0 -> init state). Under HF's
        # shifted CE (logits[i] vs labels[i+1]) position i is then supervised
        # to the state after act_i — the source's direct_state construction.
        sids = encode_states(tok, states_after(acts)[:-1])
        input_ids.append(torch.tensor(ids, dtype=torch.long))
        labels.append(torch.tensor(sids, dtype=torch.long))
    pad = tok.pad_token_id
    L = max(x.numel() for x in input_ids)
    ii = torch.full((len(batch), L), pad, dtype=torch.long)
    ll = torch.full((len(batch), L), -100, dtype=torch.long)
    am = torch.zeros((len(batch), L), dtype=torch.long)
    for i, (a, b) in enumerate(zip(input_ids, labels)):
        ii[i, : a.numel()] = a
        ll[i, : b.numel()] = b
        am[i, : a.numel()] = 1
    return {"input_ids": ii, "labels": ll, "attention_mask": am}


def manual_adamw_rows(master, m, v, g, lr, wd, b1=0.9, b2=0.999, eps=1e-8, t=1):
    """fp32 master-copy AdamW for the new embedding rows only."""
    m.mul_(b1).add_(g, alpha=1 - b1)
    v.mul_(b2).addcmul_(g, g, value=1 - b2)
    mhat = m / (1 - b1 ** t)
    vhat = v / (1 - b2 ** t)
    master.add_(-(lr * (mhat / (vhat.sqrt() + eps) + wd * master)))


def train(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed); random.seed(args.seed)
    tok = setup_tokenizer()

    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = WORKSPACE / "runs" / run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    rows = make_stories(args.n_stories, args.story_len, args.seed)
    n_train = int(len(rows) * 0.9)
    train_rows, val_rows = rows[:n_train], rows[n_train:]

    if args.arm == "reine":
        # fp32 host: the fp16 variant diverges on this task (adapter deltas
        # grow while loss sits on the uniform plateau until activations
        # overflow fp16 -> NaN; observed step 109 @ lr 1e-3, step 23 @ 5e-3).
        # fp32 removes the overflow class; 135M fits easily.
        base = load_base(dtype=torch.float32, device=dev)
        n_base = base.get_input_embeddings().num_embeddings      # 49152
        base.resize_token_embeddings(len(tok))
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from adapter import DeepAdapterWrapper
        if args.bands == "persona":
            bands = [0, 1, 2, 3, 4, 12, 13, 14, 15, 16, 25, 26, 27, 28, 29]
        elif args.bands == "all":
            bands = list(range(30))
        elif args.bands == "upper-only":
            bands = [25, 26, 27, 28, 29]
        elif args.bands == "shifted-upper":
            # proportional-depth control: same 5/5/5 geometry, upper band
            # dropped from [25-29] to [21-25] (review Q7)
            bands = [0, 1, 2, 3, 4, 12, 13, 14, 15, 16, 21, 22, 23, 24, 25]
        model = DeepAdapterWrapper(
            base_model=base, tokenizer=tok, rank=16, alpha=16.0, dropout=0.1,
            target_layers=bands, layer_scale_init={i: 1.0 for i in bands},
        ).to(dev)
        for p in model.base.parameters():
            p.requires_grad = False
        emb = model.base.model.embed_tokens.weight
        emb.requires_grad_(True)          # grads flow, but consumed manually
        opt_params = [p for p in model.parameters() if p.requires_grad and p is not emb]
        n_adapter = sum(p.numel() for p in opt_params)
        n_new = len(tok) - n_base
        rows_master = emb.detach()[n_base:].float().clone()
        rm, rv = torch.zeros_like(rows_master), torch.zeros_like(rows_master)
        print(f"[reine] adapters+scales {n_adapter:,} + {n_new} embed rows "
              f"({n_new * emb.shape[1]:,}) trainable; host frozen")
    else:
        base = load_base(dtype=torch.float32, device=dev)
        n_base = base.get_input_embeddings().num_embeddings
        base.resize_token_embeddings(len(tok))
        model = base
        for p in model.parameters():
            p.requires_grad_(True)
        opt_params = [p for p in model.parameters() if p.requires_grad]
        emb = None
        print(f"[vanilla] all params trainable: {sum(p.numel() for p in opt_params):,}")

    opt = torch.optim.AdamW(opt_params, lr=args.lr, weight_decay=0.01)

    dl = DataLoader(train_rows, batch_size=args.batch_size, shuffle=True,
                    collate_fn=lambda b: collate(b, tok))
    vd = DataLoader(val_rows, batch_size=args.batch_size, shuffle=False,
                    collate_fn=lambda b: collate(b, tok))

    MICRO = args.micro_batch          # grad accumulation: batch 64 = 4×16
    total_steps = args.epochs * len(dl)
    sched = None
    if args.schedule != "none":
        import math as _math
        warm = max(1, args.warmup_steps)

        def lr_lambda(step):
            if step < warm:
                return step / warm
            p = (step - warm) / max(1, total_steps - warm)
            return 0.1 + 0.45 * (1.0 + _math.cos(_math.pi * p))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    history = []
    step = adam_t = 0
    t0 = time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        for batch in dl:
            step += 1
            opt.zero_grad(set_to_none=True)
            if args.arm == "reine" and emb is not None and emb.grad is not None:
                emb.grad = None
            B = batch["input_ids"].size(0)
            # ── micro-batch forward/backward with grad accumulation ──────
            # (full-batch materializes a [B*T, 49k] fp32 CE graph → OOM on 8GB)
            step_loss = 0.0
            for lo in range(0, B, MICRO):
                hi = min(lo + MICRO, B)
                mb = {k: v[lo:hi].to(dev) for k, v in batch.items()}
                out = model(input_ids=mb["input_ids"],
                            attention_mask=mb["attention_mask"])
                logits = out.logits[:, :-1].contiguous().float()
                labels = mb["labels"][:, 1:].contiguous()
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                       labels.view(-1), ignore_index=-100)
                if not torch.isfinite(loss):
                    print(f"[FATAL] loss NaN/Inf at step {step} — dumping batch")
                    torch.save({k: v.cpu() for k, v in mb.items()},
                               run_dir / "nan_batch.pt")
                    sys.exit(3)
                (loss * ((hi - lo) / B)).backward()
                step_loss += loss.item() * (hi - lo) / B
            torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
            opt.step()
            if sched is not None:
                sched.step()
            if args.arm == "reine" and emb is not None and emb.grad is not None:
                adam_t += 1
                g = emb.grad[n_base:].float().clone()
                manual_adamw_rows(rows_master, rm, rv, g, args.lr, 0.01, t=adam_t)
                with torch.no_grad():
                    emb.data[n_base:] = rows_master.to(emb.dtype)
                emb.grad = None
            if step % 50 == 0:
                print(f"e{epoch+1} s{step} loss={step_loss:.4f}")
                history.append({"step": step, "loss": step_loss})

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for vb in vd:
                B = vb["input_ids"].size(0)
                for lo in range(0, B, MICRO):
                    hi = min(lo + MICRO, B)
                    mb = {k: v[lo:hi].to(dev) for k, v in vb.items()}
                    out = model(input_ids=mb["input_ids"],
                                attention_mask=mb["attention_mask"])
                    logits = out.logits[:, :-1]
                    lab = mb["labels"][:, 1:]
                    mask = lab != -100
                    pred = logits.argmax(-1)
                    correct += ((pred == lab) & mask).sum().item()
                    total += mask.sum().item()
        acc = correct / max(total, 1)
        print(f"epoch {epoch+1} val next-state acc = {acc:.4f}")
        history.append({"epoch": epoch + 1, "val_acc": acc})
        (run_dir / "history.json").write_text(json.dumps(history, indent=1))

    wall = time.perf_counter() - t0
    meta = {"arm": args.arm, "lr": args.lr, "epochs": args.epochs,
            "batch_size": args.batch_size, "story_len": args.story_len,
            "n_stories": args.n_stories, "seed": args.seed,
            "trainable_params": (n_adapter + n_new * emb.shape[1])
            if args.arm == "reine" else sum(p.numel() for p in opt_params),
            "wall_seconds": wall, "final_val_acc": acc}
    (run_dir / "train_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))

    if args.arm == "reine":
        trainable_keys = {n for n, p in model.named_parameters()
                          if p.requires_grad and p is not emb}
        state = {k: v for k, v in model.state_dict().items()
                 if k in trainable_keys}
        torch.save({
            "state": state,
            "cfg": {"adapter": {"rank": 16, "alpha": 16.0}},
            "target_layers": bands,
            "s3_embed_rows": rows_master.cpu(),
            "n_base": n_base,
        }, run_dir / "adapter_final.pt")
    else:
        model.save_pretrained(run_dir)
        tok.save_pretrained(run_dir)
    print(f"[done] saved to {run_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["vanilla", "reine"], required=True)
    ap.add_argument("--bands", choices=["persona", "all", "upper-only",
                                        "shifted-upper"],
                    default="persona")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--n-stories", type=int, default=5000)
    ap.add_argument("--story-len", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--micro-batch", type=int, default=16)
    ap.add_argument("--schedule", choices=["none", "warmup-cosine"], default="none")
    ap.add_argument("--warmup-steps", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    train(ap.parse_args())

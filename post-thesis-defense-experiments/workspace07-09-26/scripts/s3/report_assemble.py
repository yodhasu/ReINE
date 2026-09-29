#!/usr/bin/env python3
"""Assemble §5 results tables/figures for the research report from run JSONs.

Reads (story-len-25 final recipe):
  runs/run-s3-vanilla-v3/train_meta.json        (ft arm)
  runs/run-s3-reine-v3/train_meta.json          (reine arm)
  runs/run-s3-probe-{vanilla25,ft25,reine25,composed25}/probe_summary.json
  runs/run-s3-patch-{vanilla25,ft25,reine25,composed25}/patch_summary.json
Emits (workspace root):
  report_tables.md, probe_overlay.png, patch_overlay.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WS = Path(__file__).resolve().parent.parent.parent
RUNS = WS / "runs"

CONDS = ["vanilla25", "ft25", "reine25", "composed25"]
SHORT = {"vanilla25": "vanilla", "ft25": "ft", "reine25": "reine",
         "composed25": "composed"}
LABEL = {"vanilla25": "Vanilla host (untrained)", "ft25": "Full-FT (S3)",
         "reine25": "ReINE (S3 adapter)", "composed25": "ReINE S3 + persona"}


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main():
    out = []
    out.append("## 5.1 S3 task learning\n")
    for arm, d in [("ft", "run-s3-vanilla-v3"), ("reine", "run-s3-reine-v3")]:
        try:
            m = load(RUNS / d / "train_meta.json")
            out.append(f"- **{arm}**: final val next-state acc "
                       f"**{m['final_val_acc']:.4f}**, {m['epochs']} epochs, "
                       f"lr {m['lr']}, {m['n_stories']} stories × "
                       f"{m['story_len']} actions, "
                       f"{m.get('wall_seconds', 0)/60:.1f} min, "
                       f"trainable {m['trainable_params']:,}")
        except FileNotFoundError:
            out.append(f"- {arm}: run incomplete")

    out.append("\n## 5.2 Probe accuracy — state 6-way / parity 2-way\n")
    out.append("| layer | " + " | ".join(LABEL[c] for c in CONDS) + " |")
    out.append("|" + "---|" * (len(CONDS) + 1))
    probes = {}
    for c in CONDS:
        try:
            probes[c] = load(RUNS / f"run-s3-probe-{c}" / "probe_summary.json")
        except FileNotFoundError:
            probes[c] = None
    layers = ["embed"] + [str(i) for i in range(30)]
    for L in layers:
        row = [L]
        for c in CONDS:
            if probes[c]:
                row.append(f"{probes[c]['state_acc'].get(L, float('nan')):.3f}"
                           f" / {probes[c]['parity_acc'].get(L, float('nan')):.3f}")
            else:
                row.append("—")
        out.append("| " + " | ".join(row) + " |")

    out.append("\n## 5.3 Patching — final-position NLD by patch source\n")
    out.append("| patch source | " + " | ".join(LABEL[c] for c in CONDS) + " |")
    out.append("|" + "---|" * (len(CONDS) + 1))
    patches = {}
    for c in CONDS:
        try:
            patches[c] = load(RUNS / f"run-s3-patch-{c}" / "patch_summary.json")
        except FileNotFoundError:
            patches[c] = None
    for L in layers:
        row = [L]
        for c in CONDS:
            if patches[c]:
                v = patches[c]["nld_final"].get(L)
                row.append(f"{v:.3f}" if v is not None else "—")
            else:
                row.append("—")
        out.append("| " + " | ".join(row) + " |")

    (WS / "report_tables.md").write_text("\n".join(out), encoding="utf-8")

    xs = list(range(len(layers)))
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for c in CONDS:
        if probes[c]:
            ys = [probes[c]["state_acc"].get(L) for L in layers]
            ax.plot(xs, ys, marker="o", ms=3, label=LABEL[c])
    ax.axhline(1 / 6, color="gray", ls="--", lw=0.8, label="chance (1/6)")
    ax.set_xticks(xs[::3]); ax.set_xticklabels(layers[::3])
    ax.set_xlabel("layer"); ax.set_ylabel("state probe accuracy")
    ax.set_title("Per-layer state probes — all conditions (story-len 25)")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(WS / "probe_overlay.png", dpi=130)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for c in CONDS:
        if patches[c]:
            ys = [patches[c]["nld_final"].get(L) for L in layers]
            ax.plot(xs, ys, marker="o", ms=3, label=LABEL[c])
    ax.set_xticks(xs[::3]); ax.set_xticklabels(layers[::3])
    ax.set_xlabel("patch source layer"); ax.set_ylabel("final-position NLD")
    ax.set_title("Patching — NLD by patch source — all conditions (story-len 25)")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(WS / "patch_overlay.png", dpi=130)

    print("wrote report_tables.md, probe_overlay.png, patch_overlay.png")
    for c in CONDS:
        if probes[c]:
            best = max(probes[c]["state_acc"].items(), key=lambda kv: kv[1])
            bp = max(probes[c]["parity_acc"].items(), key=lambda kv: kv[1])
            print(f"  {SHORT[c]}: best state probe {best[1]:.3f} @ {best[0]}"
                  f" | best parity {bp[1]:.3f} @ {bp[0]}")


if __name__ == "__main__":
    main()

# ReINE (Residual Information Network Editing)

> **Quick Summary:** ReINE is a decoupled, non-destructive runtime intervention layer for frozen causal language models. Tiny trainable low-rank **MicroAdapters** (`~0.03%–0.21%` parameters) hook directly into the Transformer residual stream — host weights stay strictly frozen ($\nabla \Theta_{\text{host}} = 0$), and an optional binary runtime gate (`gate_fn`) keeps the adapter silent outside its target regime.

**Authors:** [Alethea Agung Yodha Pratama](https://github.com/yodhasu) · [Collin Kliveson](https://github.com/Hood8833) · [Azka Dhafin Elhan](https://github.com/azdhafin) · Hidayaturrahman

---

## Author's Note (Read This First)

This repository started as my undergraduate thesis at BINUS University (accepted & presented at **ICIMTECH 2026**). Instead of stopping after defense, I kept stress-testing and trying to debunk my own paper — overturning several early assumptions, reframing ReINE into a Master's-level 4-pillar research arc, and documenting every win, bug, and negative result directly inside this repository (we no longer use an external Notion diary).

Start here to follow the full story without digging through raw dumps:
- **[`TIMELINE.md`](TIMELINE.md)** — Complete chronological experiment ledger from thesis defense through Pillar 3.
- **[`first-stone.md`](first-stone.md)** & **[`new-goal.md`](new-goal.md)** — Why ReINE evolved from *"a lighter LoRA for personas"* into *"a live runtime control layer over Transformer reasoning trajectories"* (4-pillar roadmap).
- **[`post-thesis-defense-experiments/workspace08-12-26/MODEL_AGNOSTIC_REINE_REPORT.pdf`](post-thesis-defense-experiments/workspace08-12-26/MODEL_AGNOSTIC_REINE_REPORT.pdf)** — Pillar 1 architectural topology audit & model-agnostic refactor across 6 Transformer families.
- **[`post-thesis-defense-experiments/workspace24-12-26/PHASE2_ABLATION_REPORT.pdf`](post-thesis-defense-experiments/workspace24-12-26/PHASE2_ABLATION_REPORT.pdf)** — Phase 2 empirical ablations, mechanistic probes & Phase 2.5 null-result audit.
- **[`post-thesis-defense-experiments/workspace24-12-26-pillar3/PILLAR3_REPORT.pdf`](post-thesis-defense-experiments/workspace24-12-26-pillar3/PILLAR3_REPORT.pdf)** — Pillar 3 surgical control, Contrastive Vibe Loss A/B, and the Dynamic Runtime Gating breakthrough.

No formalities. Just honest research.

— Yodha

---

## Current Research State & Key Empirical Findings (Dec 2026)

- **Pillar 1 — Model-Agnostic, Scale-Invariant Architecture (Done):** Automatic Transformer block discovery, cell-centered relative-depth bands (`[0.00, 0.14]`, `[0.33, 0.47]`, `[0.69, 0.83]`), `rms_matched` / `norm_bounded` scaling, token-masked KL, gradient-cosine telemetry, and automated residual-highway verification. Verified structurally across 6 families (`SmolLM2`, `Pythia/GPT-NeoX`, `Qwen3`, `Phi-4-Mini`, `OLMo-2`, `Granite-3.1`) and trained to convergence across `SmolLM2-360M`, `Pythia-410M`, and `Qwen3-4B`.
- **Phase 2 — Mechanistic Probes & Ablations (Done):**
  - **Downstream frozen amplification confirmed:** Lower-only adapters (`L0–L3`) amplify **27.76×** in norm across frozen blocks `L4–L31`, explaining both why early edits steer strongly and why lower-only causes heavier math collateral damage (`1/8`) than 3-band edits (`3/8`).
  - **`block_input` beats `block_output`:** Hooking `block_input` (before Attention + MLP) outperformed `block_output`, `post_attn`, and combined sites (`10/12` ID, `5/6` adversarial, `1` host leak, `7/8` factual on `SmolLM2-360M`).
  - **KL conflict proved with exact gradients:** Legacy unmasked `batchmean` KL (`0.01`) caused a **`132.5×`** `||g_KL|| / ||g_CE||` gradient explosion (`cos = -0.31`, collapsing math & factual to `0/8`). Token masking cuts the ratio 34× (`3.9×`, `cos = -0.02`), while raising masked KL to `0.10` re-triggers strong conflict (`cos = -0.40`, collapse).
  - **Static cosine anchor is NOT a placebo:** Across 3 seeds, `anchor = 1.0` doubled adversarial identity pass rate (`3.33/6` vs `1.67/6`) with zero math/factual cost, acting as an orthogonal stabilizer (`cos ≈ -0.02`, `||g_Anc|| / ||g_CE|| = 2–7%`).
  - **Entity vs. Tone subspaces are nearly orthogonal:** Frozen-host linear probing showed mean `|cos(w_entity, w_tone)| = 0.088` (`SmolLM2-360M`) and `0.119` (`Qwen3-4B`).
  - **Bug caught & fixed:** Phase 2 exposed a zero-init gradient dead trap in `norm_bounded`; patched in `adapter.py` via smooth L2 norm + Taylor branch and verified locally and on Colab.
- **Pillar 3 — Surgical Control & Dynamic Runtime Gating Breakthrough (Done):**
  - **Binary runtime `gate_fn` solves collateral math damage (zero retraining):** A disjoint frozen-host linear domain probe (`calib_acc = 1.000` on `SmolLM2` `L15` and `Qwen3-4B` `L18`) running as a binary `hard_gate` kept `0.00` activation on all held-out math and factual prompts — restoring **100% of untrained baseline math (`3/8 → 5/8`) and factual (`7/8`) while keeping `9/12` ID (`5/6` adversarial)** on `SmolLM2-360M`, and achieving **100.0% held-out domain separation (`1.00 / 0.00 / 0.00`)** on `Qwen3-4B`. Soft sigmoid gating failed on both hosts, proving nonlinear residual switching needs sharp/binary gating.
  - **Contrastive Vibe Loss vs. Static Anchor:** Surprise-masking (`keep = 0.62`) beat unmasked Vibe Loss, but at `vibe_weight = 1.0` both Triplet and Delta Vibe were 4× slower and trailed simple `block_input` + Static Anchor (Delta Vibe's lower-band `||g_Aux|| / ||g_CE|| = 1.33×` overwhelmed CE and degraded math to `0–1/8`).
- **Next Up — Pillar 4:** Benchmark the locked ReINE recipe (`block_input` + `rms_matched` + CE + Static Anchor + Binary Runtime `gate_fn`) against **CoT-matched LoRA, LoReFT, and CAA** across structurally distinct backbones (Pre-LN, Parallel Pre-LN, Post-Sublayer-LN / OLMo-2).

---

## Repository Structure

```text
ReINE/
├── adapter.py                         # [CORE] Model-agnostic MicroAdapter, DeepAdapterWrapper, gate_fn, fixed norm_bounded
├── train_adapter.py                   # [TRAIN] Depth-asymmetric trainer with relative depth, masked KL & grad telemetry
├── chat_adapter.py                    # [INFER] Model-agnostic interactive inference script
├── configexample.yaml                 # Reference model-agnostic 3-band config
├── tunedataset_600v2.jsonl            # 665-example identity dataset (contains <think> traces)
├── instruction_prompt.txt             # Persona anchor text for cosine latent alignment
├── TIMELINE.md                        # Master chronological experiment ledger
├── first-stone.md                     # Research vision-shift manifesto
├── new-goal.md                        # Master's thesis 4-pillar roadmap
├── AGENTS.md                          # Repository briefing for collaborators & AI agents
├── scripts/
│   ├── run_phase2_colab.py            # Automated Phase 2 ablation, probing & Phase 2.5 suite
│   ├── run_pillar3_colab.py           # Automated Pillar 3 surgical control, Vibe Loss & runtime gating suite
│   └── run_qwen3_vibe_fixup.py        # Un-truncated 1024-token Qwen3-4B Pillar 3 verification script
├── paper-related-proofs/              # [FROZEN ARCHIVE] Exact ICIMTECH 2026 thesis submission snapshot
└── post-thesis-defense-experiments/
    ├── workspace18-07-26/             # Phase 1: KL-mid toxicity & NoAnchors ablations (RunPod A40)
    ├── workspace19-07-26/             # Phase 1: include_think=False & math preservation (RunPod A40)
    ├── workspace07-09-26/             # Phase 2a: SmolLM2-135M transfer & S3 permutation state-tracking probes/patching
    ├── workspace08-12-26/             # Pillar 1: Model-agnostic architecture audit, refactor & 6-family verification
    ├── workspace12-12-26/             # Pillar 2/3 planning: 18-item assumptions ledger & Vibe Loss design notes
    ├── workspace24-12-26/             # Phase 2 results: 12 raw JSONs, logs, plots & PHASE2_ABLATION_REPORT.pdf
    └── workspace24-12-26-pillar3/     # Pillar 3 results: 7 raw JSONs, logs, plots & PILLAR3_REPORT.pdf
```

---

## Quick Start

### 1. Environment
```bash
python -m venv .venv
source .venv/bin/activate   # or .venv\Scripts\Activate.ps1 on Windows
pip install -r requirements.txt
```

### 2. Train a Model-Agnostic ReINE Adapter
The same relative-depth config works across `SmolLM2`, `Qwen3`, `Llama`, `Pythia/GPT-NeoX`, `Phi`, `OLMo-2`, and `Granite`:
```bash
python train_adapter.py \
  --config configexample.yaml \
  --model_name HuggingFaceTB/SmolLM2-360M-Instruct \
  --save_dir runs/smollm2_reine \
  --seed 42
```

### 3. Locked Best Recipe (Entering Pillar 4)
- **Hook site:** `hook_site: "block_input"` (Phase 2 A3 winner; `"block_output"` remains supported as baseline).
- **Perturbation scaling:** `scale_mode: "rms_matched"` (or `"norm_bounded"` with `tau=0.15` on <=1B models and `tau >= 0.25` on >=4B models).
- **Objective:** Standard CE + orthogonal cosine anchor (`*_anchor_weight: 1.0`, `*_kl_weight: 0.0`).
- **Thinking models (`Qwen3`):** Keep `include_think: false` + `think_end_weight: 5.0` to avoid multi-epoch synthetic-CoT math degradation (`strip_think: "auto"` strips tags automatically on non-thinking hosts).
- **Runtime surgical control:** Attach a binary `gate_fn` calibrated on a small disjoint frozen-host prompt set so adapters stay silent (`0.0`) on neutral math/factual queries.

---

## Citation & License

- **Code:** MIT License (`LICENSE`)
- **Paper materials (`paper-related-proofs/`):** CC-BY 4.0
- **Model checkpoints (`.pt`, `.safetensors`):** Excluded from normal Git history.

```bibtex
@inproceedings{pratama2026reine,
  title={Residual Information Network Editing for Persona Steering in Frozen Language Models},
  author={Pratama, Alethea Agung Yodha and Elhan, Azka Dhafin and Kliveson, Collin and Hidayaturrahman},
  booktitle={International Conference on Information Management and Technology (ICIMTECH)},
  year={2026}
}
```

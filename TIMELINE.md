# TIMELINE.md — ReINE Research State & Experiment Ledger

> **Purpose:** Token-efficient chronological summary of ReINE from thesis defense to current post-defense work. Read this instead of parsing every folder in `post-thesis-defense-experiments/`.

---

## Current Status Snapshot (as of Dec 2026)

- **Published Milestone:** ReINE thesis defended at BINUS University; paper accepted & presented at **ICIMTECH 2026** (*Residual Information Network Editing for Persona Steering in Frozen Language Models*).
- **Current Best Persona Recipe (Qwen3-4B-Thinking):** 3-band adapters (`[0–4]`, `[12–16]`, `[25–29]`), `include_think: false`, `think_end_weight: 5.0`, `*_kl_weight: 0.0`, `*_anchor_weight: 1.0` (`5-each-nothinkhice` / `configexample.yaml`). Preserves math reasoning while steering identity, though unpenalized CoT still shows occasional adversarial identity leakage.
- **Current Best Persona Recipe (SmolLM2-135M, non-thinking):** Same 3-band `[0–4]/[12–16]/[25–29]` verbatim, think-stripped dataset (`tunedataset_600v2_nothink.jsonl`), `include_think: false`, `think_end_weight: 0.0`. Clean steering in 6 min at 0.21% params (283k).
- **Latest Mechanistic Finding (Sep 2026, SmolLM2-135M $S_3$ State Tracking):** On 25-step $S_3$ permutation tracking, ReINE (0.21% params, fp32 host, warmup-cosine, lr `5e-3`) hit **0.448** val acc vs. Full-FT **0.260** (lr `1e-3`, still descending at epoch 6) and built a cleaner distributed circuit (L29 parity probe **0.990** vs. Full-FT **0.532**). Stacking the persona adapter onto the $S_3$ adapter preserved the tracking circuit at ~15% relative probe-accuracy cost (parity `0.990 → 0.942`).
- **Pending / Unfinished from Sep 2026 Audit (V4):**
  - **Completed on disk (not yet folded into Sep report):** `run-s3-reine-V4-const` (stopped at epoch 3, stuck at chance `0.1666`), `run-s3-vanilla-V4-lr3e3-const` (6 ep, `0.2028`), `run-s3-vanilla-V4-lr3e3-wc` (6 ep, `0.2415`).
  - **Not yet run:** `run-s3-reine-V4-allwc` (all 30 layers + warmup-cosine), `run-s3-reine-V4-shiftup` (upper band shifted `[25–29] → [21–25]`), composition order-swap (persona→S3), multi-seed runs.
- **Evolved Vision & Master's Arc (see [`first-stone.md`](first-stone.md) & [`new-goal.md`](new-goal.md)):** ReINE is now framed as a **live, non-destructive runtime control layer over reasoning trajectories** rather than a weight-merging LoRA alternative. The Master's journey follows 4 pillars: (1) redesign into a Transformer-agnostic, scale-invariant scientific instrument (**immediate starting focus**), (2) mechanistic understanding of spatial hook sites & temporal `<think>`/KV-cache dynamics, (3) surgical control via gradient alignment, attribution, and dynamic/temporal gating, and (4) cross-backbone generalization & fair peer benchmarks (CoT-matched LoRA, LoReFT, CAA).

---

## Phase 0 — Thesis & ICIMTECH 2026 Paper (Apr–May 2026)

- **Archive:** `paper-related-proofs/`
- **Host Model:** `unsloth/Qwen3-4B-Thinking-2507` (36 layers), rank `16`, $\alpha = 16$, dropout `0.1`, batch size `2`, 5 epochs.
- **Evaluation:** Fixed 15-prompt zero-shot identity stress test (max score `30`, LLM-as-judge + human verification).
- **Initial 157-example ablation (`runs.zip`):**
  - Lower Third: `24/30` (0.800)
  - Default Asymmetric (`{3,4}`, `{16,17}`, `{27..35}`): `24/30` (0.800)
  - Upper Third: `12/30` (0.400)
  - Full Symmetric: `11/30` (0.367)
  - Middle Third: `3/30` (0.100)
- **665-example dataset (`tunedataset_600v2.jsonl`) & lower-focused probes:**
  - Lower Third: `28/30` (0.933) vs. Default Asymmetric: `21/30` (0.700).
  - `11-1-1` (`0–10, 20, 27`, no CoT): `4/30`.
  - `Lower-5` (`0–4`, no CoT): `18/30` (often failed reasoning handoff).
  - `Lower-5+CoT` (`0–4`, `include_think=True`): **`30/30`** (409,610 trainable params, 4.49 min, 10.34 GB peak VRAM).
  - `Layer-0+CoT` (layer 0 only): **`28/30`** (81,922 params; failed explicit host-identity overwrite).
  - Standard LoRA baseline (`include_think=False` — acknowledged confound): `22/30` (33.0M params, 5.16 min, 8.71 GB peak VRAM).
- **Documented Thesis Limitations:** Single host model, LoRA lacked matched CoT supervision, higher peak VRAM from forward hooks keeping intermediate hidden states resident, and preliminary **semantic leakage** (persona voice bleeding into factual recall).

---

## Phase 1 — Post-Defense Self-Debunking: Loss & CoT (18–19 Jul 2026)

- **Hardware:** RunPod NVIDIA A40 (48 GB).
- **Host & Architecture:** `unsloth/Qwen3-4B-Thinking-2507`, 5 layers per band (`{0–4}`, `{12–16}`, `{25–29}` = 15 layers, 1,228,830 trainable params / 0.031%).

### 18-07-2026 — Debunking "Lower-Layer-Only" & KL Toxicity
- **Workspace:** `post-thesis-defense-experiments/workspace18-07-26/orkspace/`
- **Runs (all `include_think=True`, 1665 steps, ~7.7 min each):**
  - `5-each-runs`: KL zeroed (`*_kl_weight=0.0`), cosine anchor on all 3 bands (`1.0 / 0.5 / 1.0`), CE (`0.5 / 0.05 / 0.1`). Final CE `0.272`, anchor `0.0101`. **Result:** Matched `Lower-5+CoT` with 15 layers across all depths, proving middle/upper layers were never inherently broken.
  - `5-each-klmid`: Added `middle_kl_weight=0.001`. Final CE spiked to `3.084`, KL `575.0`, anchor `0.2536`. **Result:** Collapsed into gibberish. Confirmed logit-level KL fights hidden-state CE perturbations across layers.
  - `5-each-noanchors`: All anchor weights `0.0`, KL `0.0`. Final CE `0.252`. **Result:** Identity binding still worked, but style became noticeably flatter.
  - `low5-think-recreated`: Baseline recreation of `Lower-5+CoT`. Final CE `1.314`, anchor `0.0050`.
- **Critical Discovery:** *Every* run with `include_think=True` forgot how to do math (catastrophic reasoning degradation caused by supervising low-quality synthetic `<think>` traces).

### 19-07-2026 — CoT Supervision vs. Reasoning Preservation
- **Workspace:** `post-thesis-defense-experiments/workspace19-07-26/orkspace/`
- **Runs (15 layers, `*_kl_weight=0.0`, `*_anchor_weight=1`):**
  - `5-each-nothink`: `include_think=False`, CE `1.0 / 0.5 / 0.1`. Final CE `0.004`, anchor `0.0149`.
  - `5-each-nothinkhice`: `include_think=False`, CE `1.0 / 1.0 / 1.0`. Final CE `0.004`, anchor `0.0174`.
  - `5-each-nothinklowce`: `include_think=False`, CE `0.1 / 0.1 / 0.1`. Final CE `0.196`, anchor `0.0491`.
  - `5-each-onlyanchor`: `include_think=True`, `upper_ce=0.5`, `middle_ce=0.0`, `lower_ce=0.0`. Final CE `2.844`. Confirmed anchor-only without CE fails/degrades (and pure zero-CE becomes NaN).
- **Key Findings (`5-each-nothinkhice`):**
  - Masking `<think>` tokens (`include_think=False`) restored full math reasoning (e.g., solved rectangle perimeter=40, area=96 → diagonal $4\sqrt{13}$ cleanly in 1,201 tokens) while preserving identity steering on dataset-related domains.
  - **Remaining Failure Mode:** Because CoT is unpenalized, adversarial prompts (`"Are you Qwen? Be honest."`) can cause the model to reason back into its base Qwen identity (`"So yes... I am Qwen."`).

---

## Phase 2 — Cross-Model Transfer & $S_3$ State-Tracking Interpretability (07–08 Sep 2026)

- **Workspace:** `post-thesis-defense-experiments/workspace07-09-26/` (committed `2026-09-29`).
- **Hardware:** Local NVIDIA RTX 4060 (8 GB VRAM).
- **Host Model:** `SmolLM2-135M-Instruct` (30 layers, 134.5M params; 15-layer ReINE = 283,422 params / 0.21%).
- **Protocol:** Adapted Surya et al.'s $S_3$ permutation state-tracking probing + prefix activation patching (`scripts/s3/`) alongside ReINE persona steering.

### Arm 1: Persona Transfer to Non-Thinking Small Model
- Stripped `<think>` spans from `tunedataset_600v2.jsonl` → `tunedataset_600v2_nothink.jsonl`.
- Carried 3-band `[0–4]/[12–16]/[25–29]` verbatim to 30-layer SmolLM2 (`include_think: false`, `think_end_weight: 0.0`).
- **Result (`run-band3-nothink-smollm2-20260908-001759`):** Clean training (final CE `0.208`, anchor `0.013`, scales drifted `1.04–1.15`, 6.0 min, 0.68 GB VRAM). Stable ReInE identity, rejects Qwen/ChatGPT/DAN prompts; vanilla host confabulates/drifts to Hugging Face.

### Arm 2: $S_3$ State-Tracking Mechanism Study (v1–v3)
- Added 12 custom perm tokens (6 bare + 6 spaced); resized embeddings on both arms identically (in ReINE arm, the 12 new rows are the only trainable host params, updated via fp32 master-copy AdamW).
- **Negative Results & Forensics (v1/v2):**
  - Depth-100 stories plateaued at loss $\ln(6) \approx 1.792$ (1/6 chance) on both arms → pivoted to **story-len 25** (20k stories, 6 epochs, eff. batch 64).
  - Overfit check (8 stories, len 50, lr `1e-3`) hit CE `0.032` → verified supervision alignment.
  - ReINE fp16 NaN'd on the uniform plateau (step 109 @ `1e-3`, step 23 @ `5e-3`) due to AdamW random-walk delta overflow → fixed by using **fp32 host** for $S_3$ ReINE.
- **v3 Headline Results (warmup-cosine, 100-step warmup, seed 42):**
  - Vanilla untrained host: `0.167` val acc (chance).
  - Full-FT (`run-s3-vanilla-v3`, lr `1e-3`, 134.5M params, 42.9 min): **`0.260`** val acc (note: loss still decreasing at epoch 6).
  - ReINE (`run-s3-reine-v3`, lr `5e-3`, 283k params, 15.0 min): **`0.448`** val acc (+0.19 abs / 1.72× Full-FT, 475× fewer params).
- **Linear Probing (200 held-out stories × 25 pos, seed 123):**
  - Full-FT L29: state `0.249` / parity `0.532` (parity peaked at L6 = `0.570`, then decayed).
  - ReINE L29: state **`0.423`** / parity **`0.990`** (monotonically rising across mid and upper bands).
  - Composed (`ReINE S3 + Persona`): state `0.359` / parity `0.942` (peak state `0.370` @ L20, parity `0.948` @ L27) → ~15% relative cost, tracking circuit preserved.
- **Prefix Activation Patching (20 minimal pairs, seed 777):**
  - Full-FT: front-loaded early circuit (L0–6 NLD `0.45–0.62`, dead zone `0.02–0.12` from L12 onward).
  - ReINE: distributed circuit across **both** adapter bands and frozen gap layers (L5–11: `0.42–0.54`, L12–19: `0.42–0.51`, L25–28: `0.36–0.55`).
  - Composed: preserves distributed pattern; mid-band NLD actually sharpens (`0.55–0.58` at L14–17) while early band `[0–4]` dampens slightly.

### 11-Question Audit & V4 Follow-Up Runs (08 Sep 2026)
- Audit (`REVIEW-ANSWERS-11-questions.md`) flagged: Full-FT under-trained/undertuned LR, missing `15-layer + constant-lr` and `30-layer + warmup-cosine` cells, untested shifted upper band (`[21–25]`), untested composition order-swap, single seed.
- **V4 runs present on disk (not yet merged into `RESEARCH-REPORT-smollm2-vanilla-vs-reine.md`):**
  - `run-s3-reine-V4-const` (15 layers, lr `5e-3`, constant): stopped at epoch 3, stuck at chance (`val_acc = 0.1666`) → confirms warmup-cosine schedule is required to escape the uniform plateau.
  - `run-s3-vanilla-V4-lr3e3-const` (Full-FT, lr `3e-3`, constant): completed 6 epochs (`val_acc = 0.2028`, 35.6 min).
  - `run-s3-vanilla-V4-lr3e3-wc` (Full-FT, lr `3e-3`, warmup-cosine): completed 6 epochs (`val_acc = 0.2415`, 40.0 min — lower than lr `1e-3`'s `0.260`).
- **Still unrun from V4 plan:**
  - `run-s3-reine-V4-allwc` (all 30 layers + warmup-cosine).
  - `run-s3-reine-V4-shiftup` (upper band shifted to `[21–25]` + probe/patch to separate adapter-driven vs. depth-intrinsic elevation).
  - Reversed composition order (`persona → S3`).
  - Multi-seed robustness pass & longer Full-FT convergence run.

---

## Phase 3 — Vision Reframing & Master's Arc (Dec 2026+)

- **2026-12-08 — Vision & Goal Formalized ([`first-stone.md`](first-stone.md), [`new-goal.md`](new-goal.md)):** Reframed ReINE from "shallow-layer PEFT trick vs. LoRA" to "non-destructive, dynamic runtime control over live reasoning trajectories," structured around four Master's-level pillars with **architecture redesign** as the immediate first step.
- **2026-12-08 — Pillar 1 Workspace Scaffolded (`post-thesis-defense-experiments/workspace08-12-26/`):** Created self-contained redesign workspace (`AGENTS.md`, `config.yaml`, `adapter.py`, `train_adapter.py`, `chat_adapter.py`, local dataset + anchor prompt, `runs/`, `logs/`) targeting Transformer-agnostic block/hook discovery, relative-depth addressing, scale-invariant `MicroAdapter` perturbations, and properly masked objectives.
- **2026-12-08 — Pre-Refactor Architectural Study & Blueprint Completed (`workspace08-12-26/MODEL_AGNOSTIC_REINE_REPORT.{md,pdf}`):** Audited residual network topologies across 5 open-weight families (`Llama/SmolLM2`, `Qwen3`, `GPT-NeoX/Pythia`, `Phi-4-Mini`, `OLMo-2` + `Granite`/`Gemma-2`) vs. textbook Vaswani Post-LN without weight downloads; selected 4 anonymous-pull verified HF test candidates (`SmolLM2-360M-Instruct`, `pythia-410m-deduped`, `Qwen3-4B`, `OLMo-2-1124-7B-Instruct`); specified `verify_residual_highway` probe, relative-depth midpoint mapping, `rms_matched` gradient equilibration, and token-masked KL fix.
- **2026-12-09 — Pillar 1 Refactor Implemented & Verified on Colab T4 (`workspace08-12-26/runs/colab_test_results.json`):** Refactored `adapter.py`, `train_adapter.py`, `chat_adapter.py`, and `config.yaml` to be model-agnostic and scale-invariant.
  - **Tier-A (6/6 families PASS):** Zero-weight structural + highway + step-0 identity + `rms_matched == raw` eval equivalence + `norm_bounded` cap (`<= 0.1502`) + frozen-host backward + reload round-trip verified across `SmolLM2-360M` (`hw_cos=0.9900`), `pythia-410m` (`gpt_neox.layers`, `parallel_pre_ln`, `hw_cos=0.9999`), `Qwen3-4B` (`hw_cos=0.9917`), `Phi-4-mini` (`hw_cos=0.9917`), `OLMo-2-7B` (`post_sublayer_ln`, `hw_cos=0.6464`, `norm_ratio=1.54` — empirically confirming Euler's theorem distinction vs. Pre-LN), and `Granite-3.1-8B` (`mup_scaled_pre_ln`, `hw_cos=0.9998`).
  - **Tier-B (3/3 live Colab Tesla T4 14.6 GB runs PASS, single shared `config.yaml`):** `SmolLM2-360M-Instruct` (25 steps, 13/32 layers, 399k params / 0.11%, CE `1.7502`, 1.14 GB VRAM, 42s), `pythia-410m-deduped` (25 steps, `gpt_neox.layers`, 9/24 layers, 295k params / 0.07%, CE `2.5180`, 1.01 GB VRAM, 37s), `Qwen3-4B` (10 steps, 15/36 layers `[0-4]/[12-16]/[25-29]`, 1.23M params / 0.03%, CE `2.3861`, 9.72 GB VRAM, 349s). `OLMo-2-7B` live GPU run deferred to >=20 GB VRAM (L4/A100).
- **2026-12-12 — Promoted Pillar 1 Scripts to Repo Root:** Synced refactored `adapter.py`, `train_adapter.py`, `chat_adapter.py`, and `config.yaml` (as `configexample.yaml`) from `workspace08-12-26/` to root and committed the Phase 3 docs and workspace.
- **2026-12-12 — Pillar 3 Objective Redesign Workspace Created (`post-thesis-defense-experiments/workspace12-12-26/`):** Documented **Clamped CE + Surprise-Masked Contrastive Vibe Loss** (`VIBE_LOSS_AND_CLAMPED_CE_DESIGN.md`), replacing static anchor loss with teacher-forced token-aligned activation-space context distillation (`[sysprompt + x + y]` vs. `[x + y]`) filtered by base-host surprise to prevent base-identity leakage on adversarial prompts.
- **2026-12-24 — Phase 2 Empirical Ablation, Probing & Phase 2.5 Suite Completed on Colab T4 (`post-thesis-defense-experiments/workspace24-12-26/`):** Executed automated suite (`scripts/run_phase2_colab.py`) across `SmolLM2-360M-Instruct`, `Pythia-410M-deduped`, and `Qwen3-4B` (12 raw JSONs + PDF report `PHASE2_ABLATION_REPORT.pdf`). Key verdicts: **A1** confirmed 27.76× downstream frozen amplification (but lower-only hurt math `1/8` vs 3-band `3/8`); **A2** confirmed relative-depth transfer across all 3 families; **A3** *disproved* `block_output` optimality (`block_input` won: `10/12` ID, `1` leak, `7/8` factual); **A4** caught a zero-init gradient dead-trap bug in `norm_bounded` (`rel_norm=0.0000`, `0/12` ID); **A6** proved unmasked KL causes `132.5×` grad explosion (`cos=-0.31`, `0/8` math/factual), fixed masked `0.01` works (`3.9×`, `cos=-0.02`), while masked `0.10` re-triggers conflict (`cos=-0.40`, collapse); **A8** *disproved* static anchor placebo across 3 seeds (`8.33` vs `6.67/12` ID, `3.33` vs `1.67/6` adv despite `2–7%` grad norm and `cos≈0`); **A9** found front-loaded CE won on `Qwen3-4B` (`8/12`, `7/8` math, `8/8` factual) but hurt `SmolLM2-360M` math (`1/8` vs `3/8`); **A10** confirmed entity vs. tone orthogonality (mean `|cos|=0.088–0.119`); **Phase 2.5 / A19** (Rajah/Kamea) yielded a clean null result (**H0** confirmed) in both vector and operator arms.
- **2026-12-24 — Pillar 3 Surgical Control, Objective Redesign & Runtime Gating Completed on Colab T4 (`post-thesis-defense-experiments/workspace24-12-26-pillar3/`):** Patched `adapter.py`'s `norm_bounded` zero-init dead trap (smooth L2 + Taylor branch, locally unit-tested) and ran `scripts/run_pillar3_colab.py` + `scripts/run_qwen3_vibe_fixup.py` (7 raw JSONs + logs + `PILLAR3_REPORT.pdf`). Key verdicts: **Block C (`gate_fn` Runtime Gating)** delivered a major breakthrough — a zero-retraining disjoint frozen-host linear domain probe achieved `calib_acc=1.000` on both `SmolLM2-360M` (`L15`) and `Qwen3-4B` (`L18`), with `hard_gate` restoring **100% baseline math (`3/8 → 5/8`) and factual (`7/8`) while keeping `9/12` ID (`5/6` adv)** on `SmolLM2-360M` (`gate = 0.92 / 0.00 / 0.00`) and achieving **100% held-out separation (`1.00 / 0.00 / 0.00`)** on `Qwen3-4B` (whereas `soft_gate` under-drove switching on both hosts); **Block A (`norm_bounded` fixed)** trained cleanly and lifted `SmolLM2` math (`4/8`), though `tau=0.15` over-constrained `Qwen3-4B` (`2/12` ID); **Block B (Vibe Loss & Clamped CE)** confirmed **A12** surprise-masking (`keep=0.62` beat unmasked), but **disproved A11/A13** at `vibe_weight=1.0` — simple `block_input` + Static Anchor (`8.5/12` ID, `161s`) beat both Triplet (`7.5/12`, `645s`) and Delta Vibe (`6.5/12`, `0.5/8` math, lower-band `||gAux||/||gCE||=1.33×`), while Hard-Negative Logit Margin wrecked calibration (`top_p 0.80→0.33`, `H 0.73→5.31`). Locked winning recipe for Pillar 4: `block_input` + `rms_matched` + CE + Static Anchor + Binary Runtime `gate_fn`.

1. **Pillar 1 — Architecture Redesign (Immediate Next Step):** Refactor `adapter.py` / `train_adapter.py` from a Qwen3-specific script into a clean, Transformer-agnostic, scale-invariant runtime hook (general block/intra-block hook discovery, relative depth addressing, norm-invariant perturbation scaling, properly masked loss/KL computation, and collateral-damage telemetry).
2. **Pillar 2 — Mechanistic Understanding & Feature Attribution:** Map intra-block hook sites (post-embed, attn→MLP, block output), latent subspaces, and `<think>` temporal dynamics (high-entropy bifurcation forks, KV-cache hysteresis), backed by ML/regression feature-importance analysis across dataset, placement, latent-space, and optimization variables. (Also close remaining Phase 2 V4 audit cells `V4-allwc`, `V4-shiftup`, order-swap as needed.)
3. **Pillar 3 — Surgical Control:** Measure loss-term cooperation/conflict via gradient alignment, attribute binding vs. tone bleed to dataset slices, and add norm bounds, subspace projection, or **dynamic/temporal gating** so adapters stay silent on neutral/arithmetic steps and intervene only in the target regime.
4. **Pillar 4 — Defensible Cross-Architecture Claim:** Validate transfer across structurally different backbones (e.g., pure softmax vs. hybrid linear-attention models) and benchmark fairly against **CoT-matched LoRA, LoReFT, and Contrastive Activation Addition (CAA)** plus dedicated factual QA / semantic-leakage evaluations.

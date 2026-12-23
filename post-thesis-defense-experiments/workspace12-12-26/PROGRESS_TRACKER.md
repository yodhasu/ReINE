# Progress Tracker — ReINE From Start to Current (As of 2026-12-12)

> **Purpose:** Single-glance chronological tracker of ReINE from the undergrad thesis to the current state of `workspace12-12-26/`.

---

## Phase 0 — Undergrad Thesis & ICIMTECH 2026 Paper (Apr–May 2026)
- **Archive:** `paper-related-proofs/` (frozen)
- **What we built:** First ReINE prototype (`MicroAdapter` + `DeepAdapterWrapper`) on `Qwen3-4B-Thinking-2507` with depth-asymmetric CE + KL + static cosine anchor loss.
- **Key results:** `Lower-5+CoT` (`0–4`, `include_think=True`) hit **30/30** on the 15-prompt identity stress test (409k params, 4.49 min); `Layer-0+CoT` hit **28/30** (82k params); Middle Third collapsed to **3/30**.
- **Initial (later overturned) belief:** Deeper layers break steering, so lower-layer-only (`0–4`) is required.

---

## Phase 1 — Post-Defense Self-Debunking: Loss & CoT (18–19 Jul 2026)
- **Workspaces:** `post-thesis-defense-experiments/workspace18-07-26/` & `workspace19-07-26/`
- **What broke & what we learned:**
  - **KL toxicity:** Zeroing `*_kl_weight=0.0` let 15-layer 3-band (`[0–4]`, `[12–16]`, `[25–29]`) match `Lower-5+CoT`. Adding `middle_kl_weight=0.001` spiked CE to `3.084` → gibberish. Root cause hypothesized as CE-vs-KL gradient conflict + legacy unmasked `reduction="batchmean"` KL bug.
  - **Static anchor loss:** Zeroing anchor weights still bound identity (slightly flatter style); anchor alone without CE collapsed/NaN'd.
  - **CoT tradeoff:** `include_think=True` on `tunedataset_600v2.jsonl` lobotomized math across *every* run. Switching to `include_think=False` + `think_end_weight=5.0` restored math reasoning, but exposed adversarial identity leakage inside unpenalized `<think>` (KV-cache hysteresis).

---

## Phase 2 — Cross-Model Transfer & $S_3$ Interpretability (07–08 Sep 2026)
- **Workspace:** `post-thesis-defense-experiments/workspace07-09-26/`
- **What we built & tested:** Ported 3-band ReINE to non-thinking `SmolLM2-135M-Instruct` (283k params / 0.21%) and ran Surya et al.'s $S_3$ permutation state-tracking probing + prefix activation patching.
- **Key results:**
  - Persona transfer worked cleanly on `SmolLM2-135M` with `<think>` stripped.
  - On 25-step $S_3$ (fp32 host + warmup-cosine), ReINE hit **0.448** val acc (L29 parity probe `0.990`) vs. Full-FT **0.260** (L29 parity `0.532`, still descending at epoch 6). Stacking persona onto $S_3$ preserved the tracking circuit at ~15% relative probe cost.
  - Confirmed fp16 NaNs on uniform $\ln(6)$ plateau (fixed by fp32 host) and confirmed warmup-cosine is required (`V4-const` stuck at chance `0.1666`).
- **Still pending from V4 audit:** `V4-allwc`, `V4-shiftup` (`[21–25]`), reversed composition (`persona -> S3`), multi-seed & converged Full-FT runs.

---

## Phase 3 — Vision Reframing & Pillar 1 Refactor (08–12 Dec 2026)
- **Docs & Workspace:** `first-stone.md`, `new-goal.md`, `post-thesis-defense-experiments/workspace08-12-26/`
- **Vision shift:** Reframed ReINE from *"a lighter LoRA for persona binding"* to *"a decoupled, non-destructive runtime control layer over live Transformer reasoning trajectories"* (4-pillar Master's arc).
- **Pillar 1 completed (09 Dec 2026):**
  - Refactored `adapter.py`, `train_adapter.py`, `chat_adapter.py`, and `config.yaml` into a model-agnostic, scale-invariant instrument: automatic block discovery, relative-depth midpoint mapping $\rho_\ell = (\ell + 0.5)/L$, `raw` / `rms_matched` / `norm_bounded` modes, `gate_fn` hook, token-masked KL fix, `compute_grad_cosine`, and `verify_residual_highway`.
  - Passed Tier-A across 6 architectures (`SmolLM2-360M`, `pythia-410m`, `Qwen3-4B`, `Phi-4-mini`, `OLMo-2-7B`, `Granite-3.1-8B`) and Tier-B live Colab T4 runs on 3 of them (`SmolLM2-360M`, `pythia-410m`, `Qwen3-4B`).
- **Promoted to repo root (12 Dec 2026):** Synced refactored scripts to root (`adapter.py`, `train_adapter.py`, `chat_adapter.py`, `configexample.yaml`) and committed on `main` (`02f14df`).

---

## Current State — `workspace12-12-26/` (12 Dec 2026)
- **What we documented today:**
  - Full inventory of all **18 open assumptions & Yodha's hypotheses** ([`ASSUMPTIONS_AND_HYPOTHESES.md`](ASSUMPTIONS_AND_HYPOTHESES.md)), including the **#9 config-inversion catch** (`configexample.yaml` runs back-loaded CE `0.1/0.5/1.0`, opposite to Yodha's front-loaded hypothesis) and the **#3 Pre-LN site note** (`post_attn == pre_mlp`).
  - Future Pillar 3 math rework concept (**Clamped CE + Surprise-Masked Contrastive Vibe Loss**) in [`VIBE_LOSS_AND_CLAMPED_CE_DESIGN.md`](VIBE_LOSS_AND_CLAMPED_CE_DESIGN.md).
  - Full original discussion transcript in [`CONVERSATION_LOG_12-12-26.md`](CONVERSATION_LOG_12-12-26.md).
- **Explicit Next Gate (Do Not Skip):**
  1. **First:** Design and run targeted ablations & probing tests on the **current Pillar 1 setup** to empirically prove/falsify our existing assumptions (lower-layer amplification, intra-block sites, front-loaded vs. uniform vs. back-loaded CE weights, masked KL vs. unmasked KL, static anchor gradient norms/cosines, concept-subspace orthogonality).
  2. **Second:** Only *after* current assumptions are empirically settled, implement and A/B test the Clamped CE + Surprise-Masked Contrastive Vibe Loss rework.

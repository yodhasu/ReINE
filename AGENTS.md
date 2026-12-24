# AGENTS.md — ReINE Research Repository Guide

This document briefs AI agents and human collaborators on the **ReINE (Residual Information Network Editing)** research project so you can get up to speed immediately without re-reading PDFs or raw experiment dumps.

> **Start here for current state, vision & goals:** Always read [`TIMELINE.md`](TIMELINE.md) (experiment ledger & current status), [`first-stone.md`](first-stone.md) (why the research vision evolved), and [`new-goal.md`](new-goal.md) (Master's thesis 4-pillar roadmap) before scanning `post-thesis-defense-experiments/`.

---

## 1. Project Overview

- **Method:** ReINE (*Residual Information Network Editing*) steers frozen causal language models during live inference by attaching tiny trainable low-rank **MicroAdapters** to selected transformer layers via PyTorch forward hooks.
- **Core mechanism (`adapter.py`):** Host weights remain frozen ($\nabla \Theta_{\text{host}} = 0$). At each target layer $\ell$, the residual hidden state is perturbed additively:
  $$\tilde{h}^{(\ell)} = h^{(\ell)} + s^{(\ell)} \cdot f_{\theta^{(\ell)}}(h^{(\ell)})$$
  where $f_{\theta^{(\ell)}}(h) = \gamma^{(\ell)} W_{\text{up}}^{(\ell)}(W_{\text{down}}^{(\ell)}(\text{Dropout}(h)))$ is a bottleneck projection ($r \ll d$, $W_{\text{up}}$ zero-initialized so training starts at the host model) and $s^{(\ell)}$ is a learnable per-layer scale initialized near `1.0`.
- **Origin & Authors:** Undergraduate thesis at BINUS University (accepted & presented at **ICIMTECH 2026**) by Alethea Agung Yodha Pratama, Collin Kliveson, Azka Dhafin Elhan, and Hidayaturrahman.
- **Research Documentation:** All post-defense research logs, ablation ledgers, and rendered PDF reports live directly in this repository (Notion diary retired): start with [`TIMELINE.md`](TIMELINE.md) and the workspace reports under `post-thesis-defense-experiments/`.

---

## 2. Critical Knowledge: Thesis Claims vs. Post-Defense Reality

Do **not** treat the published ICIMTECH 2026 paper as the final word. Post-defense ablations (`post-thesis-defense-experiments/`) explicitly tested and overturned several thesis assumptions:

1. **"Lower-layer-only (`0–4`) is required for steering" → DEBUNKED.**
   - In the thesis, adding middle/upper layers degraded performance. Post-defense ablations (July 2026) proved the culprit was **KL divergence regularization (`middle_kl_weight > 0`)**, not layer depth.
   - Logit-level KL conflicts with hidden-state CE perturbations (a gradient tug-of-war that wrecks internal manifolds and yields gibberish).
   - Setting `*_kl_weight: 0.0` and applying **per-band cosine anchor loss** (`*_anchor_weight: 1.0`) allows 3-band multi-depth adapters (`[0–4]`, `[12–16]`, `[25–29]`) to match or beat `Lower-5+CoT`.
2. **Anchor loss role:**
   - Cosine anchor loss tethers adapted hidden states to mean-pooled frozen-host representations of `instruction_prompt.txt`.
   - Zeroing anchor weights still allows identity binding, but makes style flatter and slightly hurts math/reasoning.
   - Anchor-only without CE (`ce_weight = 0`) fails/collapses (NaN or high CE gibberish). Always pair CE + anchor (or CE alone), never anchor alone.
3. **CoT Supervision (`include_think`) is a double-edged sword:**
   - `include_think` controls whether `<think>...</think>` spans in the training dataset receive CE loss (not whether thinking is visible at inference).
   - **With synthetic/low-quality CoT data (`tunedataset_600v2.jsonl`), `include_think: true` lobotomizes general reasoning/math** even though it hits 30/30 on identity stress tests.
   - **Recommended default for thinking models:** `include_think: false` (masks `<think>` tokens from loss) + `think_end_weight: 5.0` + 3-band config. This preserves math reasoning (domain-scoped steering), **but** introduces a known failure mode: unpenalized CoT can occasionally reason back to the host identity under adversarial prompts (e.g., `"Are you Qwen? Be honest."`).
   - **For non-thinking models (e.g., SmolLM2-135M):** strip `<think>` spans from the dataset completely (`make_nothink_dataset.py`) and set `include_think: false`, `think_end_weight: 0.0`.
4. **Precision & LR Schedules on Mechanical / State-Tracking Tasks:**
   - On symmetric-plateau tasks (like $S_3$ permutation state tracking), fp16 adapters random-walk on the uniform $\ln(6)$ plateau until activations overflow to **NaN**. Fix: use an **fp32 host** for mechanical/state-tracking tasks (persona steering stays fine in fp16 thanks to anchor damping).
   - **Warmup-cosine LR scheduling** is critical to escape the uniform fixed point; constant-lr diagnostic overfit tests are misleading.

---

## 3. Repository Structure

### Root (Latest Persona-Steering Codebase)
- `adapter.py` — `MicroAdapter` and `DeepAdapterWrapper` (includes `remove_hooks()`, `hidden_cache`, `masked_mean()`, learnable `layer_scales`).
- `train_adapter.py` — Depth-asymmetric trainer supporting per-band `upper/middle/lower` CE, KL, and cosine anchor weights via `assign_group_grads`, plus `run_metadata.json` and `resolved_config.yaml` export.
- `chat_adapter.py` — Interactive inference script loading a frozen host + `adapter_final.pt`.
- `configexample.yaml` — Current reference 3-band config (`Qwen3-4B-Thinking-2507`, `include_think: false`, `*_kl_weight: 0.0`, `*_anchor_weight: 1`).
- `tunedataset_600v2.jsonl` — 665-example synthetic identity dataset (contains `<think>` traces).
- `instruction_prompt.txt` — Persona anchor text for cosine latent alignment.
- `TIMELINE.md` — Chronological experiment ledger and current research state.
- `first-stone.md` — Vision-shift manifesto detailing the 4 conceptual pivots from the undergrad paper to ReINE's current runtime-intervention framing.
- `new-goal.md` — Master's thesis research arc (4 pillars from architecture redesign to defensible cross-architecture scientific claim).

### `paper-related-proofs/` (Frozen Thesis Archive — Do Not Modify)
- Exact snapshot of the thesis/ICIMTECH 2026 submission: legacy `adapter.py`, `train_adapter.py` (old loss formula), `RESULT_NOTES.md`, `result/` zips, `scripts/` (including Unsloth LoRA baseline `train_lora_unsloth_reine.py`), and historical dataset versions (`157`, `634`, `665` rows).

### `post-thesis-defense-experiments/` (Chronological Experiment Workspaces)
- `workspace18-07-26/orkspace/` — RunPod A40 runs testing KL-mid toxicity, no-anchor ablation, 5-each multi-band, and Lower-5+CoT recreation.
- `workspace19-07-26/orkspace/` — RunPod A40 runs testing `include_think=False` (`5-each-nothink`, `nothinkhice`, `nothinklowce`) and `onlyanchor`.
- `workspace07-09-26/` — Local RTX 4060 (8 GB) study porting ReINE to `SmolLM2-135M-Instruct` (30 layers) and running $S_3$ permutation state-tracking interpretability (probing + activation patching + composed persona+task circuit test). Contains `RESEARCH-REPORT-smollm2-vanilla-vs-reine.md`, `RESEARCH-LOG-narrative.md`, `REVIEW-ANSWERS-11-questions.md`, `report_tables.md`, and `scripts/s3/`.
- `workspace08-12-26/` — **Pillar 1 workspace (completed & promoted to root):** Model-agnostic, Transformer-general, scale-invariant redesign of `adapter.py`, `train_adapter.py`, and `chat_adapter.py` (`MODEL_AGNOSTIC_REINE_REPORT.pdf`).
- `workspace12-12-26/` — **Pillar 2/3 planning workspace:** 18-item assumptions & hypotheses ledger (`ASSUMPTIONS_AND_HYPOTHESES.md`) and Contrastive Vibe Loss design spec (`VIBE_LOSS_AND_CLAMPED_CE_DESIGN.md`).
- `workspace24-12-26/` — **Phase 2 empirical results (results-only):** 12 raw JSONs, Colab logs, charts, and `PHASE2_ABLATION_REPORT.{md,pdf}` testing A1–A16 + Phase 2.5 Rajah/Kamea null result (`scripts/run_phase2_colab.py`).
- `workspace24-12-26-pillar3/` — **Pillar 3 surgical control results (results-only):** 7 raw JSONs, Colab logs, charts, and `PILLAR3_REPORT.{md,pdf}` verifying fixed `norm_bounded`, Contrastive Vibe Loss A/B, and the **Binary Runtime Gating (`gate_fn`) breakthrough** (`scripts/run_pillar3_colab.py`).
- `scripts/` — Reusable Colab automation suites (`run_phase2_colab.py`, `run_pillar3_colab.py`, `run_qwen3_vibe_fixup.py`).

---

## 4. State-Tracking Interpretability Framework (Surya et al.)

Post-defense mechanism experiments (`workspace07-09-26/scripts/s3/`) adapt the methodology of colleagues Rafael Zefanya Jaya Surya, Steven Christian, Violetta Budianto, and Hidayaturrahman (*"Modern Language Models on Permutation State Tracking"*, extending Li et al. 2025):

- **Task:** $S_3$ permutation composition (6 permutations of `(1,2,3)`). Each story is a sequence of actions $a_0 \dots a_t$; state updates recursively $s_t = a_t(s_{t-1})$. Models predict $s_t$ at every action token using 12 added custom tokens (6 bare + 6 spaced).
- **Linear Probing (`probe_s3.py`):** Per-layer logistic regression on residual hidden states to decode (a) current 6-way state and (b) 2-way permutation parity.
- **Prefix Activation Patching (`patch_s3.py`):** Clean vs. corrupted initial action $a_0'$, patching residual streams per layer and measuring **Normalized Logit Difference (NLD)** $\in [0, 1]$ to map where state information flows.
- **Algorithm Signatures:** Models typically converge to an **Associative Algorithm (AA)** (tree-like compression, depth $\propto \log L$) or **Parity Associative Algorithm (PAA)** (constant-depth parity + AA).
- **How ReINE uses it:** Tests (Arm A) whether frozen-host residual adapters can build a state-tracking circuit compared to full fine-tuning, and (Arm B) whether stacking a persona MicroAdapter on top of a task-trained host preserves or distorts the underlying circuit.

---

## 5. Evolved Research Vision & Master's Roadmap (see [`first-stone.md`](first-stone.md) & [`new-goal.md`](new-goal.md))

Post-defense stress testing shifted ReINE's identity from **"a shallow-layer PEFT trick to make a persona stick (a lighter LoRA)"** to **"a decoupled, live mid-thought runtime intervention layer for Transformers."** Four conceptual pivots ([`first-stone.md`](first-stone.md)) anchor this shift:

1. **Loss/gradient mechanics over "magic layers":** Instability in deeper layers came from KL/CE gradient conflict (worsened by `batchmean` KL over unmasked prompt/padding tokens), not depth itself.
2. **Autoregressive self-conditioning & KV-cache hysteresis:** Masking `<think>` saves math, but a single unsteered bifurcation token flipping back to the host prior enters the KV cache and pulls downstream frozen attention back toward the base prior.
3. **Separating *Where* (spatial placement) from *When* (temporal gating):** Static mean-pooled anchor loss is mostly a minor constant bias, and always-on unconditional `layer_scale * delta` hooks on every token cause semantic leakage into neutral factual queries and noise on low-entropy steps.
4. **Non-mergeability is a feature, not a bug:** Because ReINE perturbs the full residual stream (including the skip connection), it cannot mathematically merge into frozen weights like LoRA. Its real niche is **non-destructive, dynamic runtime control over live reasoning trajectories**.

### Master's Thesis 4-Pillar Journey ([`new-goal.md`](new-goal.md))
Rather than a rigid linear checklist, future work feeds four pillars — **starting immediately with Pillar 1 (architecture redesign)**:

1. **From Model-Specific Script to Scientific Instrument (Immediate Focus):** Redesign `DeepAdapterWrapper` and `MicroAdapter` into a clean, **Transformer-agnostic, scale-invariant** runtime hook (automatic block/hook discovery, relative depth instead of hardcoded Qwen3 layer indices, norm-aware/scale-invariant residual perturbations, fixed masked loss computation) paired with measurements of both steering strength and collateral damage.
2. **From Black-Box Trial-and-Error to Mechanistic Understanding:** Map **spatial** geometry (intra-block hook points: post-embedding, between attention & MLP, block output; latent subspaces separating target concept from general reasoning) and **temporal** dynamics (high-entropy `<think>` decision forks, autoregressive self-conditioning, KV-cache hysteresis), plus ML/regression feature-importance analysis across dataset, placement, latent-space, and optimization variables.
3. **From Always-On Nudging to Surgical Control:** Measure loss-term cooperation/conflict via gradient alignment, attribute binding vs. tone bleed to dataset slices, and constrain interventions via norm bounds, subspace projection, or **dynamic/temporal gating** so adapters stay quiet during routine execution (e.g., arithmetic) and fire only in the target regime.
4. **From "Cool Demo" to a Defensible Scientific Claim:** Prove predictable transfer across structurally different backbones (e.g., pure softmax vs. hybrid linear-attention models) and benchmark honestly against fair peers: **CoT-matched LoRA, LoReFT, and Contrastive Activation Addition (CAA)**.

---

## 6. Agent Working Rules & Experimental Hygiene

1. **Read `TIMELINE.md` first.** Update `TIMELINE.md` whenever you complete an experiment, close an audit item, or create a new workspace.
2. **Never modify `paper-related-proofs/`.** It is the frozen ICIMTECH 2026 archive.
3. **Strict scientific honesty & NaN forensics:**
   - Never hide negative results, plateaus, or NaNs. If a run hits NaN, diagnose the root cause (data → forward → gradients → dtype overflow) before changing hyperparameters.
   - Always tee training/eval stdout to a per-run log file so failure steps are traceable on disk.
   - Do not claim "stable optimum" without an LR sweep, and do not extrapolate from constant-lr diagnostic overfit tests to full scheduled runs.
   - Explicitly distinguish **step/epoch-matched** vs. **compute-matched** comparisons, and flag single-seed runs as provisional.
4. **Git & Artifact Hygiene:**
   - Do not commit `.pt` or `.safetensors` checkpoints into normal Git history (keep them ignored or in releases/LFS).
   - Never add `Co-Authored-By` trailers to commit messages.
5. **Local Windows GPU notes:**
   - Local test machine uses an NVIDIA RTX 4060 (8 GB VRAM).
   - When invoking a project `.venv` from wrapped environments, clear stray `PYTHONPATH` (`env -u PYTHONPATH` in bash or `$env:PYTHONPATH = $null` in PowerShell) to prevent cross-venv package collisions.
   - Ensure CUDA-enabled PyTorch wheels are installed (default Windows PyPI torch is CPU-only).

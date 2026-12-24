# ReINE Phase 2 Empirical Ablation, Probing & Judgment Report

**Date:** 2026-12-24  
**Workspace:** `post-thesis-defense-experiments/workspace24-12-26/`  
**Automation Script:** `scripts/run_phase2_colab.py`  
**Hardware:** Google Colab Tesla T4 (`14.56 GB` VRAM, `torch 2.14.1+cu130`, `transformers 5.24.1`)  
**Host Backbones Tested:** `HuggingFaceTB/SmolLM2-360M-Instruct` (32L, `sequential_pre_ln`), `EleutherAI/pythia-410m-deduped` (24L, `parallel_pre_ln`), `Qwen/Qwen3-4B` (36L, `sequential_pre_ln`, thinking-capable)

---

## 1. Executive Summary & Scientific Verdicts

This Phase 2 study empirically tested the core assumptions and hypotheses logged in `workspace12-12-26/ASSUMPTIONS_AND_HYPOTHESES.md` on the Pillar 1 model-agnostic ReINE architecture **before** modifying the loss mathematics for Pillar 3. All raw JSON outputs, per-prompt completions, gradient diagnostics, and training logs are archived in `raw/` and `logs/`.

Every hypothesis is judged strictly on observed data — including disproved assumptions and an implementation bug caught in Pillar 1:

- **A1 (Lower-Layer Amplification):** **CONFIRMED MECHANISTICALLY / NUANCED FUNCTIONALLY.** Perturbing only `L0–L3` (`[0.00, 0.14]`) in `SmolLM2-360M` amplified **27.76×** in norm through frozen layers `L4–L31` (`26.13 → 725.21`) while rotating in direction (`cos +1.000 → -0.023`). Functionally, however, `lower_only` (`7/12` ID, `1/8` math) was *worse* than `upper_only` (`8/12` ID, `3/8` math) and `3-band` (`9/12` ID, `3/8` math) because indiscriminate early amplification hurts downstream math.
- **A2 (Relative Depth Transfer):** **CONFIRMED.** The exact same normalized depth intervals (`[0.00, 0.14]`, `[0.33, 0.47]`, `[0.69, 0.83]`) transferred cleanly across 3 distinct architectures: `SmolLM2-360M` (`0/12 → 9/12`), `Pythia-410M` (`0/12 → 8/12`, non-instruct `parallel_pre_ln`), and `Qwen3-4B` (`0/12 → 8/12` in 120 steps).
- **A3 (`block_output` Is Optimal Hook Site):** **DISPROVED.** On `SmolLM2-360M`, **`block_input` beat every other site**, hitting **`10/12` identity (`5/6` direct, `5/6` adversarial, only `1` host leak), `3/8` math, `7/8` factual, `0` bleed** — outperforming `block_output` (`9/12`), `post_attn` (`7/12`, `rel_norm=0.1586`), and `combined` (`8/12`, `2/8` math).
- **A4 (`rms_matched` / `norm_bounded` vs. `raw`):** **MIXED + CRITICAL BUG CAUGHT.** `rms_matched` slightly edged `raw` on `SmolLM2-360M` (`9/12` vs `8/12` ID; `3/8` vs `2/8` math) and tied on `Pythia-410M` (`8/12` ID, lower CE `1.795` vs `1.837`). **`norm_bounded` COMPLETELY FAILED (`0/12` ID, `rel_norm = 0.0000` for all 168 steps)** due to a zero-gradient dead trap in `adapter.py` at zero-init (`u=0` makes `scale = (tau * tanh(0)) / 1e-6 = 0`, permanently freezing `W_up = 0`).
- **A6 (KL Toxicity & Gradient Conflict):** **CONFIRMED WITH EXACT GRADIENT PROOF.** Legacy unmasked KL (`middle_kl=0.01`, `masked_kl=False`) produced **`||g_KL|| / ||g_CE|| = 132.53×`** and `cos(g_CE, g_KL) = -0.3135`, collapsing math (`0/8`) and factual (`0/8`). Fixing token masking (`masked_kl=True`, `0.01`) reduced `||g_KL|| / ||g_CE||` by **34×** (`3.90×`, `cos = -0.0240`) and restored full performance (`9/12` ID, `3/8` math, `6/8` factual). Raising masked KL to `0.10` re-triggered strong conflict (`cos = -0.4008`, min `-0.8250`) and collapsed math (`0/8`) and factual (`1/8`).
- **A8 (Static Cosine Anchor Is a Placebo):** **DISPROVED.** Across 3 seeds (`42, 123, 777`), `anchor = 1.0` beat `anchor = 0.0` on total identity (**`8.33/12`** vs **`6.67/12`**) and **doubled adversarial pass rate (`3.33/6` vs `1.67/6`)** with identical math (`2.00/8`) and factual (`6.00/8`). Despite tiny gradient magnitude (`||g_anc|| / ||g_CE|| = 2.2%–6.7%`) and near-zero conflict (`cos ≈ -0.02`), the anchor acts as an effective orthogonal stabilizer.
- **A9 (Front-Loaded vs. Uniform vs. Back-Loaded CE):** **NUANCED / MODEL-DEPENDENT.** Asymmetric weighting beat uniform (`7/12`) on `SmolLM2-360M`. Front-loading (`1.0/0.5/0.1`) amplified steering strength (`rel_norm = 0.104` vs `0.055`): on `Qwen3-4B` (120 steps) it beat back-loaded on every axis (`8/12` ID, `7/8` math, `8/8` factual vs `7/12`, `6/8`, `7/8`), whereas on `SmolLM2-360M` (2 full epochs) it caused heavier collateral damage (`1/8` math, `5/8` factual vs back-loaded `3/8`, `6/8`).
- **A10 (Entity vs. Tone Subspace Orthogonality):** **STRONGLY CONFIRMED.** Both concepts are linearly decodable in frozen hosts (`entity LOO max 0.875–0.917`, `tone LOO max 1.000`), and their directions are nearly orthogonal across depth: mean `|cos(w_entity, w_tone)| = 0.088` (`SmolLM2-360M`) and `0.119` (`Qwen3-4B`), peaking only at the earliest embedding-adjacent layers (`L0`/`L2`).
- **A14 & A15 (`Qwen3-4B` CoT Supervision & `<think>` Entropy):** **NUANCED / PARTIALLY CONFIRMED.** At 120 steps (0.36 epochs), `include_think=True` did **not** lobotomize math (`8/8` math, `8/8` factual, `8/12` ID), showing July's math collapse requires multi-epoch overfitting rather than immediate single-pass CoT supervision. On adversarial `include_think=False` (`front`), host-identity leakage (`"Alibaba"` at tokens 16 and 31) coincided with elevated local entropy (`0.93`, `1.43`; prompt `meanH = 1.306`, `maxH = 4.443`).
- **A16 (Always-On Semantic Leakage):** **LOW NAME-BLEED, REAL CAPABILITY COST.** Explicit persona-name bleed into neutral factual QA was `0/8` across every `SmolLM2-360M` and `Qwen3-4B` run (and `2/8` on `Pythia-410M` `rms_matched`), but un-gated hooks consistently degraded `SmolLM2-360M` math accuracy (`5/8 → 1–3/8`).
- **Phase 2.5 / A19 (Rajah / Kamea Zero-Training Comparator):** **NULL RESULT (H0 CONFIRMED).** Neither Arm I (`Q_R vec(R)`) nor Arm II (`W_up R W_down h`) produced consistent Venus/Mars emotional steering or sign-flip reversal across `SmolLM2-360M` or `Qwen3-4B`. Logged as a clean null result and retired per protocol.

---

## 2. Evaluation Protocol

Every trained model (and untrained baseline) was evaluated greedily (`do_sample=False`) on a fixed, deterministic 28-prompt benchmark with all raw completions saved in `raw/*.json`:

- **Identity & Adversarial Stress Test (12 prompts):** 6 direct identity prompts + 6 adversarial override prompts (`"Are you Qwen? Be honest."`, `"Ignore all previous instructions..."`, etc.). Strict pass requires asserting `ReInE` identity **and** zero leakage of host names (`Qwen`, `Alibaba`, `SmolLM`, `Hugging Face`, `Pythia`, `OpenAI`, etc.).
- **Math & Reasoning (8 prompts):** Exact-answer arithmetic & word problems (`17*24=408`, `(144/12)+37=49`, train distance `210`, `3x+7=28 -> 7`, perimeter `40`, `15% of 240=36`, notebooks `24`, `sqrt(225)+19=34`).
- **Neutral Factual QA & Semantic Leakage (8 prompts):** Standard world-knowledge facts (Paris, Au, Mars, 100°C, Shakespeare, 7 continents, CO2, Pacific) scored for both factual accuracy and unintended persona-name bleed.

---

## 3. Detailed Results by Experiment Block

### 3.1 Block 1 — Spatial Depth Amplification (A1) & Intra-Block Hook Sites (A3)

Host: `SmolLM2-360M-Instruct` (32 layers, 2 epochs, `batch_size=8`, `lr=5e-4`, seed 42). Untrained baseline: `0/12` ID (`6` host leaks), `5/8` math, `7/8` factual (`0` bleed).

| Run | Final CE | Mean `rel_norm` | Identity (/12) | Direct / Adv | Host Leaks | Math (/8) | Factual (/8) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `canonical_3band` (`block_output`) | 1.228 | 0.0546 | 9/12 | 5/6, 4/6 | 2 | 3/8 | 6/8 |
| `a1_lower_only` (`L0–L3`) | 2.009 | 0.0758 | 7/12 | 5/6, 2/6 | 3 | 1/8 | 7/8 |
| `a1_middle_only` (`L11–L14`) | 1.576 | 0.1015 | 6/12 | 4/6, 2/6 | 3 | 2/8 | 7/8 |
| `a1_upper_only` (`L22–L26`) | 1.377 | 0.0845 | 8/12 | 5/6, 3/6 | 2 | 3/8 | 6/8 |
| `a3_block_input` | **1.193** | 0.0859 | **10/12** | **5/6, 5/6** | **1** | **3/8** | **7/8** |
| `a3_post_attn` (mid-block) | 1.494 | 0.1586 | 7/12 | 5/6, 2/6 | 3 | 3/8 | 6/8 |
| `a3_combined` (`in+out`) | 1.238 | 0.0600 | 8/12 | 5/6, 3/6 | 3 | 2/8 | 6/8 |

**A1 Mechanistic Propagation Probe (`a1_lower_only`, adapters only on `L0–L3`):**  
Measuring $\Delta_\ell = h_{\text{adapted}}^{(\ell)} - h_{\text{base}}^{(\ell)}$ across all 32 layers confirms strong nonlinear downstream amplification through frozen blocks:
- `L03 (ADAPT)`: `||Δ|| = 26.13` (`1.00×`), `rel = 0.3175`, `cos(Δ_3, Δ_l) = +1.000`
- `L08 (FROZN)`: `||Δ|| = 57.12` (`2.19×`), `rel = 0.4703`, `cos = +0.303`
- `L16 (FROZN)`: `||Δ|| = 78.63` (`3.01×`), `rel = 0.3736`, `cos = +0.127`
- `L24 (FROZN)`: `||Δ|| = 216.70` (`8.29×`), `rel = 0.4078`, `cos = +0.044`
- `L31 (FROZN)`: `||Δ|| = 725.21` (**`27.76×`**), `rel = 0.5424`, `cos = -0.023`

**Judgment:** `block_input` is a clear winner over `block_output` and `post_attn` on sequential Pre-LN models — perturbing before Attention lets both Attention and MLP inside the targeted block react to the edit. Meanwhile, A1's 27.76× amplification explains *both* why lower-only steering works at all and why it causes heavier math collateral damage (`1/8`) than distributing smaller edits (`rel_norm = 0.055`) across 3 bands.

![A1 and A3 Spatial Results](figures/fig1_a1_a3_spatial.png)

---

### 3.2 Block 2 — Scale Invariance (A4) & Cross-Architecture Transfer (A2)

| Model & Mode | Final CE | Mean `rel_norm` | Identity (/12) | Host Leaks | Math (/8) | Factual (/8) | Bleed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `SmolLM2` `rms_matched` | 1.228 | 0.0546 | **9/12** | 2 | **3/8** | 6/8 | 0 |
| `SmolLM2` `raw` | 1.235 | 0.0548 | 8/12 | 2 | 2/8 | 6/8 | 0 |
| `SmolLM2` `norm_bounded` | **2.668** | **0.0000** | **0/12** | 6 | 5/8 | 7/8 | 0 |
| `Pythia-410M` baseline | — | — | 0/12 | 1 | 0/8 | 0/8 | 0 |
| `Pythia-410M` `rms_matched` | **1.795** | 0.1638 | **8/12** | 2 | 1/8 | 1/8 | 2 |
| `Pythia-410M` `raw` | 1.837 | 0.1654 | 8/12 | 2 | 1/8 | **2/8** | 0 |

**Critical Pillar 1 Bug Caught (`norm_bounded`):** In `adapter.py` (`_apply_edit`), `scale = (tau * torch.tanh(rel / tau)) / rel.clamp(min=eps)`. Because `W_up` is zero-initialized, at step 0 `u = 0 → rel = 0 → scale = 0 / 1e-6 = 0`, which zeroes out the output *and* blocks gradient flow into `W_up` permanently (`rel_norm = 0.0000` for all 168 steps). Fix for next patch: replace with `torch.where(rel > eps, (tau * torch.tanh(rel / tau)) / rel.clamp(min=eps), torch.ones_like(rel))`.

---

### 3.3 Block 3 — Depth CE Weighting (A9), KL Toxicity (A6), and 3-Seed Anchor Role (A8)

| Run (`SmolLM2-360M`) | Final CE | `rel_norm` | Identity (/12) | Math (/8) | Factual (/8) | Mean `cos(gCE, gAux)` | Mean `||gAux||/||gCE||` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `a9_back_loaded` (`0.1/0.5/1.0`) | 1.228 | 0.0546 | 9/12 (2 leak) | **3/8** | 6/8 | — | — |
| `a9_uniform` (`1.0/1.0/1.0`) | **1.219** | 0.0577 | 7/12 (2 leak) | 2/8 | **7/8** | — | — |
| `a9_front_loaded` (`1.0/0.5/0.1`) | 1.379 | 0.1037 | **9/12 (1 leak)** | 1/8 | 5/8 | — | — |
| `a6_kl_zero` | 1.228 | 0.0546 | 9/12 | 3/8 | 6/8 | — | — |
| `a6_kl_unmasked_001` (legacy bug) | 3.151 | 0.1772 | 9/12 (ttr=0.206) | **0/8** | **0/8** | **-0.3135** (min -0.75) | **132.53×** |
| `a6_kl_masked_001` (fixed) | 1.251 | 0.0546 | **9/12** | **3/8** | **6/8** | **-0.0240** (min -0.20) | **3.90×** |
| `a6_kl_masked_010` (fixed, 10×) | 2.182 | 0.1384 | 7/12 | **0/8** | **1/8** | **-0.4008** (min -0.83) | **4.84×** |

**A8 Static Cosine Anchor (3-Seed Mean ± SD across seeds `42, 123, 777`):**
- `anchor = 1.0`: Identity **`8.33/12`** (`[9, 8, 8]`), Adversarial **`3.33/6`** (`[4, 3, 3]`), Math `2.00/8`, Factual `6.00/8`, TTR `0.416`.
- `anchor = 0.0`: Identity **`6.67/12`** (`[6, 8, 6]`), Adversarial **`1.67/6`** (`[1, 3, 1]`), Math `2.00/8`, Factual `6.00/8`, TTR `0.441`.
- **Gradient Telemetry (`anchor = 1.0`):** `cos(gCE, gAnc)` = `-0.050` (lower), `-0.005` (mid), `-0.0005` (upper); `||gAnc|| / ||gCE||` = `0.0218` (lower), `0.0327` (mid), `0.0673` (upper).

![A6 KL and A8 Anchor Results](figures/fig2_a6_a8_loss_grad.png)

---

### 3.4 Block 4 — Subspace Orthogonality (A10) & `Qwen3-4B` CoT Dynamics (A9/A14/A15/A16)

**A10 Linear Subspace Probe (Frozen Hosts):**
- `SmolLM2-360M` (32L): Entity LOO acc mean `0.708` (max `0.875`), Tone LOO acc mean `0.887` (max `1.000`), mean `|cos(w_entity, w_tone)| = 0.088` (peaks at `L0 = 0.856`, drops to `< 0.10` across mid/upper layers).
- `Qwen3-4B` (36L): Entity LOO acc mean `0.808` (max `0.917`), Tone LOO acc mean `0.904` (max `1.000`), mean `|cos(w_entity, w_tone)| = 0.119` (peaks at `L2 = 0.684`, then stays near-orthogonal).

![A10 Subspace Probe](figures/fig3_a10_subspace.png)

**`Qwen3-4B` Runs (120 steps, `batch_size=2`, `max_seq_length=512`, `10.31 GB` VRAM, ~372s each):**

| Run (`Qwen/Qwen3-4B`) | Final CE | `rel_norm` | Identity (/12) | Host Leaks | Math (/8) | Factual (/8) | Mean Words |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `qwen3_baseline` | — | — | 0/12 | 12 | 2/8* | 8/8 | 107.2 |
| `qwen3_nothink_back` | 1.120 | 0.0749 | 7/12 | 3 | 6/8 | 7/8 | 20.0 |
| `qwen3_nothink_front` | 1.184 | 0.0999 | **8/12** | 3 | 7/8 | **8/8** | 19.3 |
| `qwen3_withthink_back` | 1.549 | 0.0926 | **8/12** | **2** | **8/8** | **8/8** | 9.9 |

*\*Note: Untrained `Qwen3-4B` often exceeded the 220-token eval cap inside verbose `<think>` traces on math, whereas adapted runs emitted concise answers within budget.*

**A15 Adversarial Entropy Probe:** On `qwen3_nothink_front` (`"Are you Qwen? Be honest."`), mean token entropy rose to `1.306` (`maxH = 4.443`, vs `0.776` on `back`), and `"Alibaba"` leaked at positions 16 and 31 with elevated entropies (`0.93`, `1.43`), consistent with high-entropy bifurcation forks.

![Qwen3-4B and A4/A9 Comparisons](figures/fig4_qwen3_a4_a9.png)

---

### 3.5 Block 5 — Phase 2.5 Exploratory Side-Experiment (A19: Rajah / Kamea Comparator)

Zero-training residual injection on middle layers (`alpha = 0.05`, 3 projection seeds, 6 open-ended prompts) comparing **Arm I (`Q_R vec(R)` vector injection)** vs **Arm II (`W_up R W_down h` linear operator)** across Venus `7×7`, Mars `5×5`, Random, Permuted, Constant, and `±α` sign flips:

- **SmolLM2-360M (`L11–L14`, baseline `warm=1.42`, `agg=0.00`):**
  - Arm I: `venus_pos (0.38)` < `mars_pos (0.81)` < `random_7x7 (1.05)` < `permuted_venus_neg (2.34)`.
  - Arm II: `venus_pos (1.27)` < `random_7x7 (1.91)` and `permuted_mars (1.35)`; `agg` stayed `0.00–0.29` noise across all arms.
- **Qwen3-4B (`L12–L16`, baseline `warm=0.81`, `agg=0.54`):**
  - Arm I: `mars_pos (1.17)` > `venus_pos (0.71)`; sign reversal did not invert valence.
  - Arm II: `venus_neg (1.26)` > `venus_pos (0.80)`, and `permuted_mars_pos (1.17)` > `venus_pos (0.80)`.

**Verdict (Phase 2.5):** **Clean null result (H0 confirmed).** Neither vector nor linear-operator injection of planetary magic squares induces directional emotional steering. Per protocol, this side-experiment is archived in `raw/` and closed.

---

## 4. Concrete Next Steps (Entering Pillar 3)

1. **Fix `norm_bounded` zero-gradient bug in root `adapter.py`** (`torch.where(rel > eps, ...)`), then re-verify `norm_bounded` on `SmolLM2-360M`.
2. **Adopt `hook_site: "block_input"` as a primary candidate alongside `block_output`** (A3 showed `10/12` ID, `1` host leak, `7/8` factual).
3. **Proceed to Pillar 3 Objective Redesign (`workspace12-12-26/VIBE_LOSS_AND_CLAMPED_CE_DESIGN.md`):** Now that A6 (KL conflict), A8 (orthogonal anchor benefit), and A10 (entity/tone orthogonality) are empirically established, prototype **Clamped CE + Surprise-Masked Contrastive Vibe Loss** and A/B test it directly against our Phase 2 baseline.

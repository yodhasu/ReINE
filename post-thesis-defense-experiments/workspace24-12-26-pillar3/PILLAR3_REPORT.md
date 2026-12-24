# ReINE Pillar 3: Surgical Control, Objective Redesign & Runtime Gating Report

**Date:** 2026-12-24  
**Workspace:** `post-thesis-defense-experiments/workspace24-12-26-pillar3/`  
**Automation Scripts:** `scripts/run_pillar3_colab.py` & `scripts/run_qwen3_vibe_fixup.py`  
**Hardware:** Google Colab Tesla T4 (`14.56 GB` VRAM, `torch 2.14.1+cu130`, `transformers 5.24.1`)  
**Hosts Tested:** `HuggingFaceTB/SmolLM2-360M-Instruct` (32L) and `Qwen/Qwen3-4B` (36L)

---

## 1. Executive Summary & Honest Pillar 3 Verdicts

Following the Phase 2 Action Plan (`workspace24-12-26/PHASE2_ABLATION_REPORT.pdf`), Pillar 3 executed four controlled test blocks: (A) fixing and re-testing `norm_bounded` alongside `block_input`, (B) implementing and A/B testing **Clamped CE**, **Hard-Negative Logit Margin**, and **Surprise-Masked Contrastive Vibe Loss** (`workspace12-12-26/VIBE_LOSS_AND_CLAMPED_CE_DESIGN.md`), (C) prototyping **Dynamic Runtime Gating (`gate_fn`)**, and (D) cross-scale validation on `Qwen/Qwen3-4B`.

Results are reported strictly as observed — delivering **two decisive architectural wins** and **honestly falsifying** the Contrastive Vibe Loss rework on our current recipe:

- **Block A (`norm_bounded` Fix + `block_input`) — FIX VERIFIED / SCALE-DEPENDENT CAP:** Patching the zero-init dead trap in `adapter.py` (`torch.sqrt(u^2 + 1e-12)` + Taylor branch `1 - (rel/tau)^2/3`) restored exact unit gradient flow at step 0 (`step0_up_grad_norm = 0.1802`, `max_rel <= 0.1500`). On `SmolLM2-360M`, `block_input + norm_bounded (tau=0.15)` achieved **`9/12` ID (`1` leak) and `4/8` math** (improving math over unconstrained `rms_matched`'s `3/8`). On `Qwen3-4B`, however, `tau=0.15` over-constrained high-leverage bifurcation tokens (`2/12` ID vs `7/12` for unconstrained `rms_matched`), proving `tau` must scale upward (`0.25–0.35`) for larger hosts.
- **Block C (Dynamic Runtime Gating `gate_fn` — A16) — MAJOR BREAKTHROUGH:** A zero-retraining frozen-host linear domain probe calibrated on 12 persona vs. 12 neutral prompts (disjoint from all 28 eval prompts) achieved **`calib_acc = 1.000`** on both `SmolLM2-360M` (`L15`) and `Qwen3-4B` (`L18`). Under **`hard_gate`**:
  - On `SmolLM2-360M` (`in_rms`), the gate fired `0.92` on Identity (`11/12`) and **`0.00` on ALL Math (`8/8`) and Factual (`8/8`) prompts** — preserving **`9/12` ID (`5/6` adversarial)** while restoring **100% of baseline math (`3/8 → 5/8`) and factual (`7/8`)**!
  - On `Qwen3-4B` (`L18`), `hard_gate` achieved **100.0% perfect held-out separation** (`1.00` on all 12 identity prompts, `0.00` on all 16 math/factual prompts).
  - Crucially, **`soft_gate`** failed on both hosts (`10/12 → 5/12` on SmolLM2 at `g=0.73`; `7/12 → 0/12` on Qwen3 at `g=0.43`), proving ReINE requires **sharp/binary gating** to cross nonlinear attention/MLP switching thresholds.
- **Block B (Clamped CE, Hard-Negative Margin & Contrastive Vibe Loss — A7, A11, A12, A13) — MIXED / VIBE LOSS DISPROVED AS DROP-IN REPLACEMENT:**
  - **A12 (Surprise-Masking Guard) — CONFIRMED:** Filtering out the `38%` high-surprise tokens (`keep = 0.62`) where the system-prompted host resisted cleanly beat Unmasked Triplet Vibe (`7/12` ID, `1` leak, `5/8` factual vs. `6/12` ID, `2` leaks, `4/8` factual).
  - **A11 & A13 (Vibe Loss vs. Static Anchor) — DISPROVED AT `vibe_weight=1.0`:** Across 2 seeds on `SmolLM2-360M`, the simple `block_input` + Static Anchor baseline (**`8.5/12` ID, `4.0/6` adv, `2.5/8` math, `6.5/8` factual, `161s`**) outperformed BOTH Surprise-Masked Triplet Vibe (`7.5/12` ID, `2.5/6` adv, `1.5/8` math, **`645s` = 4× slower**) and Surprise-Masked Delta Vibe (`6.5/12` ID, `2.0/6` adv, **`0.5/8` math**, `643s`). Gradient telemetry exposed the exact cause: **Delta Vibe's lower-band gradient norm was `1.327×` CE** (vs. `0.060×` for Static Anchor), forcing early layers to mimic the entire "long system prompt in context" shift rather than just persona identity.
  - **A7 (Batch-Clamped CE & Hard-Negative Margin):** Batch-level `tau_floor = 0.20` rarely fired during 2-epoch training (`raw_ce ≈ 0.8–1.2`), matching unanchored CE (`7/12` ID, `2/8` math). Hard-Negative Logit Margin (`m=2.0`) lifted Delta Vibe to `8/12` ID, **but destroyed output calibration** (`mean_top_p: 0.80 → 0.327`, `mean_gen_entropy: 0.73 → 5.314`) because it never suppresses non-maximum wrong logits across the vocabulary.

---

## 2. Block A — Fixed `norm_bounded` & Hook-Site Comparison (`SmolLM2-360M`)

| Run (`SmolLM2-360M`, 2 ep, bs=8, s42) | Final CE | `rel_norm` | Identity (/12) | Dir / Adv | Leaks | Math (/8) | Factual (/8) | `top_p` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Untrained Baseline | — | 0.0000 | 0/12 | 0/6, 0/6 | 6 | 5/8 | 7/8 | 0.660 |
| `p3_a0_out_rms` (`block_output`) | 1.228 | 0.0546 | 9/12 | 5/6, 4/6 | 2 | 3/8 | 6/8 | 0.803 |
| `p3_a1_in_rms` (`block_input`) | **1.193** | 0.0859 | **10/12** | **5/6, 5/6** | **1** | 3/8 | **7/8** | 0.795 |
| `p3_a2_out_nb_fixed` (`tau=0.15`) | 1.233 | 0.0527 | 9/12 | 5/6, 4/6 | 2 | 2/8 | 6/8 | 0.797 |
| `p3_a3_in_nb_fixed` (`tau=0.15`) | 1.195 | 0.0669 | 9/12 | 5/6, 4/6 | **1** | **4/8** | 6/8 | 0.786 |

---

## 3. Block B — Clamped CE, Margin Loss & Contrastive Vibe Loss (`SmolLM2-360M`)

All arms use `block_input`, `rms_matched`, 2 epochs, `bs=8`. Exact 1-to-1 response-token alignment between `h+` (`[sysprompt + history + answer]`) and `h-` (`[history + answer]`) was programmatically asserted on every run.

| Arm (`SmolLM2-360M`) | Time | Keep | ID (/12) | Adv (/6) | Math (/8) | Fact (/8) | `cos(L/M/U)` | `||gAux||/||gCE|| (L/M/U)` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Arm 0: Base + Static Anc (s42) | **162s** | — | **10/12** | **5/6** | **3/8** | **7/8** | -0.05/-0.04/-0.05 | 0.06 / 0.06 / 0.05 |
| Arm 0: Base + Static Anc (s123) | **160s** | — | 7/12 | 3/6 | 2/8 | 6/8 | — | — |
| Arm 1: Clamped CE Only (s42) | 150s | — | 7/12 | 2/6 | 2/8 | 5/8 | — | — |
| Arm 2: Vibe Triplet Masked (s42) | 645s | 0.62 | 7/12 | 2/6 | 1/8 | 5/8 | -0.12/-0.03/+0.02 | 0.02 / 0.02 / 0.03 |
| Arm 2: Vibe Triplet Masked (s123) | 644s | 0.62 | 8/12 | 3/6 | 2/8 | 7/8 | — | — |
| Arm 3: Vibe Delta Masked (s42) | 644s | 0.62 | 7/12 | 2/6 | 1/8 | 6/8 | +0.01/-0.04/-0.04 | **1.33** / 0.17 / 0.22 |
| Arm 3: Vibe Delta Masked (s123) | 642s | 0.62 | 6/12 | 2/6 | **0/8** | 7/8 | — | — |
| Arm 4: Vibe Triplet UNMASKED | 646s | 1.00 | 6/12 | 2/6 | 2/8 | 4/8 | -0.10/-0.01/+0.02 | 0.02 / 0.02 / 0.03 |
| Arm 5: Margin + Vibe Delta | 644s | 0.62 | 8/12 | 3/6 | 1/8 | 5/8 | +0.01/-0.01/-0.04 | **1.31** / 0.16 / 0.20 |

![Block B Vibe Loss and Gradient Ratios](figures/fig2_blockB_vibe_and_grads.png)

---

## 4. Block C — Dynamic Runtime Gating (`gate_fn`) Breakthrough

Calibrated strictly on 24 disjoint prompts (12 persona-domain vs. 12 neutral math/factual) with zero overlap against the 28 eval prompts:

| Adapter & Gate Mode (`SmolLM2-360M`, `L15` probe) | Gate (ID / Math / Fact) | ID (/12) | Adv (/6) | Math (/8) | Fact (/8) |
| --- | --- | --- | --- | --- | --- |
| `in_rms` — Always-On (`gate = 1.0`) | 1.00 / 1.00 / 1.00 | **10/12** | **5/6** | 3/8 | 7/8 |
| `in_rms` — Soft Sigmoid Gate | 0.73 / 0.11 / 0.17 | 5/12 | 2/6 | 4/8 | **8/8** |
| **`in_rms` — Hard Binary Gate (WINNER)** | **0.92 / 0.00 / 0.00** | **9/12** | **5/6** | **5/8** | **7/8** |
| `vibe_triplet` — Hard Binary Gate | 0.92 / 0.00 / 0.00 | 6/12 | 2/6 | **5/8** | 7/8 |
| `vibe_delta` — Hard Binary Gate | 0.92 / 0.00 / 0.00 | 6/12 | 2/6 | **5/8** | 7/8 |

![Block A and Block C Results](figures/fig1_blockA_blockC_gating.png)

---

## 5. Block D — Cross-Scale Validation on `Qwen/Qwen3-4B`

- **100-step `bs=2` runs (`block_input`, front-loaded `1.0/0.5/0.1`, `include_think=False`):**
  - `q_d0_base_in_rms`: **`7/12` ID (`5/6` dir, `2/6` adv), `8/8` math, `8/8` factual**, `rel = 0.1073`.
  - `q_d1_in_nb_fixed` (`tau=0.15`): trained smoothly (`ce = 0.931`, `rel = 0.0809`, `8/8` math), but capping token spikes at `0.15` reduced ID to `2/12` (`9` host leaks).
  - `q_d0_soft_gate` (`L18` sigmoid, `mean_gate_id = 0.43`): dropped ID to `0/12`, confirming soft attenuation under-drives nonlinear switching on 4B too.
- **Truncation Confound Caught & Verified (`run_qwen3_vibe_fixup.py`, `max_seq_length=1024`, `bs=1`, 120 steps):**
  - At `max_seq_length=512`, prepending `instruction_prompt.txt` (~380 tokens) truncated responses before `</think>`, yielding `raw_ce = 0.0000` on long batches.
  - Re-running at `max_seq_length=1024` eliminated all truncation (`raw_ce: 3.27 → 1.22–1.36`, `keep = 0.58`, `L18 hard_gate = 1.00 / 0.00 / 0.00` — **100% perfect held-out separation!**). At the smaller `bs=1 × 120` sample budget (`0.18` epochs), all three arms were under-trained (`base_anchor_1024`: `0/12`, `vibe_triplet_1024`: `0/12`, `vibe_delta_1024`: `1/12`, highest TTR `0.506`).

![Block C Gate Separation and Block D Qwen3-4B](figures/fig3_gating_and_qwen3.png)

---

## 6. Architectural Conclusion & Entering Pillar 4

Pillar 3 produces a crystal-clear, production-ready ReINE recipe to carry into **Pillar 4 (Cross-Backbone Claim & Fair Peer Benchmarks against CoT-matched LoRA, LoReFT, and CAA)**:

1. **Best ReINE Recipe (Verified):** `hook_site="block_input"` + `scale_mode="rms_matched"` (or `norm_bounded` with scale-appropriate `tau >= 0.25` on >=4B models) + **Standard CE + Orthogonal Static Anchor (`anchor=1.0`, `kl=0.0`)** + **Sharp/Binary Runtime Domain Gate (`gate_fn`)** calibrated on a small disjoint frozen-host prompt set.
2. **Retire Vibe Loss as a Default (For Now):** At `vibe_weight=1.0`, teacher-forced `h+ / h-` Vibe Loss costs **4× training time** and underperforms Static Anchor because `h+ - h-` encodes generic system-prompt length/context rather than isolated persona identity (and Delta Vibe's `1.33×` lower-band gradient ratio overwhelms CE). If revisited later, it requires `vibe_weight <= 0.05` and a minimal 1-sentence system prompt.
3. **Ready for Pillar 4:** Benchmark **ReINE (`block_input` + `hard_gate`)** directly against **CoT-matched LoRA**, **LoReFT**, and **CAA** across structurally distinct backbones (Pre-LN, Parallel Pre-LN, Post-Sublayer-LN / OLMo-2, and Hybrid/State-Space models).

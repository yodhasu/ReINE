# Assumptions & Hypotheses Ledger — Phase 2/3 (Updated 24-12-2026)

> **Status Update (2026-12-24):** All Phase 2 & Pillar 3 hypotheses below (**A1–A4, A6–A16, A19**) have now been empirically tested on Google Colab T4. Full raw data, plots, and verdicts live in:
> - **Phase 2 Report:** [`../workspace24-12-26/PHASE2_ABLATION_REPORT.pdf`](../workspace24-12-26/PHASE2_ABLATION_REPORT.pdf)
> - **Pillar 3 Report:** [`../workspace24-12-26-pillar3/PILLAR3_REPORT.pdf`](../workspace24-12-26-pillar3/PILLAR3_REPORT.pdf)
> - **Remaining Open for Pillar 4:** **A5** (`OLMo-2-7B` live >=20 GB GPU run), **A17** ($S_3$ V4 audit cells), and **A18** (fair head-to-head benchmarks against CoT-matched LoRA, LoReFT, and CAA).

---

## 1. Spatial Depth & Architecture

- **A1 — Why lower layers worked (and whether depth bands have distinct roles)**
  - *Status:* Surface claim ("lower-only required") debunked once `kl=0`; **the "why" is still unproven.**
  - *Yodha's Hypothesis:* Lower layers work because of the residual stream design itself—early layers already inject directional info pointing toward the next token; injecting the steered direction early lets downstream frozen layers follow and amplify it (consistent with undergrad paper claim, needs empirical proof).
  - *Verification Note:* Disable mid/upper adapters (run only layers `0–4`) and measure cosine similarity between early perturbation $\delta_{0..4}$ and downstream frozen deltas $\Delta_{5..35}$, plus prefix activation patching.

- **A2 — Relative depth $\rho_\ell = (\ell + 0.5)/L$ transfers functionally across backbones**
  - *Status:* Unproven at convergence (only 10–25 step Colab smoke runs).
  - *Yodha's Note:* Not a personal assumption; good architectural check to verify later.

- **A3 — `block_output` is the optimal hook site (vs. intra-block sites)**
  - *Status:* Untested.
  - *Yodha's Hypothesis:* Attention correlates/routes across tokens while MLP gates/recalls candidates; wants an ablation across intra-block sites + combined.
  - *Technical Note:* In sequential Pre-LN Transformers (LLaMA, Qwen3, SmolLM2), `post_attn` and `pre_mlp` are the exact same tensor. The 3 distinct intra-block sites to ablate (+ combined) are: `block_input` (before Attention), `post_attn` / `pre_mlp` (between Attention and MLP), and `block_output` (after MLP).

- **A4 — `rms_matched` and `norm_bounded` outperform `raw` at full training scale**
  - *Status:* Untested at full convergence (structural + smoke verified only).
  - *Role:* Engineering/scale-invariance verification across models.

- **A5 — Residual highway topology (Pre-LN vs. OLMo-2 Post-Sublayer-LN) affects stability/steerability**
  - *Status:* Untested at training scale (`OLMo-2` live GPU run deferred).
  - *Yodha's Note:* Treated as a stability check rather than a strong steerability claim.

---

## 2. Loss Function & Gradient Conflict

- **A6 — "KL is bullshit" / KL collapsed multi-band runs due to CE-vs-KL gradient conflict + unmasked `batchmean`**
  - *Status:* Hypothesized, not yet directly proved (`cos(grad_CE, grad_KL)` and masked-KL / agreement-only KL A/B not yet run).

- **A7 — Unbounded CE over-cooks the residual stream and drives semantic leakage / calibration loss**
  - *Status:* Untested hypothesis (no A/B yet against Clamped CE or Hard-Negative Margin).

- **A8 — Static cosine anchor loss is mostly a placebo / weak constant bias**
  - *Status:* Qualitatively observed (`5-each-noanchors`), not yet rigorously proved empirically.
  - *Verification Note:* Run `anchor_weight = 0.0` vs. `1.0` across 3 seeds and log: (1) gradient norm ratio $\|\nabla \mathcal{L}_{\text{anchor}}\| / \|\nabla \mathcal{L}_{\text{CE}}\|$, (2) gradient cosine $\cos(\nabla \mathcal{L}_{\text{CE}}, \nabla \mathcal{L}_{\text{anchor}})$, and (3) quantitative identity / math / style metrics.

- **A9 — Depth-asymmetric CE weights beat uniform CE weights**
  - *Status:* Unproven and **config-inverted relative to hypothesis!**
  - *Yodha's Hypothesis:* Asymmetric weights help *stability* (not raw performance) because the residual stream makes big nudges early and small sharpening edits late—so **lower layers should have higher weight and middle/upper layers should have lower/no weight** to avoid oversteering upper layers.
  - *Critical Catch:* Current `configexample.yaml` has the **exact opposite (back-loaded)** weights: `upper_ce_weight: 1.0`, `middle_ce_weight: 0.5`, `lower_ce_weight: 0.1`. Front-loaded (`1.0 / 0.5 / 0.1`) vs. uniform (`1.0 / 1.0 / 1.0`) vs. back-loaded (`0.1 / 0.5 / 1.0`) has never been tested head-to-head.

---

## 3. Proposed Math Rework (Deferred Until Current Setup Is Tested)

- **A10 — Tone/sincerity ("honest vibe") and entity identity (`Qwen` vs. `ReInE`) occupy separable/orthogonal subspaces**
  - *Status:* Untested on our host model (grounded in Linear Representation Hypothesis / Superposition literature; needs direct linear probing on our host to measure actual cosine overlap).

- **A11 — Teacher-forced `[sysprompt + x + y]` vs. `[x + y]` yields a better, in-manifold hidden target $h^+$ than static `instruction_prompt.txt`**
  - *Status:* Untested exploratory idea (worth testing *after* current baseline diagnostics).

- **A12 — Surprise-Masking ($\text{CE}(z^+_t, y_t) \le \tau_{\text{agree}}$) prevents `"I'm Qwen"` leakage into Vibe Loss**
  - *Status:* Untested exploratory idea.

- **A13 — Contrastive Vibe Loss (Triplet or Delta-Matching) + Clamped CE outperforms Clamped-CE-only**
  - *Status:* Untested exploratory idea.

---

## 4. Temporal Dynamics, CoT (`<think>`), & Gating

- **A14 — `include_think: true` lobotomized math due to synthetic CoT quality in `tunedataset_600v2.jsonl` (not inherent CoT-supervision incompatibility)**
  - *Status:* Untested (no run with host-generated / high-quality CoT traces).

- **A15 — Adversarial identity slip under `include_think: false` is causally driven by high-entropy `<think>` bifurcation tokens entering the KV cache (KV-cache hysteresis)**
  - *Status:* Inferred from qualitative transcripts; needs token-level entropy logging and KV/activation patching.

- **A16 — Always-on hooks drive semantic leakage into neutral factual queries, and dynamic gating (`gate_fn`) can prevent it**
  - *Status:* Untested (requires a formal semantic-leakage eval suite first).

---

## 5. Mechanistic ($S_3$) & Comparative Claims

- **A17 — ReINE builds a cleaner distributed state-tracking circuit than Full-FT on $S_3$ (adapter-driven vs. depth-intrinsic)**
  - *Status:* Provisional / confounded (single seed, Full-FT still descending at epoch 6; V4 cells `allwc`, `shiftup` `[21–25]`, and reversed composition `persona -> S3` still unrun).

- **A18 — ReINE uniquely beats or complements fair peers (CoT-matched LoRA, LoReFT, CAA)**
  - *Status:* Unproven (thesis LoRA baseline lacked CoT supervision; LoReFT and CAA not yet benchmarked).

---

## 6. Phase 2.5 — Just-for-Fun Exploratory Side-Experiment (Rajah / Kamea)

- **A19 — Zero-Training Structured Matrix (Rajah / Kamea) Residual Injection**
  - *Status:* Phase 2.5 (just for fun — if an effect shows up, document it; otherwise ignore and move on). Zero training, zero dataset, pure inference-time ReINE hook.
  - *Matrices:* Traditional planetary magic squares — **Venus** ($7 \times 7$, 1–49, magic constant 175) and **Mars** ($5 \times 5$, 1–25, magic constant 65) — tested at equal perturbation norms across architectures (`Qwen3`, `Llama`, `SmolLM`, `Phi`, `OLMo`) against controls (baseline, random $7\times 7$/$5\times 5$, permuted Venus/Mars, constant matrix, rotations/reflections) plus sign reversal ($\pm\alpha$) across valence/warmth/aggression/assertiveness/conflict metrics.
  - *Two Injection Arms Compared Head-to-Head:*
    1. **Arm I — Vector Injection (GPT's original proposal):** Flatten $\hat{R}$ to $r = \operatorname{vec}(\hat{R})$ and inject $h'_\ell = h_\ell \pm \alpha Q_R r$ via fixed orthonormal $Q_R \in \mathbb{R}^{d \times n^2}$. *Caveat:* Because any permutation $P$ is orthogonal, $Q_R (P r) \stackrel{d}{=} Q_R r$, so this arm mathematically erases 2D arrangement and doubles as an untrained random-direction sensitivity & sign-flip control.
    2. **Arm II — Linear Operator Comparator (preserves 2D/spectral structure):** Apply $\hat{R}$ directly as a matrix operator inside the ReINE bottleneck, $h'_\ell = h_\ell \pm \alpha\, W_{\text{up}} \hat{R} W_{\text{down}} h_\ell$ (shared fixed orthonormal $W_{\text{down}} \in \mathbb{R}^{n \times d}$, $W_{\text{up}} \in \mathbb{R}^{d \times n}$ across arms), so the magic square's genuine matrix invariants (eigenvalues, singular values, spectral gap, $\mathbf{1}$-eigenvector) survive and differ from permuted/random controls.

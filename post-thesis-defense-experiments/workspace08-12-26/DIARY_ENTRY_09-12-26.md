## 09-12-2026

> **Disclaimer — AI-Assisted, Not AI-Generated**
>
> This experiment entry is **AI-assisted**, not AI-generated. AI was used primarily for **execution**: implementing the refactored scripts to specification, running the automated test harness and deterministic verification checks, and formatting/logging run telemetry. The research idea, conceptual reframing, architectural direction, thought process, critical review (including catching untested `float16` edge cases), and all scientific decisions outside execution and deterministic checking remain entirely mine (Yodha).

### Making ReINE Model-Agnostic Across Transformer Architectures (Pillar 1 Refactor)

Experimented using Google Colab (`colab-cli`, Tesla T4 14.6 GB VRAM, `torch 2.14.1+cu130`, `transformers 5.27.0`)

workspace folder: `post-thesis-defense-experiments/workspace08-12-26/` (architecture study & blueprint in `MODEL_AGNOSTIC_REINE_REPORT.md` / `.pdf`)

After stepping back from the July ablations, my view of ReINE shifted from "a shallow-layer PEFT trick to beat LoRA on persona" to **a decoupled, non-destructive live runtime intervention layer for Transformers** (documented in `first-stone.md` and `new-goal.md`). Before running any deeper mechanistic experiments, the biggest bottleneck was that our codebase was still hardcoded to Qwen3/LLaMA:

- `adapter.py` only checked `base_model.transformer.h` and `base_model.model.layers` (and `chat_adapter.py` hardcoded `base.model.layers`), breaking immediately on models like `GPT-NeoX`/`Pythia` (`gpt_neox.layers`).
- Layer bands (`[0-4]`, `[12-16]`, `[25-29]`) were raw integer indices rather than normalized depth, which shifted relative depth on 30-layer models and silently overflowed on 24-layer models.
- `train_adapter.py` computed `F.kl_div(..., reduction="batchmean")` over unmasked prompt + padding tokens (explaining the `575–921` KL spikes in the July runs) and ran a redundant base forward pass even when all KL weights were `0.0`.
- Across open-weight Transformer families (audited directly from `transformers` `DecoderLayer.forward` source code + HuggingFace `config.json` without downloading weights), residual wiring varies wildly: sequential Pre-RMSNorm (`Llama`/`SmolLM2`, `Qwen3`, `Phi-4-Mini`), **parallel** Pre-LayerNorm (`Pythia`/`GPT-NeoX`, which has no intermediate mid-block residual state at all), **Post-Sublayer RMSNorm** (`OLMo-2`, which has no `input_layernorm` so sublayers read raw unnormalized residual states directly), and $\mu\text{P}$ `residual_multiplier` (`Granite-3.1`, $\alpha_{\text{res}} = 0.22$).

#### What Changed in the Refactor (`adapter.py`, `train_adapter.py`, `chat_adapter.py`, `config.yaml`)

1. **Two-stage model-agnostic block discovery & topology classification:** `discover_transformer_blocks()` checks canonical HF paths (`model.layers`, `gpt_neox.layers`, `transformer.h`, multimodal wrappers, etc.) with a generic `nn.ModuleList` scanner fallback and classifies `sequential_pre_ln`, `parallel_pre_ln`, `post_sublayer_ln`, `sandwich_4norm`, and `mup_scaled_pre_ln`.
2. **True residual-highway guarantee (`block_output` + automated `verify_residual_highway` probe):** Source inspection showed naive intra-block hooks fail across families (e.g., `post_attention_layernorm` has three incompatible meanings across `Llama`, `OLMo-2`, and `Pythia`, and Python aliases `residual = hidden_states` before calling it). Hooking `block_output` is the universal invariant locus on the true residual highway, verified at init with a $5\,\text{ms}$ radial-impulse probe ($\delta = \epsilon h^{(0)}$).
3. **Cell-centered midpoint relative-depth bands ($\rho \in [0, 1]$):** Canonical intervals `[0.00, 0.14]`, `[0.33, 0.47]`, `[0.69, 0.83]` reproduce Qwen3-4B's `[0-4]/[12-16]/[25-29]` 1-to-1 while cleanly resolving to `[0-3]/[11-14]/[22-26]` on 32-layer models and `[0-2]/[8-10]/[17-19]` on 24-layer `Pythia`.
4. **Scale-invariant gradients without changing ReINE's bottleneck formula:** Kept `MicroAdapter`'s exact `(down, up, scaling)` parameters and inference function class (`raw`), adding `scale_mode: "rms_matched"` (unit-RMS internal input + stop-grad RMS restore) and `"norm_bounded"` (smooth $\tanh$ cap on $\|\Delta h\|_2 / \|h\|_2 \le \tau$), plus an optional `gate_fn(h)` hook for future temporal gating:

$$
\hat{h}^{(\ell)} = \frac{h^{(\ell)}}{\operatorname{RMS}(h^{(\ell)})}, \qquad \Delta h^{(\ell)} = \operatorname{sg}\!\left(\operatorname{RMS}(h^{(\ell)})\right) \cdot \gamma^{(\ell)} W_{\text{up}}^{(\ell)} W_{\text{down}}^{(\ell)}\!\left(\operatorname{Dropout}(\hat{h}^{(\ell)})\right)
$$

5. **Training fixes:** Token-masked KL (skipping the base forward pass when KL weights are `0.0`), `strip_think: "auto"` for non-thinking hosts, configurable `dtype` (`auto`/`fp16`/`bf16`/`fp32`), warmup-cosine LR scheduling, per-layer $\|\Delta h\|/\|h\|$ telemetry, and automatic log teeing.

#### Verification Results (Colab Tesla T4, `OVERALL STATUS: ALL_PASSED`)

Selected four ungated, anonymous-pull verified HuggingFace test candidates across four distinct families: `HuggingFaceTB/SmolLM2-360M-Instruct` (`llama`), `EleutherAI/pythia-410m-deduped` (`gpt_neox`), `Qwen/Qwen3-4B` (`qwen3`), and `allenai/OLMo-2-1124-7B-Instruct` (`olmo2`).

- **Tier-A Zero-Weight Structural Suite (6/6 PASS in ~22s on Colab):** Verified block discovery, topology tag, `verify_residual_highway`, step-0 exact identity (`0.0` diff), `rms_matched == raw` eval equivalence (`< 1e-5`), `norm_bounded` cap (`<= 0.1502`), frozen-host backward pass ($\nabla \Theta_{\text{host}} = 0$), and checkpoint reload round-trip across `SmolLM2-360M` (`hw_cos=0.9900`), `pythia-410m` (`gpt_neox.layers`, `parallel_pre_ln`, `hw_cos=0.9999`), `Qwen3-4B` (`hw_cos=0.9917`), `Phi-4-Mini` (`hw_cos=0.9917`), `OLMo-2-7B` (`post_sublayer_ln`, `hw_cos=0.6464`, `norm_ratio=1.54`), and `Granite-3.1-8B` (`mup_scaled_pre_ln`, `hw_cos=0.9998`).
- **Tier-B Live Colab T4 GPU Smoke Runs (3/3 PASS using the exact same `config.yaml`, changing only `--model_name`):**
  - `HuggingFaceTB/SmolLM2-360M-Instruct` (25 steps, 13/32 layers, 399k params / 0.11%): `ce=1.7502`, `anchor=0.0727`, `within_block_rel_err=0.0`, `next_block_cos=0.9716`, `1.141 GB` VRAM, `39.3s`.
  - `EleutherAI/pythia-410m-deduped` (25 steps, `gpt_neox.layers`, 9/24 layers, 295k params / 0.07%): `ce=2.5180`, `anchor=0.2124`, `within_block_rel_err=0.0`, `next_block_cos=0.9960`, `1.011 GB` VRAM, `32.6s`.
  - `Qwen/Qwen3-4B` (10 steps, 15/36 layers `[0-4]/[12-16]/[25-29]`, 1.23M params / 0.03%): `ce=2.3861`, `anchor=0.1685`, `within_block_rel_err=0.0`, `next_block_cos=0.6612`, `next_block_norm_ratio=4.097`, `9.719 GB` VRAM, `297.7s`.
  - `allenai/OLMo-2-1124-7B-Instruct`: Structurally verified in Tier-A; live 7B GPU run deferred to a >=20 GB VRAM runtime (L4/A100) to avoid OOM on T4.

#### Interesting Real Edge Cases Caught During Testing

- **`padding_idx=0` trap in `verify_residual_highway`:** `Phi-4-Mini`, `OLMo-2`, and `Granite-3.1` map token ID `0` to the exact zero vector, so probing with `[0, 0]` yielded a zero hidden state. Fixed by probing with `[1, 2]`.
- **Empirical confirmation of Euler's theorem on `OLMo-2` vs. Pre-LN:** All five Pre-LN models gave `next_block_cos = 0.990–0.9999` under a radial impulse (since $J_{\text{RMSNorm}}(h)\cdot h = \mathbf{0}$), whereas `OLMo-2` (no `input_layernorm`) gave `next_block_cos = 0.6464` and `next_block_norm_ratio = 1.5418` (unattenuated skip highway + active raw sublayer coupling).
- **Pretrained `Qwen3-4B` early-layer amplification in `float16`:** On real pretrained `Qwen3-4B` weights in `float16`, layer 1 amplified the layer-0 radial impulse by **`4.10×`** (`next_block_norm_ratio = 4.097`, `within_block_rel_err = 0.0`), showing how strong pretrained layer-0→1 gain is compared to random-init weights.

Next up: full 5-epoch `raw` vs. `rms_matched` A/B runs with dual evaluation (identity stress test + math/factual collateral-damage benchmarks) across the four candidate families.

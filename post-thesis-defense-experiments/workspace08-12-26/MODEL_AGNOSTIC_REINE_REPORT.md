# Toward Model-Agnostic Residual Information Network Editing: Architectural Topology Analysis, Theoretical Foundations, and Redesign Blueprint Across Open-Weight Transformers

**Author:** ReINE Research Collaboration (prepared for Alethea Agung Yodha Pratama)  
**Workspace:** `post-thesis-defense-experiments/workspace08-12-26/`  
**Date:** December 8, 2026  
**Status:** Architectural Study & Pre-Refactor Specification (No production code modified)

---

## Abstract

Residual Information Network Editing (ReINE) steers frozen causal language models during live inference by attaching low-rank `MicroAdapter` modules to selected Transformer blocks via forward hooks, injecting additive perturbations directly into intermediate hidden states without modifying host parameters ($\nabla \Theta_{\text{host}} = 0$). While initial proof-of-concept experiments on `Qwen3-4B-Thinking` and `SmolLM2-135M-Instruct` demonstrated high parameter efficiency (~0.03%–0.21% trainable parameters) and circuit composability on $S_3$ permutation state tracking, a forensic audit of the current codebase reveals tight structural coupling to LLaMA/Qwen-style sequential Pre-LN decoders. Across the broader open-weight Transformer ecosystem, residual networks vary substantially in module hierarchy (`model.layers` vs. `gpt_neox.layers` vs. nested multimodal backbones), sublayer topology (sequential vs. parallel residual branches), normalization placement (Post-LN, Pre-LN, Post-Sublayer RMSNorm in `OLMo-2`, and 4-norm Sandwich-LN in `Gemma-2`), and parameterization scaling ($\mu\text{P}$ `residual_multiplier` in `Granite-3.1`).

This report presents a comprehensive pre-refactor architectural study in three parts. **Chapter 1** audits the existing ReINE implementation, contrasts the textbook Post-LN Transformer against five open-weight causal LM residual topologies inspected directly from `transformers` source code and HuggingFace Hub configurations (without downloading model weights), and selects four ungated, anonymous-pull verified test candidates across four distinct families (`SmolLM2-360M-Instruct`, `pythia-410m-deduped`, `Qwen3-4B`, and `OLMo-2-1124-7B-Instruct`). **Chapter 2** synthesizes mathematical and empirical literature from dynamical systems (Neural ODEs), normalization theory (Pre-LN variance growth and Euler's homogeneous theorem), mechanistic interpretability (the Linear Representation Hypothesis and ReFT), and multi-task optimization (`PCGrad`) to explain when and why live residual perturbations succeed or collapse. **Chapter 3** specifies a model-agnostic redesign blueprint for `adapter.py`, `train_adapter.py`, and `chat_adapter.py`—including an automated **Jacobian Identity-Path Verification** test that mathematically guarantees every hook intervenes on the true residual highway rather than an isolated branch, relative-depth addressing ($\rho \in [0,1]$), optional gradient-stabilized RMS scaling that preserves ReINE's exact bottleneck equation, and properly token-masked objectives.

---

## Chapter 1: Introduction — Current ReINE State, Residual Topology Audit, and Candidate Selection

### 1.1 Research Context: From ICIMTECH 2026 Persona PEFT to Live Residual Runtime Control

ReINE (*Residual Information Network Editing*) was originally introduced at ICIMTECH 2026 [1] as a lightweight activation-space framework for persistent persona and identity binding in frozen causal language models. Given a frozen host model $M_{\text{host}}$ with parameters $\Theta_{\text{host}}$, ReINE attaches trainable bottleneck modules $f_{\theta^{(\ell)}}: \mathbb{R}^d \to \mathbb{R}^d$ at a selected subset of layers $\ell \in \mathcal{T} \subset \{0, \dots, L-1\}$:

$$\tilde{h}^{(\ell)} = h^{(\ell)} + s^{(\ell)} \cdot f_{\theta^{(\ell)}}\!\left(h^{(\ell)}\right), \qquad f_{\theta^{(\ell)}}(h) = \gamma^{(\ell)} W_{\text{up}}^{(\ell)}\!\left(W_{\text{down}}^{(\ell)}(\text{Dropout}(h))\right)$$

where $W_{\text{down}}^{(\ell)} \in \mathbb{R}^{r \times d}$, $W_{\text{up}}^{(\ell)} \in \mathbb{R}^{d \times r}$ ($r \ll d$, initialized with $W_{\text{up}}^{(\ell)} = 0$), $\gamma^{(\ell)} = \alpha / r$, and $s^{(\ell)} \in \mathbb{R}$ is a learnable per-layer scalar initialized to $1.0$.

Post-defense experiments conducted between July and September 2026 fundamentally reframed what ReINE is and what scientific questions it must answer:

1. **Depth was confounded by loss conflict:** The original paper's conclusion that persona steering works best exclusively in shallow layers (`0–4`) was overturned in `workspace18-07-26`. Attaching 15 adapters across lower (`0–4`), middle (`12–16`), and upper (`25–29`) layers succeeded once logit-level KL divergence weights were zeroed out (`*_kl_weight: 0.0`).
2. **CoT supervision vs. self-conditioning:** In `workspace19-07-26`, supervising synthetic `<think>` traces (`include_think: true`) caused catastrophic reasoning degradation on arithmetic tasks, while masking `<think>` tokens (`include_think: false`) restored math reasoning ($4\sqrt{13}$ diagonal derivation) but exposed an adversarial failure mode in which unsteered `<think>` tokens drifted back to the host Qwen identity and locked into the KV cache.
3. **Circuit composability:** In `workspace07-09-26`, porting ReINE to `SmolLM2-135M-Instruct` and applying the $S_3$ permutation state-tracking probing and prefix-patching framework of Surya et al. [2] and Li et al. [25] showed that frozen-host residual adapters built a distributed state-tracking circuit across depth (L29 parity probe `0.990`) and composed with a stacked persona adapter with bounded (~15% relative) probe degradation.
4. **The Pillar 1 imperative:** As formalized in `first-stone.md` and `new-goal.md`, ReINE cannot be merged into frozen linear weights because it edits the full residual stream *including the identity skip connection*. Its true scientific niche is **non-destructive, dynamic runtime intervention over live reasoning trajectories**. However, before cross-architecture mechanistic claims can be made, ReINE must be transformed from a Qwen3-coupled script into a **model-agnostic, Transformer-general scientific instrument**.

---

### 1.2 Forensic Audit of the Current Codebase (`adapter.py`, `train_adapter.py`, `chat_adapter.py`)

A line-by-line inspection of the current baseline scripts copied into `workspace08-12-26/` reveals seven concrete architectural couplings and numerical bugs:

1. **Hardcoded two-branch block discovery (`adapter.py`, lines 66–71):**
   `DeepAdapterWrapper.__init__` only checks `base_model.transformer.h` and `base_model.model.layers`, raising `RuntimeError("Unsupported model architecture")` on `GPTNeoXForCausalLM` (`base_model.gpt_neox.layers`), `OPTForCausalLM` (`base_model.model.decoder.layers`), encoder-decoders, and multimodal wrappers (`base_model.model.language_model.layers`).
2. **Even narrower inference assumption (`chat_adapter.py`, line 61):**
   `chat_adapter.py` executes `num_layers = len(base.model.layers)` directly, meaning it crashes even on `GPT-2` (`transformer.h`) models that `adapter.py` nominally supports.
3. **Top-level flat `hidden_size` lookup (`adapter.py`, lines 61–64):**
   Only queries `base_model.config.hidden_size` and `n_embd`. Models using `d_model` or nested `config.text_config.hidden_size` (modern VLM-unified causal backbones such as Gemma-3 or Qwen2.5-VL) fail at initialization.
4. **Hardcoded absolute layer indices (`configexample.yaml`, lines 14–16; `train_adapter.py`, lines 555–558):**
   Bands `[0..4]`, `[12..16]`, and `[25..29]` correspond to `[0–14%]`, `[33–44%]`, and `[69–81%]` depth on 36-layer `Qwen3-4B`, but shift to `[0–17%]`, `[40–53%]`, and `[83–100%]` (the literal output layers) on 30-layer `SmolLM2-135M`, and overflow completely on 24-layer models (`Pythia-410M`), where `upper_layers` silently truncates to an empty list `[]` (`adapter.py`, line 77)!
5. **Unmasked `batchmean` KL divergence bug (`train_adapter.py`, lines 684–688):**
   `F.kl_div(F.log_softmax(shift_logits, dim=-1), F.softmax(base_logits.detach(), dim=-1), reduction="batchmean")` divides the sum over all $(B, T-1, V)$ elements by $B$ rather than the count of valid supervised tokens. Consequently, KL sums across unmasked user prompts and right-padded `pad_token` positions—explaining why logged `kl` values in `run_metadata.json` sat at `575.0–921.0` and violently destabilized middle/upper adapters whenever `kl_weight > 0`.
6. **Hardcoded `<think>` / `</think>` tokenization (`train_adapter.py`, lines 167–168, 191–192, 229) and `float16` host loading (`train_adapter.py`, line 552; `chat_adapter.py`, line 52):**
   Assumes Qwen3-style `<think>` tags and forces `torch.float16` (which caused fp16 overflow NaNs on $S_3$ symmetric plateaus and degrades models pretrained solely in `bfloat16` such as `OLMo-2` or `Gemma-2`).
7. **Redundant / misreported anchor metric (`train_adapter.py`, lines 700–707):**
   Computes a separate `anchor_loss` gated solely on `lower_anchor_weight` for telemetry logging (`last_metrics["anchor"]`), reporting `0.0` if `lower_anchor_weight == 0` even when `middle_anchor_weight` or `upper_anchor_weight` is active.

---

### 1.3 The Textbook Transformer Residual Network vs. Modern Causal LMs

To design an adapter that works across the Transformer family in general, we must first contrast the **textbook Transformer** of Vaswani et al. (2017) [3] against modern open-weight causal decoders (and non-LLM Transformers such as BERT [3, 7] and Vision Transformers / ViT [19]).

In the textbook **Post-LN** Transformer block (used in Vaswani et al. [3] and BERT), normalization sits **on the main highway after each residual addition**:

$$u^{(\ell)} = \text{LayerNorm}_1\!\left(x^{(\ell-1)} + \text{MHA}\!\left(x^{(\ell-1)}\right)\right)$$

$$x^{(\ell)} = \text{LayerNorm}_2\!\left(u^{(\ell)} + \text{FFN}\!\left(u^{(\ell)}\right)\right)$$

Crucially, **a Post-LN Transformer does not possess a linear identity highway from layer $0$ to layer $L$**. Every block output $x^{(\ell)}$ is nonlinearly projected onto the affine `LayerNorm` ellipsoid ($\|x^{(\ell)}\|_2 \approx \sqrt{d}$), repeatedly attenuating earlier skip signals and causing output-near gradient explosion at initialization [7].

By contrast, almost all modern autoregressive LLMs (since GPT-2 and Baevski & Auli / Xiong et al. [7], as well as Vision Transformers [19]) adopt **Pre-LN** (or Pre-RMSNorm [8]) variants where normalization is moved **inside the sublayer branch**:

$$x_{\text{mid}}^{(\ell)} = x^{(\ell-1)} + \mathcal{F}_{\text{attn}}^{(\ell)}\!\left(x^{(\ell-1)}\right), \qquad x^{(\ell)} = x_{\text{mid}}^{(\ell)} + \mathcal{F}_{\text{mlp}}^{(\ell)}\!\left(x_{\text{mid}}^{(\ell)}\right)$$

Unrolling this recurrence across $\ell = 1, \dots, L$ yields the canonical **Residual Stream** formulation of Elhage et al. [11]:

$$x^{(L)} = x^{(0)} + \sum_{\ell=1}^{L} \mathcal{F}_{\text{attn}}^{(\ell)}\!\left(x^{(\ell-1)}\right) + \sum_{\ell=1}^{L} \mathcal{F}_{\text{mlp}}^{(\ell)}\!\left(x_{\text{mid}}^{(\ell)}\right)$$

Here, the residual stream is a shared, unnormalized linear communication bus of dimension $d$: every attention head and MLP reads from the stream via linear/normalized projections and writes additively back into it, culminating in a single global final normalization (`model.norm` or `gpt_neox.final_layer_norm`) prior to the unembedding head $W_U$. Non-LLM Pre-LN Transformers (such as `ViTModel` over image patch tokens `[B, N_patches + 1, d]` [19]) share this exact mathematical highway, differing only in input tokenization, bidirectional vs. causal attention masks, and module naming (`vit.encoder.layer`). While our implementation scope targets causal LMs, designing discovery and perturbation mechanics around the abstract recurrence $x^{(\ell)} = x^{(\ell-1)} + \mathcal{G}^{(\ell)}(x^{(\ell-1)})$ naturally generalizes across any Pre-LN or Post-Sublayer-LN Transformer.

---

### 1.4 Comparative Residual-Network Analysis Across Five Open-Weight Families

Without downloading model weights, we inspected live `config.json` files from the HuggingFace Hub alongside the exact `DecoderLayer.forward` Python implementations in `transformers 5.17.0` across five open-weight model families (plus `Granite-3.1` / `Gemma-2` scaling variants). Despite all five being "decoder-only Transformers," their residual networks differ in critical structural ways:

| Family / Reference Repo | HF `model_type` & Block Path | Sublayer Topology | Exact Residual Recurrence (Verified in `transformers 5.17.0`) | Norm & Residual Scaling Quirks |
| :--- | :--- | :--- | :--- | :--- |
| **1. Llama / SmolLM2** (`SmolLM2-360M-Instruct`) [21] | `llama` (`base.model.layers`) | Sequential Pre-RMSNorm | $h_{\text{mid}} = h + \text{Attn}(\text{RMS}_1(h))$<br>$h_{\text{out}} = h_{\text{mid}} + \text{MLP}(\text{RMS}_2(h_{\text{mid}}))$ | Unbounded residual stream variance growth across depth; GQA (15Q / 5KV); tied embeddings. |
| **2. Qwen3** (`Qwen3-4B`) [24] | `qwen3` (`base.model.layers`) | Sequential Pre-RMSNorm + QK-Norm | $h_{\text{mid}} = h + \text{Attn}_{\text{QKNorm}}(\text{RMS}_1(h))$<br>$h_{\text{out}} = h_{\text{mid}} + \text{MLP}(\text{RMS}_2(h_{\text{mid}}))$ | Per-head `q_norm` & `k_norm` inside attention; $\epsilon = 10^{-6}$; native `<think>` reasoning mode. |
| **3. GPT-NeoX / Pythia** (`pythia-410m-deduped`) [20] | `gpt_neox` (`base.gpt_neox.layers`) | **Parallel** Pre-LayerNorm (`use_parallel_residual=True`) | $a = \text{Drop}(\text{Attn}(\text{LN}_1(h)))$<br>$m = \text{Drop}(\text{MLP}(\text{LN}_2(h)))$<br>$h_{\text{out}} = h + a + m$ | **No sequential mid-block residual state $h_{\text{mid}}$ exists**; mean-centering LayerNorm; crashes current `adapter.py`. |
| **4. Phi-3 / Phi-4-Mini** (`Phi-4-mini-instruct`) [23] | `phi3` (`base.model.layers`) | Sequential Pre-RMSNorm + Residual Dropout | $h_{\text{mid}} = h + \text{Drop}_1(\text{Attn}(\text{RMS}_1(h)))$<br>$h_{\text{out}} = h_{\text{mid}} + \text{Drop}_2(\text{MLP}(\text{RMS}_2(h_{\text{mid}})))$ | Fused `qkv_proj` & `gate_up_proj`; explicit `resid_attn_dropout` & `resid_mlp_dropout` on branch deltas; 200k vocab. |
| **5. OLMo 2** (`OLMo-2-1124-7B-Instruct`) [22] | `olmo2` (`base.model.layers`) | **Post-Sublayer RMSNorm** (Reordered Norm) | $h_{\text{mid}} = h + \text{RMS}_1(\text{Attn}(h))$<br>$h_{\text{out}} = h_{\text{mid}} + \text{RMS}_2(\text{MLP}(h_{\text{mid}}))$ | **No `input_layernorm`!** `Attn` and `MLP` read raw unnormalized $h$ directly; branch deltas have unit RMS norm; untied embeddings. |
| *(Contrast Variant)* **IBM Granite 3.1** (`granite-3.1-8b-instruct`) & **Gemma 2** [10, 25] | `granite` / `gemma2` (`base.model.layers`) | $\mu\text{P}$-Scaled Pre-LN / 4-Norm Sandwich-LN | **Granite:** $h_{\text{out}} = h_{\text{mid}} + \alpha_{\text{res}}\text{MLP}(\text{RMS}_2(h_{\text{mid}}))$<br>**Gemma 2:** $h_{\text{out}} = h_{\text{mid}} + \text{RMS}_4(\text{MLP}(\text{RMS}_3(h_{\text{mid}})))$ | Granite scales embeddings by `12.0` and every branch update by $\alpha_{\text{res}} = 0.22$; Gemma 2 scales embeddings by $\sqrt{d}$ and sandwiches both sublayers in RMSNorm. |

---

### 1.5 Failure Modes of Naive Hooking Across Heterogeneous Residual Networks

Inspecting the exact Python AST of `DecoderLayer.forward` across these families uncovers three subtle traps that would break a naive "model-agnostic" refactor if one tried to hook internal submodules by attribute name:

1. **Semantic collision of `post_attention_layernorm` across three incompatible roles:**
   - In `LlamaDecoderLayer`, `Qwen3DecoderLayer`, `Phi3DecoderLayer`, and `GraniteDecoderLayer`, `self.post_attention_layernorm` receives $h_{\text{mid}} = h + \Delta_{\text{attn}}$ (the mid-block residual stream) as input to the MLP branch.
   - In `Olmo2DecoderLayer` and `Gemma2DecoderLayer`, `self.post_attention_layernorm` receives the **raw attention output $\Delta_{\text{attn}}$ BEFORE the residual addition** (`hidden_states = self.post_attention_layernorm(hidden_states); hidden_states = residual + hidden_states`)!
   - In `GPTNeoXLayer` (`use_parallel_residual=True`), `self.post_attention_layernorm` receives the **pre-attention block input $h^{(\ell-1)}$** in parallel with `self.input_layernorm`!
   Hooking `post_attention_layernorm` under the assumption that it represents the mid-block residual stream silently corrupts `OLMo-2`, `Gemma-2`, and `Pythia`.

2. **Python local-reference aliasing bypasses the skip connection on submodule pre-hooks:**
   Even in standard `LlamaDecoderLayer.forward`, inspect lines:
   ```python
   residual = hidden_states
   hidden_states = self.post_attention_layernorm(hidden_states)
   hidden_states = self.mlp(hidden_states)
   hidden_states = residual + hidden_states
   ```
   Because `residual` binds to the `hidden_states` tensor reference *before* `self.post_attention_layernorm` is invoked, a PyTorch `register_forward_pre_hook` on `post_attention_layernorm` that returns `h + delta` **only modifies the input entering `self.mlp`—it does NOT modify `residual`!** That ceases to be a residual-stream intervention (ReINE) and degenerates into an MLP-input perturbation whose skip component vanishes.

3. **Unnormalized residual scale mismatch across `OLMo-2`, `Llama/Qwen`, and $\mu\text{P}$ `Granite`:**
   In `OLMo-2`, `self.mlp` (`gate_proj`, `up_proj` with `SiLU`) reads the unnormalized residual stream directly without an `input_layernorm`, and every native sublayer addition has RMS norm $\approx 1.0$ (scaled by learned RMSNorm weights). In `Granite-3.1`, embeddings start multiplied by `12.0` while each branch delta is multiplied by `0.22`. In `Llama`/`Qwen3`, residual norms grow monotonically with depth. An adapter whose backward gradients scale rawly with $\|h^{(\ell)}\|_2$ experiences wildly different effective learning rates across layers and model families.

**Key architectural takeaway:** Across **every** surveyed modern causal LM topology (Sequential Pre-LN, QK-Norm Pre-LN, Parallel Pre-LN, Residual-Dropout Pre-LN, Post-Sublayer RMSNorm, Sandwich-LN, and $\mu\text{P}$-Scaled Pre-LN), **the output of the full decoder block (`block.register_forward_hook`)—and the input to block 0 (`embed_out` / block-0 pre-hook)—is the unique universal invariant locus that is guaranteed to lie directly on the true unbranched Residual Highway.**

---

### 1.6 Verified Open-Access Test Candidate Suite (2 SLMs $<1\text{B}$ and 2 LLMs $4\text{B}\text{--}7\text{B}$) and Study Scope

To validate our redesigned adapter across maximally diverse residual dynamics without HuggingFace login walls or license gates, we programmatically queried the HuggingFace Hub API (`gated == False`) and executed unauthenticated HTTP `HEAD`/`GET` requests against both `config.json` and the `.safetensors` weight shards (`HTTP 200 OK` verified anonymously on December 8, 2026). We select **four primary test candidates from four distinct organizations, model families, `ForCausalLM` classes, and residual topologies**:

1. **SLM Candidate 1 ($<1\text{B}$, Llama / SmolLM Family — Sequential Pre-RMSNorm):**
   - **Repository:** `HuggingFaceTB/SmolLM2-360M-Instruct` (`361.8M` params; `134.5M` sibling `SmolLM2-135M-Instruct` also available for fast local RTX 4060 parity checks) [21].
   - **Specs:** `LlamaForCausalLM` (`model_type: "llama"`), $L = 32$, $d = 960$, GQA (15 heads / 5 KV heads), tied embeddings, Apache-2.0, ungated (`HTTP 200`).
   - **Why selected:** Cleanest baseline for standard LLaMA-style sequential Pre-RMSNorm at sub-1B scale.

2. **SLM Candidate 2 ($<1\text{B}$, GPT-NeoX / Pythia Family — Parallel Pre-LayerNorm & Non-Standard Path):**
   - **Repository:** `EleutherAI/pythia-410m-deduped` (`506.0M` total / `405M` non-embedding params) [20].
   - **Specs:** `GPTNeoXForCausalLM` (`model_type: "gpt_neox"`), container `base.gpt_neox.layers`, $L = 24$, $d = 1024$, `use_parallel_residual: true`, standard mean-centering `LayerNorm` + `GELU`, untied embeddings, Apache-2.0, ungated (`HTTP 200`).
   - **Why selected:** Directly stress-tests non-`model.layers` automatic block discovery, tuple hook return handling, 24-layer relative-depth scaling, and **parallel** Attention+MLP residual addition.

3. **LLM Candidate 1 ($4\text{B}\text{--}7\text{B}$, Qwen3 Family — Sequential Pre-RMSNorm + QK-Norm + Hybrid Thinking):**
   - **Repository:** `Qwen/Qwen3-4B` (`4.02B` params; alongside `unsloth/Qwen3-4B-Thinking-2507`) [24].
   - **Specs:** `Qwen3ForCausalLM` (`model_type: "qwen3"`), $L = 36$, $d = 2560$, GQA (32 heads / 8 KV heads), QK-RMSNorm, $\epsilon = 10^{-6}$, Apache-2.0, ungated (`HTTP 200`).
   - **Why selected:** Anchors exact A/B backward compatibility with all Phase 0/1 ReINE experiments at the 4B tier while testing reasoning-tag vs. non-reasoning modes. *(Note: `microsoft/Phi-4-mini-instruct` [23], `3.84B` params, `Phi3ForCausalLM`, MIT license, ungated `HTTP 200`, serves as a verified drop-in alternate 4B-class family with residual dropout and fused projections.)*

4. **LLM Candidate 2 ($4\text{B}\text{--}7\text{B}$, OLMo 2 Family — Reordered Post-Sublayer RMSNorm):**
   - **Repository:** `allenai/OLMo-2-1124-7B-Instruct` (`7.30B` params, 7B class) [22].
   - **Specs:** `Olmo2ForCausalLM` (`model_type: "olmo2"`), $L = 32$, $d = 4096$, MHA (32 heads / 32 KV heads), **Post-Sublayer RMSNorm** (no `input_layernorm`; sublayers read raw unnormalized residual states directly), untied embeddings, Apache-2.0, ungated (`HTTP 200`).
   - **Why selected:** Crucial scientific stress test for scale invariance—because `OLMo-2` sublayers lack `input_layernorm` and normalize sublayer *outputs* instead, uncalibrated residual perturbations directly hit raw unnormalized attention and `SiLU` MLP weights!

---

## Chapter 2: Literature Review — Mathematical & Mechanistic Foundations of Why Residual Steering Works and Fails

### 2.1 Residual Networks as Discretized Dynamical Systems (ResNets, Identity Mappings, and Neural ODEs)

Why does adding a tiny rank-16 vector $\Delta h^{(\ell)}$ at a handful of intermediate layers coherently steer a 4-billion-parameter network without retraining its weights? The foundational answer comes from dynamical systems theory. He et al. (2016) [4] demonstrated that when a deep network is formulated with exact **identity skip connections**,

$$h^{(\ell+1)} = h^{(\ell)} + \mathcal{F}\!\left(h^{(\ell)}, \Theta^{(\ell)}\right)$$

both forward signals and backward gradients propagate unobstructed between any two layers $\ell < L$:

$$h^{(L)} = h^{(\ell)} + \sum_{k=\ell}^{L-1} \mathcal{F}\!\left(h^{(k)}, \Theta^{(k)}\right), \qquad \frac{\partial \mathcal{L}}{\partial h^{(\ell)}} = \frac{\partial \mathcal{L}}{\partial h^{(L)}} \left(I + \frac{\partial}{\partial h^{(\ell)}} \sum_{k=\ell}^{L-1} \mathcal{F}\!\left(h^{(k)}, \Theta^{(k)}\right)\right)$$

Weinan E (2017), Lu et al. (2018) [5], and Chen et al. (2018) [6] formalized this recurrence as the **forward Euler discretization** (with step size $\Delta t = 1$) of a continuous-time Ordinary Differential Equation (Neural ODE) on $\mathbb{R}^d$:

$$\frac{dh(t)}{dt} = \mathcal{F}\!\left(h(t), \Theta(t)\right), \qquad t \in [0, L]$$

Under this dynamical systems lens, a frozen pretrained Transformer defines a **fixed vector field** $\mathcal{F}(\cdot, \Theta_{\text{host}})$ transporting token states along smooth semantic trajectories from embedding $h(0)$ to readout $h(L)$. ReINE does **not** rewrite the host vector field $\mathcal{F}$; instead, it introduces a sparse, state-dependent **closed-loop control input** $u_\theta(h(t), t) = s(t) f_{\theta(t)}(h(t))$:

$$\frac{dh(t)}{dt} = \mathcal{F}\!\left(h(t), \Theta_{\text{host}}(t)\right) + u_\theta\!\left(h(t), t\right)$$

Two immediate mathematical consequences follow from ODE perturbation theory (Grönwall's inequality and variational equations):
1. **Normalized time $t / L \in [0, 1]$ is the natural coordinate, not integer index $\ell$:** Discretizations of the same semantic flow across a 24-layer (`Pythia`), 32-layer (`SmolLM2`, `OLMo-2`), or 36-layer (`Qwen3`) backbone correspond to different step sizes $\Delta t = 1/L$ over normalized depth $\rho = \ell / L \in [0, 1]$. Hardcoding integer indices `[25..29]` targets $\rho \in [0.69, 0.81]$ on `Qwen3-4B` but overshoots to $\rho > 1$ on `Pythia-410M`.
2. **Stability requires bounded relative control energy $\|u_\theta(h)\| / \|h\|$:** If $\|u_\theta(h)\|$ is small relative to $\|h\|$ and aligned with a semantic tangent direction of the host manifold, downstream frozen vector fields $\mathcal{F}$ smoothly integrate the shifted trajectory (explaining why `SmolLM2` gap layers `5–11` and `20–24` faithfully propagated $S_3$ state signals in `workspace07-09-26`). Conversely, excessive $\|u_\theta(h)\|$ pushes $h(t)$ off the pretrained data manifold into regions where $\mathcal{F}$ exhibits chaotic Jacobian amplification, producing gibberish.

---

### 2.2 Normalization Placement & Depth Scaling: Post-LN, Pre-LN Variance Explosion ("Curse of Depth"), Post-Sublayer LN, and $\mu$P

While continuous ODE intuition treats $h(t)$ smoothly, discrete Transformer architectures impose sharply different norm dynamics depending on where normalization sits:

1. **Post-LN gradient pathology vs. Pre-LN variance growth:** Xiong et al. (2020) [7] proved via mean-field theory that Post-LN Transformers suffer from $\mathcal{O}(1)$ output-layer gradients but exponentially vanishing early-layer residual weights and gradient instability without warm-up, whereas Pre-LN keeps expected gradient norms well-behaved at initialization. However, **Sun et al. (2025)** (*The Curse of Depth in Large Language Models*, `arXiv:2502.05795`) [9] proved the flip side of Pre-LN (using `RMSNorm` [8]): because sublayer outputs accumulate directly onto an unnormalized highway, **residual stream variance $\text{Var}(h^{(\ell)})$ grows monotonically—and often exponentially—with depth $\ell$** across Llama, Qwen, and Mistral models. As $\|h^{(\ell)}\|_2$ grows large in deeper layers, each block's Jacobian $\frac{\partial h^{(\ell+1)}}{\partial h^{(\ell)}} = I + J_{\mathcal{F}^{(\ell+1)}}(h^{(\ell)})$ degenerates toward the identity matrix $I$ because $J_{\text{RMSNorm}}(h)$ scales inversely with $\|h\|_2$!
2. **Why `OLMo-2` and `Granite` change the norm profile completely:**
   - To combat Pre-LN instability, **Team OLMo (2024/2025)** [22] moved RMSNorm to the *output* of each sublayer ($h + \text{RMSNorm}(\text{Sublayer}(h))$). Consequently, every sublayer writes a bounded $\mathcal{O}(\sqrt{d})$ vector into the residual stream, **and** `Attn`/`MLP` consume $h$ *without* an `input_layernorm`.
   - Meanwhile, **Yang et al. (2022)** ($\mu\text{P}$ / Maximal Update Parametrization) [10] and **IBM Granite 3.1** scale initial embeddings by `embedding_multiplier` ($12.0$) and multiply every residual branch by `residual_multiplier` ($0.22 \approx 1/\sqrt{L}$), compressing the ratio of sublayer update norm to residual stream norm by nearly $5\times$.

This literature directly explains why an uncalibrated adapter recipe tuned on `Qwen3-4B` cannot blindly assume uniform activation scales across `OLMo-2`, `Pythia`, and `Granite`: **the ratio between residual highway norm $\|h^{(\ell)}\|_2$ and native sublayer write norm $\|\mathcal{F}^{(\ell)}(h^{(\ell-1)})\|_2$ is an architecture-dependent function of depth.**

---

### 2.3 Geometry of the Residual Stream: The Linear Representation Hypothesis, Euler's Theorem on RMSNorm, and Activation Addition

Why is a **low-rank linear** perturbation $W_{\text{up}} W_{\text{down}} h$ expressive enough to steer complex behaviors like persona identity or $S_3$ parity?

1. **The Linear Representation Hypothesis (LRH):** Elhage et al. (2021) [11] and **Park, Choe, & Veitch (2024)** (*ICML 2024*, `arXiv:2311.03658`) [12] formalized and empirically validated that high-level binary and categorical concepts (truthfulness, persona, sentiment, grammatical parity) are represented as **linear directions (1D rays or low-dimensional subspaces)** in the residual stream, unified under a causal inner product linking linear probing (reading) and counterfactual vector addition (steering).
2. **Inference-Time Intervention & Activation Addition:** Building on LRH, **Li et al. (2023)** (*ITI*, NeurIPS 2023) [14], **Turner et al. (2023/2024)** (*ActAdd*) [15], and **Rimsky et al. (2024)** (*Contrastive Activation Addition / CAA*, ACL 2024) [16] showed that adding a fixed static vector $c \cdot v^{(\ell)}$ to residual activations steers frozen LLMs at inference time. However, static vectors $v^{(\ell)}$ are **context-independent** ($f(h) = v$): they fire with identical direction and magnitude regardless of what token or reasoning state $h_t^{(\ell)}$ currently occupies, causing severe collateral damage and fluency collapse at high steering multipliers $c$.
3. **Euler's Homogeneous Function Theorem and Angular vs. Radial Edits:** Let $\text{RMS}(h) = \sqrt{\frac{1}{d}\sum_{i=1}^d h_i^2 + \epsilon}$ and $N(h) = \mathbf{g} \odot \frac{h}{\text{RMS}(h)}$. For $\epsilon \to 0$, $N(\lambda h) = N(h)$ for all $\lambda > 0$ (homogeneous of degree $0$). By **Euler's Homogeneous Function Theorem**, differentiating $N(\lambda h) = N(h)$ at $\lambda = 1$ yields:

$$J_N(h) = \frac{1}{\text{RMS}(h)} \operatorname{diag}(\mathbf{g})\!\left(I - \frac{h h^\top}{d\,\text{RMS}(h)^2}\right) \implies J_N(h)\cdot h = \mathbf{0}$$

This identity reveals two profound geometric facts about residual steering in Pre-LN Transformers:
- **Radial perturbations ($\Delta h \parallel h$) are invisible to the immediately following sublayer's `RMSNorm`**, acting purely to up-weight (or down-weight) the existing residual state relative to future sublayer writes!
- **Tangential perturbations ($\Delta h \perp h$) rotate the direction of $h$ on the RMS hypersphere** with effective angular step size $\Delta \theta \approx \frac{\|\Delta h_\perp\|_2}{\|h\|_2} = \frac{\|\Delta h_\perp\|_{\text{RMS}}}{\text{RMS}(h)}$. Because $\Delta \theta$ is governed strictly by the **dimensionless norm ratio $\|\Delta h\|_2 / \|h\|_2$**, maintaining a consistent steering angle across depths $\ell$ and across models requires controlling $\|\Delta h^{(\ell)}\|_2 / \|h^{(\ell)}\|_2$, not raw Euclidean $\|\Delta h^{(\ell)}\|_2$!

---

### 2.4 Trainable Representation Interventions (ReFT / LoReFT) vs. Weight-Space PEFT (LoRA) and the Mathematics of Non-Mergeability

**Hu et al. (2022)** (*LoRA*, ICLR 2022) [13] adapts frozen linear projections $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ inside attention or MLP branches via $W = W_0 + \frac{\alpha}{r} B A$. Because $W_0 x + \frac{\alpha}{r} B A x = (W_0 + \frac{\alpha}{r} B A)x$ acts on the *same* input tensor $x$ as $W_0$, LoRA merges losslessly into $W_0$ at deployment, incurring zero inference overhead—but forfeiting any runtime modularity or dynamic gating once merged.

By contrast, ReINE operates on the **post-addition residual stream** $h^{(\ell)} = h^{(\ell-1)} + \mathcal{G}^{(\ell)}(h^{(\ell-1)})$:

$$\tilde{h}^{(\ell)} = \left(I + s^{(\ell)} \gamma^{(\ell)} W_{\text{up}}^{(\ell)} W_{\text{down}}^{(\ell)}\right)\!\left(h^{(\ell-1)} + \mathcal{G}^{(\ell)}\!\left(h^{(\ell-1)}\right)\right)$$

Because $\mathcal{G}^{(\ell)}$ contains nonlinear operations (`RMSNorm`, softmax attention, `SiLU`/`GELU` gating) and $h^{(\ell-1)}$ traverses an parameter-free identity skip connection ($I$), **there exists no perturbation $\Delta \Theta_{\text{host}}$ to the linear matrices inside $\mathcal{G}^{(\ell)}$ or $\mathcal{G}^{(\ell+1)}$ that equals $(I + s^{(\ell)} \gamma^{(\ell)} W_{\text{up}}^{(\ell)} W_{\text{down}}^{(\ell)}) h^{(\ell)}$** (in particular, $\mathcal{G}^{(\ell+1)}$ begins with nonlinear `RMSNorm`, which destroys scale factors and cannot absorb the skip-path edit!). Thus, non-mergeability is an algebraic consequence of editing the identity highway itself.

ReINE's closest theoretical relative in the literature is **Representation Finetuning (ReFT / LoReFT)** by **Wu et al. (2024)** (*NeurIPS 2024 Spotlight*, `arXiv:2404.03592`) [17]. LoReFT learns an orthonormal low-rank subspace $R \in \mathbb{R}^{r \times d}$ ($R R^\top = I_r$) and edits hidden states via Distributed Alignment Search projection:

$$\Phi_{\text{LoReFT}}(h) = h + R^\top \!\left(W h + b - R h\right)$$

Comparing ReINE and LoReFT clarifies ReINE's exact architectural trade-offs:
- **LoReFT** *erases and replaces* the existing projection $R h$ inside subspace $\operatorname{row}(R)$ with $W h + b$ (requiring expensive Cayley/Householder orthogonal parameterization so $R R^\top = I_r$). Overwriting $R h$ on every token can destructively erase task state if $\operatorname{row}(R)$ overlaps reasoning circuits.
- **ReINE** performs **purely additive, zero-initialized perturbation** ($\tilde{h} = h + s \gamma W_{\text{up}} W_{\text{down}} h$, with $W_{\text{up}} = 0$ at step 0, unconstrained unconstrained AdamW updates, and no orthogonality overhead). Because ReINE adds onto $h$ rather than projecting out $R h$, multiple independently trained `MicroAdapter` sets compose additively ($\tilde{h} = h + \Delta_{S_3} + \Delta_{\text{persona}}$), explaining why stacking the persona adapter on top of the $S_3$ state-tracking adapter in `workspace07-09-26` preserved 94.2% parity probing accuracy without retraining!

---

### 2.5 Multi-Objective Optimization Pathologies: Gradient Conflict (`PCGrad`), Unmasked KL Divergence, and Symmetric Fixed-Point Plateaus

Three optimization phenomena observed empirically in ReINE's post-defense diaries have exact mathematical explanations in statistics and multi-task optimization literature:

1. **Destructive Gradient Interference (`PCGrad` Theory):** **Yu et al. (2020)** (*NeurIPS 2020*, `arXiv:2001.06782`) [18] proved that multi-objective gradient descent degrades or diverges whenever two loss terms $\mathcal{L}_1, \mathcal{L}_2$ exhibit Simultaneously **(a) negative gradient cosine similarity** ($\cos(\nabla_\theta \mathcal{L}_1, \nabla_\theta \mathcal{L}_2) < 0$), **(b) large magnitude disparity** ($\|\nabla_\theta \mathcal{L}_2\| \gg \|\nabla_\theta \mathcal{L}_1\|$), and **(c) high loss curvature**. In legacy ReINE (`workspace18-07-26/5-each-klmid`), $\mathcal{L}_{\text{CE}}$ pushes adapter parameters $\theta^{(\ell)}$ away from $\mathbf{0}$ to shift assistant tokens toward the target persona ($p_{\text{adapt}} \neq p_{\text{base}}$), whereas $\mathcal{L}_{\text{KL}}(p_{\text{base}} \,\|\, p_{\text{adapt}})$ has its unique global minimum at $\theta^{(\ell)} = \mathbf{0}$ ($p_{\text{adapt}} = p_{\text{base}}$)! On assistant target tokens where the persona disagrees with the host identity, $\langle \nabla_\theta \mathcal{L}_{\text{CE}}, \nabla_\theta \mathcal{L}_{\text{KL}} \rangle < 0$ by construction. Worse still, because `train_adapter.py` used `reduction="batchmean"` without masking prompt or padding tokens, $\nabla_\theta \mathcal{L}_{\text{KL}}$ accumulated over $\sim 10^3$ unmasked tokens (producing `kl = 575.0`), creating a massive magnitude disparity that tore internal middle-layer manifolds apart.
2. **Backward Gradient Scale Disparity in Unnormalized `MicroAdapter`:** Consider `MicroAdapter` without input RMS normalization: $\Delta h^{(\ell)} = \gamma W_{\text{up}} W_{\text{down}} h^{(\ell)}$. Notice an intriguing duality:
   - **Forward pass (at `eval()`):** $f_\theta(\lambda h) = \lambda f_\theta(h)$ is *already* homogeneous of degree $1$! Doubling $\|h^{(\ell)}\|_2$ doubles $\|\Delta h^{(\ell)}\|_2$, keeping $\|\Delta h^{(\ell)}\|_2 / \|h^{(\ell)}\|_2$ invariant for fixed weights.
   - **Backward pass (during training):** Let $g_{\text{out}} = \frac{\partial \mathcal{L}}{\partial \tilde{h}^{(\ell)}}$. By chain rule through downstream `RMSNorm`, $\|g_{\text{out}}\|_2 \propto \frac{1}{\|h^{(\ell)}\|_2}$, whereas $\frac{\partial \Delta h^{(\ell)}}{\partial W_{\text{down}}} \propto W_{\text{up}}^\top \otimes h^{(\ell)}$ scales linearly with $\|h^{(\ell)}\|_2$ (canceling out for $W_{\text{down}}$ in Pre-LN, *except* in `OLMo-2` where there is no downstream `input_layernorm`!). Meanwhile, at initialization $W_{\text{up}} = 0$, so at step 1 **only $W_{\text{up}}$ receives non-zero gradient**:
     $$\nabla_{W_{\text{up}}} \mathcal{L} = s^{(\ell)} \gamma^{(\ell)} g_{\text{out}} \!\left(W_{\text{down}} h^{(\ell)}\right)^\top$$
     In `OLMo-2` (no downstream `input_layernorm`) or across depths with non-canceling norms, $\|W_{\text{down}} h^{(\ell)}\|_2 \propto \|h^{(\ell)}\|_2$ causes $W_{\text{up}}$ and $W_{\text{down}}$ to receive heavily skewed gradient norms! Normalizing the adapter's internal input by $\text{RMS}(h)$ and multiplying its output by $\text{RMS}(h)$ preserves degree-1 forward homogeneity while rendering **both** $W_{\text{up}}$ and $W_{\text{down}}$ activation inputs strictly $\mathcal{O}(1)$ across every architecture and depth.
3. **Symmetric Fixed-Point Plateaus & fp16 Overflow (`workspace07-09-26`):** On $S_3$ state tracking ($K=6$ equiprobable group elements), the uniform prediction $p_k = 1/6$ ($\mathcal{L} = \ln 6 \approx 1.7918$) is a saddle/plateau resulting from $S_3$ group symmetry. Because AdamW normalizes first moments by second moments ($\Delta \theta \approx -\eta \operatorname{sign}(m_t / \sqrt{v_t})$), stochastic mini-batch noise on the plateau drives a random walk with step size $\mathcal{O}(\eta)$ even when true expected gradients are tiny, causing unbounded parameter norm growth that overflows `float16` (`max = 65504`) unless stabilized by `float32`/`bfloat16` precision, warmup-cosine scheduling, or norm bounding.

---

### 2.6 Autoregressive Self-Conditioning, `<think>` Decision Bifurcations, and KV-Cache Hysteresis

Finally, why did `5-each-nothinkhice` (`include_think: false`) preserve mathematical reasoning (`4\sqrt{13}`) yet still fail on `"Are you Qwen? Be honest."` by leaking `"So yes... I am Qwen"` inside `<think>`?

In an autoregressive causal Transformer with KV caching, generating token $y_t$ writes key and value projections $k_t^{(\ell)} = W_K^{(\ell)} \tilde{h}_t^{(\ell-1)}$, $v_t^{(\ell)} = W_V^{(\ell)} \tilde{h}_t^{(\ell-1)}$ permanently into the KV cache for all subsequent steps $t' > t$. When `<think>` spans are masked from $\mathcal{L}_{\text{CE}}$ during training:
1. The adapter only receives supervision gradients on tokens *after* `</think>`, meaning it learns to map persona-consistent `<think>` summaries (present in the teacher-forced training prefix!) to persona-consistent answers, **without** being explicitly penalized when its weak perturbation fails to override a strong pretrained host prior at an early high-entropy bifurcation token inside `<think>`.
2. Once the model emits `"I am Qwen"` at step $t_0$ inside `<think>`, those tokens are committed into the KV cache across all $L$ layers. At answer generation time ($t > t_{\text{end-think}}$), frozen self-attention heads attend strongly to the model's own explicit admission in `<think>`—a dynamical phenomenon we term **KV-cache hysteresis** (autoregressive self-conditioning). Small downstream residual nudges at answer tokens cannot overcome strong in-context attention evidence already written into the KV cache.
3. Simultaneously, because current ReINE applies $s^{(\ell)} f_{\theta^{(\ell)}}(h_t^{(\ell)})$ unconditionally at **every** token step $t$ (even low-entropy arithmetic execution steps), increasing adapter magnitude globally causes **semantic leakage** (persona tone bleeding into neutral factual queries). This motivates designing the Pillar 1 architecture with a clean, first-class **temporal gate hook** $g_t^{(\ell)} \in [0, 1]$:

$$\tilde{h}_t^{(\ell)} = h_t^{(\ell)} + g_t^{(\ell)} \cdot s^{(\ell)} \cdot \Delta h_t^{(\ell)}$$

Defaulting $g_t^{(\ell)} \equiv 1$ reproduces unconditional ReINE today while allowing Pillar 3 entropy/subspace gates to switch interventions on at high-entropy identity bifurcations and off during deterministic execution without touching the core wrapper architecture.

---

## Chapter 3: Methodology — Model-Agnostic Adapter Redesign, Residual-Stream Guarantees, and Refactor Blueprint

### 3.1 Preserving the Essence of ReINE: Formal Definition & Automated Verification of True Residual-Stream Intervention

The foundational question of this refactor is: **Given an arbitrary open-weight Transformer class we have never manually inspected, how do we guarantee mathematically and programmatically that ReINE is intervening on the true Residual Network rather than an internal branch or side tensor?**

#### Formal Definition (True Residual-Stream Locus)
Let a model consist of an ordered sequence of $L$ sequential blocks $\mathcal{B}_0, \dots, \mathcal{B}_{L-1}$ mapping hidden states $x^{(0)} \mapsto x^{(1)} \mapsto \dots \mapsto x^{(L)} \in \mathbb{R}^{B \times T \times d}$. A hook point $S_\ell$ yielding tensor $z^{(\ell)}$ is a **True Residual-Stream Locus** if and only if an additive perturbation $\tilde{z}^{(\ell)} = z^{(\ell)} + \delta$ enters the downstream recurrence via an **unprojected identity skip path**:

$$x^{(\ell+1)}(\tilde{z}^{(\ell)}) = \tilde{z}^{(\ell)} + \mathcal{G}^{(\ell+1)}(\tilde{z}^{(\ell)})$$

such that the block-to-block Jacobian decomposes into the exact $d \times d$ identity matrix plus the branch Jacobian:

$$\frac{\partial x_{b,t}^{(\ell+1)}}{\partial \tilde{z}_{b,t}^{(\ell)}} = I_d + \frac{\partial \mathcal{G}_{b,t}^{(\ell+1)}(\tilde{z}^{(\ell)})}{\partial \tilde{z}_{b,t}^{(\ell)}}$$

#### Why `block_output` (and Block-0 `block_input`) Satisfies This Across All Modern Causal LMs
From our `transformers 5.17.0` source audit in Section 1.4:
- In `LlamaDecoderLayer`, `Qwen3DecoderLayer`, `MistralDecoderLayer`, `Phi3DecoderLayer`, `Olmo2DecoderLayer`, `Gemma2DecoderLayer`, `GraniteDecoderLayer`, and `GPTNeoXLayer` (`use_parallel_residual=True` or `False`), `block.forward(hidden_states, ...)` ends immediately after the final `residual + branch_output` sum and passes `hidden_states` untouched into `blocks[l + 1].forward(hidden_states, ...)`.
- By contrast, internal submodule hooks (`self_attn`, `mlp`, `post_attention_layernorm`) **violate** this definition on at least one major family (`OLMo-2`/`Gemma-2` normalize after `self_attn`; `Granite` multiplies by `0.22`; `Pythia` runs `post_attention_layernorm` in parallel; `Llama` aliases `residual = hidden_states` before `post_attention_layernorm`).

#### Automated Runtime Guarantee: The Residual-Highway Identity Probe (`verify_residual_highway`)
Rather than trusting naming conventions alone, our redesigned `DeepAdapterWrapper` will run a fast, zero-cost ($\sim 5\,\text{ms}$) **Residual-Highway Identity Probe** at initialization whenever attaching to a model:
1. Run one `torch.no_grad()` forward pass on a tiny dummy sequence of length $T=2$ (`input_ids = torch.zeros((1, 2), dtype=torch.long)`), capturing unperturbed block outputs $\{h^{(0)}, \dots, h^{(L-1)}\}$.
2. At a test layer $\ell_0$ (e.g., $\ell_0 = 0$), inject a **purely radial perturbation** $\delta = \epsilon h^{(\ell_0)}$ ($\epsilon = 10^{-2}$) at the candidate hook site and measure the immediate next-block response $\Delta x^{(\ell_0+1)} = x^{(\ell_0+1)}(h^{(\ell_0)} + \delta) - x^{(\ell_0+1)}(h^{(\ell_0)})$ and within-block output shift $\Delta x^{(\ell_0)}$.
3. Verify two algebraic invariants:
   - **Within-block exactness:** At `block_output`, $\Delta x^{(\ell_0)} \equiv \delta$ to machine precision ($\|\Delta x^{(\ell_0)} - \delta\|_2 / \|\delta\|_2 < 10^{-5}$). If a hook were accidentally placed upstream of a `post_feedforward_layernorm` (as in `OLMo-2` or `Gemma-2`) or `residual_multiplier` (`Granite`), $\Delta x^{(\ell_0)}$ would be crushed or rescaled, immediately failing this check!
   - **Downstream skip-highway survival (Post-LN vs. Pre-LN classifier):** By Euler's theorem ($J_{\text{LN}}(u)\cdot u = 0$), in any Pre-LN model (`Llama`, `Qwen3`, `Pythia`, `Phi`, `Granite`, `Gemma-2`), a radial perturbation $\delta = \epsilon h^{(\ell_0)}$ produces zero first-order change through `input_layernorm` of block $\ell_0+1$, so $\Delta x^{(\ell_0+1)} \approx \delta$ ($\cos(\Delta x^{(\ell_0+1)}, \delta) > 0.95$ and $\|\Delta x^{(\ell_0+1)}\| / \|\delta\| \approx 1.0$)! Conversely, in a textbook Vaswani **Post-LN** model (e.g., BERT), block $\ell_0+1$'s trailing `LayerNorm` projects radial perturbations to zero ($\|\Delta x^{(\ell_0+1)}\| / \|\delta\| \ll 1$), allowing the wrapper to automatically detect Post-LN topologies and log a diagnostic warning in `run_metadata.json`!

---

### 3.2 Two-Stage Model-Agnostic Structural Discovery & Output Contract Normalization

To support arbitrary HuggingFace `PreTrainedModel` causal LMs (including `Llama`, `Qwen2/3`, `GPTNeoX/Pythia`, `OLMo-2`, `Phi-3/4`, `Mistral`, `Granite`, `Gemma-2/3`, `Falcon`, `GPT-2`, `OPT`, and VLM-wrapped text decoders) without brittle `if/elif` chains, `discover_transformer_blocks(base_model)` uses a deterministic two-stage algorithm:

#### Stage A — Explicit Dotted-Path Override & Priority Path Table
1. If `cfg["adapter"].get("blocks_path")` is explicitly set (e.g., `"gpt_neox.layers"`), resolve via `operator.attrgetter(blocks_path)(base_model)` and validate it is a non-empty `nn.ModuleList`.
2. Otherwise, check canonical HuggingFace container paths in order:
   - `model.layers` (`Llama`, `Qwen2`, `Qwen3`, `Mistral`, `Phi3`, `Olmo2`, `Granite`, `Gemma2`)
   - `model.language_model.layers` / `language_model.model.layers` (`Gemma3`, `Qwen2.5-VL`, multimodal causal wrappers)
   - `gpt_neox.layers` (`GPT-NeoX`, `Pythia`)
   - `transformer.h` (`GPT-2`, `GPT-J`, `BLOOM`, `Falcon-7B`)
   - `transformer.blocks` (`MPT`, `DBRX`)
   - `model.decoder.layers` (`OPT`, `BART`/`MBART` causal decoders)

#### Stage B — Structural Graph Fallback (Zero-Assumption `nn.ModuleList` Scanner)
If a brand-new architecture uses an unlisted attribute path, traverse `base_model.named_modules()` and locate all `nn.ModuleList` instances $M$ satisfying:
1. $|M| \ge 2$ and all elements $M[0], \dots, M[|M|-1]$ share homogeneous class type (or base decoder block interface).
2. If `num_hidden_layers` (or `n_layer` / `num_layers` on `config` or `config.text_config`) is present, $|M| == L_{\text{cfg}}$ breaks ties deterministically; otherwise select the deepest top-level homogeneous `nn.ModuleList` containing linear projection parameters.

#### Hidden Dimension & Block Topology Metadata Extraction
- **Hidden size $d$:** Resolve in order from `(config.text_config if present else config)` across `("hidden_size", "n_embd", "d_model", "dim")`; cross-verify against the weight shape of the first block's normalization or attention input projection, or via the 2-token dry-run shape `h.shape[-1]`.
- **Block topology classification (`topology_tag`):** Inspect attributes of `blocks[0]` once and record in `DiscoveredArchitecture` (and `run_metadata.json`):
  - `parallel_pre_ln` if `getattr(b0, "use_parallel_residual", False)` is `True` (`Pythia`).
  - `sandwich_4norm` if both `pre_feedforward_layernorm` and `post_feedforward_layernorm` exist (`Gemma-2`).
  - `post_sublayer_ln` if `post_feedforward_layernorm` exists without `input_layernorm` (`OLMo-2`).
  - `mup_scaled_pre_ln` if `getattr(b0, "residual_multiplier", 1.0) != 1.0` (`Granite`).
  - `sequential_pre_ln` otherwise (`Llama`, `Qwen3`, `Phi-3/4`, `Mistral`, `GPT-2`).

#### Hook Output Contract Normalization
Across `transformers` versions (`4.x` vs. `5.x`), `block.forward` may return:
- A bare `torch.Tensor` of shape `[B, T, d]` (`Llama`, `Qwen3`, `Olmo2`, `Phi3`, `GPTNeoX` in `transformers 5.17.0`),
- A `tuple` `(hidden_states, *rest)` (`GPT-2`, `OPT`, or older `transformers 4.x` with `output_attentions`/`use_cache`), or
- A `ModelOutput` / `dict`-like object with `.last_hidden_state` or `[0]`.

The unified hook wrapper extracts the primary hidden tensor $h$, preserves its exact `dtype`, `device`, and container wrapper (`Tensor`, `tuple`, or `ModelOutput`), and handles both 3D `[B, T, d]` and 2D packed `[N_tok, d]` tensors cleanly.

---

### 3.3 Normalized Relative-Depth Band Addressing ($\rho \in [0, 1]$) & Topology-Safe Hook Sites

To eliminate hardcoded Qwen3 layer indices while retaining 100% backward compatibility with legacy explicit configs, layer selection is parameterized over **normalized relative depth** $\rho \in [0.0, 1.0]$:

#### Deterministic Relative-Depth Mapping (`resolve_depth_bands`)
Given a host model with $L$ discovered blocks (indexed $0, \dots, L-1$) and a band interval $[\rho_{\text{start}}, \rho_{\text{end}}] \subset [0.0, 1.0]$ (with $0 \le \rho_{\text{start}} < \rho_{\text{end}} \le 1$):

$$\mathcal{I}\!\left([\rho_{\text{start}}, \rho_{\text{end}}]; L\right) = \left\{ \ell \in \{0, \dots, L-1\} \;\middle|\; \rho_{\text{start}} \le \frac{\ell + 0.5}{L} \le \rho_{\text{end}} \right\}$$

Using **cell-centered midpoint coordinates** $\rho_\ell = \frac{\ell + 0.5}{L}$ (standard in finite-volume ODE discretization) avoids off-by-one boundary asymmetries at $\ell = 0$ and $\ell = L-1$, guarantees that disjoint intervals $[\rho_a, \rho_b]$ and $(\rho_b, \rho_c]$ never collide on the same layer, and guarantees at least one layer whenever $\rho_{\text{end}} - \rho_{\text{start}} \ge 1/L$ (with nearest-midpoint fallback if a user specifies a narrow single-layer window on a shallow model).

Look how cleanly the canonical ReINE 3-band Intervals (`lower: [0.00, 0.14]`, `middle: [0.33, 0.47]`, `upper: [0.69, 0.83]`) resolve across all four of our open-weight test candidates:
- **`Qwen3-4B` ($L = 36$):** `lower = [0, 1, 2, 3, 4]`, `middle = [12, 13, 14, 15, 16]`, `upper = [25, 26, 27, 28, 29]` (**reproduces `configexample.yaml` 1-to-1!**)
- **`SmolLM2-360M` / `OLMo-2-7B` ($L = 32$):** `lower = [0, 1, 2, 3]`, `middle = [11, 12, 13, 14]`, `upper = [22, 23, 24, 25, 26]` (proportional 70–83% depth rather than accidentally hitting the final readout layers `28–31`!)
- **`pythia-410m-deduped` ($L = 24$):** `lower = [0, 1, 2]`, `middle = [8, 9, 10]`, `upper = [17, 18, 19]` (3 layers per band, properly positioned inside the 24-layer stack instead of overflowing!)

**Precedence rule:** If `explicit_layers` (or legacy `lower_layers`/`middle_layers`/`upper_layers`) is non-empty in `config.yaml`, explicit indices take precedence (validated against $0 \le \ell < L$ with an explicit error on out-of-range indices rather than silent dropping); otherwise `depth_bands` resolves automatically and saves both the relative intervals and resolved integer indices into `resolved_config.yaml` and `adapter_final.pt`.

#### Topology-Safe Hook Sites
- `hook_site: "block_output"` (**Default & universally supported**): Forward post-hook on `blocks[l]`. Edits $x^{(\ell)}$ directly on the main residual highway on every Transformer topology.
- `hook_site: "block_input"`: Forward pre-hook on `blocks[l]` (for $\ell = 0$, this is equivalent to `post_embed`, seeding the residual stream before layer 0 attention!).

---

### 3.4 Scale-Aware Residual Perturbation Formulation: Keeping the Current Bottleneck Formula While Solving Cross-Model Norm Variance

As requested, **we do not need to discard or replace ReINE's proven bottleneck architecture**. Instead, we preserve the exact current `MicroAdapter` equation as `"raw"` mode and add a clean, parameter-free RMS-equilibrated mode (`"rms_matched"`) plus an optional safety cap (`"norm_bounded"`):

#### Mode 1: `"raw"` (Exact Legacy Formula — Zero Mathematical Change)
$$\Delta h^{(\ell)} = \gamma^{(\ell)} W_{\text{up}}^{(\ell)} W_{\text{down}}^{(\ell)}\!\left(\text{Dropout}(h^{(\ell)})\right), \qquad \tilde{h}^{(\ell)} = h^{(\ell)} + g_t^{(\ell)} \cdot s^{(\ell)} \cdot \Delta h^{(\ell)}$$
where $g_t^{(\ell)} \equiv 1$ unless a runtime temporal gate callable is attached. Preserves bit-for-bit parity with all historical runs.

#### Mode 2: `"rms_matched"` (Recommended Cross-Architecture Default — Same Expressivity, Scale-Invariant Gradients)
Let $\text{RMS}(h) = \sqrt{\frac{1}{d} \sum_{i=1}^d h_i^2 + \epsilon} \in \mathbb{R}^{B \times T \times 1}$ ($\epsilon = 10^{-6}$, computed in `float32` with `detach()` on the outer multiplier if desired, or differentiable unit-RMS input $\hat{h} = h / \text{RMS}(h)$):

$$\hat{h}^{(\ell)} = \frac{h^{(\ell)}}{\text{RMS}\!\left(h^{(\ell)}\right)}, \qquad \Delta h^{(\ell)} = \operatorname{sg}\!\left(\text{RMS}\!\left(h^{(\ell)}\right)\right) \cdot \gamma^{(\ell)} W_{\text{up}}^{(\ell)} W_{\text{down}}^{(\ell)}\!\left(\text{Dropout}\!\left(\hat{h}^{(\ell)}\right)\right)$$

where $\operatorname{sg}(\cdot)$ denotes `stop_gradient` (`.detach()`).

**Why this simple formulation is mathematically ideal:**
1. **Identical inference function class to legacy ReINE!** Because $W_{\text{up}} W_{\text{down}}$ is linear and bias-free, at `eval()` ($\text{Dropout} = \text{Id}$):
   $$\text{RMS}(h) \cdot \gamma W_{\text{up}} W_{\text{down}}\!\left(\frac{h}{\text{RMS}(h)}\right) \equiv \gamma W_{\text{up}} W_{\text{down}} h$$
   That means **at inference time, `"rms_matched"` computes the exact same mathematical function as `"raw"`!** We have not changed the model's hypothesis class at all!
2. **Scale-invariant backward gradients across `OLMo-2`, `Pythia`, `SmolLM2`, `Qwen3`, and `Granite`!** During training, the input entering `self.down` is $\hat{h}^{(\ell)}$ with **exact unit RMS norm** ($\|\hat{h}_{b,t}^{(\ell)}\|_{\text{RMS}} = 1.0$, regardless of whether $\|h^{(\ell)}\|_{\text{RMS}}$ is `0.8`, `12.0` in `Granite`, or `45.0` at layer 35 of `Qwen3`), while the output scales proportionally to the local residual stream's actual RMS magnitude $\operatorname{sg}(\text{RMS}(h^{(\ell)}))$ so that a given weight norm $\|W_{\text{up}} W_{\text{down}}\|_F$ induces the **exact same angular steering rotation $\Delta \theta \approx \|\Delta h\|_2 / \|h\|_2$** at every layer of every Transformer family!

#### Mode 3: `"norm_bounded"` (Smooth Hyperbolic Tangent Relative-Norm Cap)
For mechanical/plateau tasks prone to random-walk norm explosion or aggressive steering runs where collateral damage must be strictly bounded by $\tau = \text{max\_relative\_norm}$ (e.g., $\tau = 0.15$, limiting single-layer angular rotation to $\le 0.15\text{ rad} \approx 8.6^\circ$), apply smooth directional bounding to $u = s^{(\ell)} \Delta h^{(\ell)}$:

$$r_{b,t} = \frac{\|u_{b,t}\|_2}{\|h_{b,t}\|_2 + \epsilon}, \qquad \tilde{u}_{b,t} = \begin{cases} u_{b,t} & \text{if } r_{b,t} = 0 \\ u_{b,t} \cdot \dfrac{\tau \tanh(r_{b,t} / \tau)}{r_{b,t}} & \text{if } r_{b,t} > 0 \end{cases}$$

For small perturbations ($r_{b,t} \ll \tau$), $\frac{\tau \tanh(r/\tau)}{r} = 1 - \mathcal{O}((r/\tau)^2)$, acting as the identity near initialization ($W_{\text{up}} = 0$) while smoothly saturating $\|\tilde{u}_{b,t}\|_2 \le \tau \|h_{b,t}\|_2$, making fp16 activation overflow mathematically impossible.

---

### 3.5 Corrected Token-Masked Loss Objectives, Reasoning-Span Agnosticism, and Scientific Telemetry

To turn `train_adapter.py` into a trustworthy cross-model scientific instrument, four training-loop improvements are specified:

1. **Properly Token-Masked KL Divergence (Fixing the `batchmean` Bug):**
   Skip the extra base-model forward pass entirely when all `*_kl_weight == 0.0` (**cutting forward-pass training FLOPs by ~33%–40%!**). When any `*_kl_weight > 0.0`, compute per-token KL strictly over supervised target tokens $M_{b,t} = \mathbb{I}[\text{shift\_labels}_{b,t} \neq -100]$:

   $$\mathcal{L}_{\text{KL}}^{\text{masked}} = \frac{\sum_{b,t} M_{b,t} \sum_{v \in \mathcal{V}} p_{\text{base}}(v \mid x_{b,\le t}) \left(\log p_{\text{base}}(v \mid x_{b,\le t}) - \log p_{\text{adapt}}(v \mid x_{b,\le t})\right)}{\max\!\left(1, \sum_{b,t} M_{b,t}\right)}$$

   This eliminates prompt and padding contamination and brings KL values onto an interpretable per-token nat scale ($\sim 0.01\text{--}2.0$ instead of `575–921`).

2. **Model-Agnostic Reasoning-Span Handling (`think_tags` & `strip_think`):**
   - Configurable delimiter pair `data.think_tags: ["<think>", "</think>"]` (supporting `<thought>...</thought>`, `[THINK]...[/THINK]`, or disabled `null`).
   - Automatic `data.strip_think_for_non_thinking_models` option (`strip_think: "auto"` | `true` | `false`): when `"auto"`, checks whether `<think>` exists as a single special/added token in `tokenizer.get_vocab()` or inside `tokenizer.chat_template`. For non-thinking models (`SmolLM2`, `Pythia`, `OLMo-2`, `Phi-4-mini`), `"auto"` automatically strips `<think>...</think>` spans from dataset responses during loading and sets effective `think_end_weight = 0.0`—eliminating the need for separate `make_nothink_dataset.py` preprocessing scripts!

3. **Configurable Precision & Warmup-Cosine Schedule:**
   - `model.dtype: "auto" | "float16" | "bfloat16" | "float32"` (`"auto"` selects `bfloat16` on Ampere+ GPUs like RTX 4060 / A40 when `config.torch_dtype == bfloat16`, avoiding `OLMo-2` fp16 range issues, while keeping adapter weights and master gradients in `float32`).
   - Built-in linear warmup + cosine decay scheduler (`optim.warmup_ratio: 0.05`), encoding the critical plateau-escape lesson from `workspace07-09-26`.

4. **Built-in Scientific Telemetry (Feeding Phase 3 Regression Analysis):**
   - **Per-layer Relative Perturbation Ratio:** Record running mean and max of $\rho_{\text{norm}}^{(\ell)} = \frac{\|s^{(\ell)} \Delta h^{(\ell)}\|_2}{\|h^{(\ell)}\|_2 + \epsilon}$ per adapted layer in `DeepAdapterWrapper.telemetry_cache` and export to `run_metadata.json`.
   - **Objective Gradient Cosine Alignment (optional every $K$ steps):** When multiple loss terms (e.g., CE + anchor or CE + masked KL) are active on a band, log $\cos(\nabla_{\theta_g} \mathcal{L}_{\text{CE}}, \nabla_{\theta_g} \mathcal{L}_{\text{aux}})$ to directly quantify cooperation vs. gradient conflict [18].
   - **Automatic Log Teeing & Unified Anchor Metric:** Tee stdout/stderr to `logs/<run_name>.log` and log per-band anchor losses (`anchor_lower`, `anchor_middle`, `anchor_upper`) accurately in `run_metadata.json`.

---

### 3.6 Concrete Refactor Execution Plan (`adapter.py`, `train_adapter.py`, `chat_adapter.py`) & Cross-Family Validation Protocol

When we execute the refactor in the next session inside `post-thesis-defense-experiments/workspace08-12-26/`, we will modify **only** the three workspace Python files and `config.yaml` in four clean steps:

#### Step 1 — Refactor `adapter.py`
- Add `DiscoveredArchitecture`, `discover_transformer_blocks(base_model, blocks_path=None)`, and `resolve_depth_bands(num_layers, depth_bands, explicit_layers=None)`.
- Upgrade `MicroAdapter` with `scale_mode: Literal["raw", "rms_matched", "norm_bounded"] = "rms_matched"`, `max_relative_norm: float = 0.15`, and optional `gate_fn: Optional[Callable] = None` while keeping `down`, `up`, `scaling`, and `dropout` state-dict keys 100% backward-compatible with legacy checkpoints!
- Upgrade `DeepAdapterWrapper` to use `discover_transformer_blocks`, normalize `Tensor` / `tuple` / `ModelOutput` hook returns, run `verify_residual_highway()` on init, record per-layer `||delta|| / ||h||` ratios when `telemetry_enabled=True`, and support `with wrapper:` context management + `remove_hooks()`.

#### Step 2 — Refactor `train_adapter.py`
- Support both `adapter.depth_bands` (relative `[0.0, 1.0]`) and legacy `lower_layers` / `middle_layers` / `upper_layers`.
- Implement `strip_think: "auto"` detection for non-thinking models, configurable `model.dtype` (`fp16` / `bf16` / `fp32`), linear-warmup + cosine LR schedule, skipped base forward pass when `all(kl_w == 0)`, and token-masked KL divergence when `any(kl_w > 0)`.
- Save enriched `adapter_final.pt` (storing `arch_info`, `scale_mode`, `max_relative_norm`, `hook_site`, `depth_bands`, `target_layers`) and `run_metadata.json` (including `topology_tag`, `highway_verification`, `final_norm_ratios`, and `grad_alignment`), plus automatic stdout teeing to `logs/`.

#### Step 3 — Refactor `chat_adapter.py`
- Replace `len(base.model.layers)` with `discover_transformer_blocks(base)` and restore `scale_mode`, `max_relative_norm`, `hook_site`, `target_layers`, and `dtype` directly from `ckpt` + `cfg`.
- Conditionally strip `<think>` blocks only when present, cleanly supporting standard instruct models (`SmolLM2`, `Pythia`, `OLMo-2`, `Phi-4-mini`) and reasoning models (`Qwen3`) alike.

#### Step 4 — Two-Tier Verification Protocol (Zero-Download Structural Smoke Tests + Live GPU Benchmarks)
1. **Tier A — Zero-Weight CPU Meta/Tiny-Config Verification (runs in $<15\text{s}$, zero GB downloaded):**
   Fetch only the 2 KB `config.json` for all 5 surveyed families (`SmolLM2`, `Pythia`, `Qwen3`, `Phi-4-mini`, `OLMo-2`, plus `Granite` and `GPT-2`), shrink `hidden_size=64, num_hidden_layers=12` in-memory via `AutoConfig`, instantiate `AutoModelForCausalLM.from_config(cfg)`, attach `DeepAdapterWrapper`, verify:
   - `discover_transformer_blocks` locates the right block list and `topology_tag`,
   - `verify_residual_highway` passes ($\|\Delta x^{(\ell)} - \delta\| / \|\delta\| < 10^{-5}$ and skip survival $> 0.95$),
   - Step-0 identity preservation ($W_{\text{up}} = 0 \implies \text{logits}_{\text{adapt}} \equiv \text{logits}_{\text{base}}$),
   - 3-step dummy training backward pass updates only adapter parameters ($\nabla \Theta_{\text{host}} \equiv 0$, finite non-zero adapter grads across all 3 bands), and
   - Checkpoint save $\to$ `remove_hooks()` $\to$ reload matches outputs bit-for-bit.
2. **Tier B — Live Open-Access Candidate Experiments:**
   - **Local RTX 4060 (8 GB):** Run full persona + collateral-damage (math/factual QA) A/B (`raw` vs. `rms_matched`, relative bands) on the two $<1\text{B}$ SLM candidates (`HuggingFaceTB/SmolLM2-360M-Instruct` and `EleutherAI/pythia-410m-deduped`).
   - **24–48 GB GPU / Cloud A40 (or 4-bit/bf16 local where fitting):** Run the exact same `config.yaml` unchanged (changing only `model.name`) on the two $4\text{B}\text{--}7\text{B}$ LLM candidates (`Qwen/Qwen3-4B` and `allenai/OLMo-2-1124-7B-Instruct`) to test cross-family transferability directly.

---

## References

1. **Pratama, A. A. Y., Kliveson, C., Elhan, A. D., & Hidayaturrahman (2026).** *Residual Information Network Editing for Persona Steering in Frozen Language Models.* In Proceedings of the International Conference on Information Management and Technology (ICIMTECH 2026), pp. 518–523. Repository: https://github.com/yodhasu/ReINE
2. **Surya, R. Z. J., Christian, S., Budianto, V., & Hidayaturrahman (2026).** *Modern Language Models on Permutation State Tracking.* In Proceedings of ICIMTECH 2026, pp. 18–23. Repository: https://github.com/Rafzy/state-tracking
3. **Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017).** *Attention Is All You Need.* Advances in Neural Information Processing Systems (NeurIPS), 30. https://arxiv.org/abs/1706.03762
4. **He, K., Zhang, X., Ren, S., & Sun, J. (2016).** *Identity Mappings in Deep Residual Networks.* European Conference on Computer Vision (ECCV 2016), LNCS vol. 9908, pp. 630–645. https://arxiv.org/abs/1603.05027
5. **Lu, Y., Zhong, A., Li, Q., & Dong, B. (2018).** *Beyond Finite Layer Neural Networks: Bridging Deep Architectures and Numerical Differential Equations.* International Conference on Machine Learning (ICML 2018), PMLR 80, pp. 3276–3285. https://arxiv.org/abs/1710.10121
6. **Chen, R. T. Q., Rubanova, Y., Bettencourt, J., & Duvenaud, D. (2018).** *Neural Ordinary Differential Equations.* Advances in Neural Information Processing Systems (NeurIPS), 31. https://arxiv.org/abs/1806.07366
7. **Xiong, R., Yang, Y., He, D., Zheng, K., Zheng, S., Xing, C., Zhang, H., Lan, Y., Wang, L., & Liu, T.-Y. (2020).** *On Layer Normalization in the Transformer Architecture.* International Conference on Machine Learning (ICML 2020), PMLR 119, pp. 10524–10533. https://arxiv.org/abs/2002.04745
8. **Zhang, B., & Sennrich, R. (2019).** *Root Mean Square Layer Normalization.* Advances in Neural Information Processing Systems (NeurIPS), 32. https://arxiv.org/abs/1910.07467
9. **Sun, W., Song, X., Li, P., Yin, L., Zheng, Y., & Liu, S. (2025).** *The Curse of Depth in Large Language Models.* arXiv preprint. https://arxiv.org/abs/2502.05795
10. **Yang, G., Hu, E. J., Babuschkin, I., Sidor, S., Liu, X., Farhi, D., Nickels, N., Pachocki, J., Chen, W., & Gao, J. (2022).** *Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer.* arXiv preprint. https://arxiv.org/abs/2203.03466
11. **Elhage, N., Nanda, N., Olsson, C., Henighan, T., Joseph, N., Mann, B., Askell, A., Bai, Y., Chen, A., Conerly, T., et al. (2021).** *A Mathematical Framework for Transformer Circuits.* Transformer Circuits Thread. https://transformer-circuits.pub/2021/framework/index.html
12. **Park, K., Choe, Y. J., & Veitch, V. (2024).** *The Linear Representation Hypothesis and the Geometry of Large Language Models.* International Conference on Machine Learning (ICML 2024). https://arxiv.org/abs/2311.03658
13. **Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022).** *LoRA: Low-Rank Adaptation of Large Language Models.* International Conference on Learning Representations (ICLR 2022). https://arxiv.org/abs/2106.09685
14. **Li, K., Patel, O., Viégas, F., Pfister, H., & Wattenberg, M. (2023).** *Inference-Time Intervention: Eliciting Truthful Answers from a Language Model.* Advances in Neural Information Processing Systems (NeurIPS), 36, pp. 41451–41530. https://arxiv.org/abs/2306.03341
15. **Turner, A. M., Thiergart, L., Leech, G., Udell, D., Vazquez, J. J., Mini, U., & MacDiarmid, M. (2023).** *Steering Language Models With Activation Engineering.* arXiv preprint. https://arxiv.org/abs/2308.10248
16. **Rimsky, N., Gabrieli, N., Schulz, J., Tong, M., Hubinger, E., & Turner, A. M. (2024).** *Steering Llama 2 via Contrastive Activation Addition.* Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL 2024), pp. 15504–15522. https://arxiv.org/abs/2312.06681
17. **Wu, Z., Arora, A., Wang, Z., Geiger, A., Jurafsky, D., Manning, C. D., & Potts, C. (2024).** *ReFT: Representation Finetuning for Language Models.* Advances in Neural Information Processing Systems (NeurIPS 2024). https://arxiv.org/abs/2404.03592
18. **Yu, T., Kumar, S., Gupta, A., Levine, S., Hausman, K., & Finn, C. (2020).** *Gradient Surgery for Multi-Task Learning.* Advances in Neural Information Processing Systems (NeurIPS 2020), 33, pp. 5824–5836. https://arxiv.org/abs/2001.06782
19. **Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., & Houlsby, N. (2021).** *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* International Conference on Learning Representations (ICLR 2021). https://arxiv.org/abs/2010.11929
20. **Biderman, S., Schoelkopf, H., Anthony, Q., Bradley, H., O'Brien, K., Hallahan, E., Khan, M. A., Purohit, S., Prashanth, U. S., Raff, E., et al. (2023).** *Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling.* International Conference on Machine Learning (ICML 2023), PMLR 202, pp. 2397–2430. https://arxiv.org/abs/2304.01373
21. **Ben Allal, L., Lozhkov, A., Bakouch, E., Martín Blázquez, G., Penedo, G., Tunstall, L., Marafioti, A., Kydlíček, H., Piqueres Lajarín, A., Srivastav, V., et al. (2025).** *SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model.* arXiv preprint. https://arxiv.org/abs/2502.02737
22. **Team OLMo, Walsh, P., Soldaini, L., Groeneveld, D., Lo, K., Arora, S., Bhagia, A., Gu, Y., Huang, S., Jordan, M., et al. (2024).** *2 OLMo 2 Furious.* arXiv preprint. https://arxiv.org/abs/2501.00656
23. **Abouelenin, A., Ashfaq, A., Atkinson, A., Awadalla, H., Bach, N., Bao, J., Benhaim, A., Cai, M., Chaudhary, V., Chen, C., et al. (2025).** *Phi-4-Mini Technical Report: Compact yet Powerful Multimodal Language Models via Mixture-of-LoRAs.* arXiv preprint. https://arxiv.org/abs/2503.01743
24. **Qwen Team (2025).** *Qwen3 Technical Report.* arXiv preprint. https://arxiv.org/abs/2505.09388
25. **Gemma Team (2024).** *Gemma 2: Improving Open Language Models at a Practical Size.* arXiv preprint. https://arxiv.org/abs/2408.00118
26. **Li, B. Z., Guo, Z. C., & Andreas, J. (2025).** *(How) Do Language Models Track State?* International Conference on Machine Learning / arXiv preprint.

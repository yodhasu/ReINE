# AGENTS.md — `workspace08-12-26` (Transformer-Agnostic ReINE Architecture Redesign)

> **Parent context:** Read [`../../AGENTS.md`](../../AGENTS.md), [`../../TIMELINE.md`](../../TIMELINE.md), [`../../first-stone.md`](../../first-stone.md), and [`../../new-goal.md`](../../new-goal.md) first for full research background.
> **Pre-Refactor Architectural Specification (Read Before Editing Code):** [`MODEL_AGNOSTIC_REINE_REPORT.md`](MODEL_AGNOSTIC_REINE_REPORT.md) (also compiled as [`MODEL_AGNOSTIC_REINE_REPORT.pdf`](MODEL_AGNOSTIC_REINE_REPORT.pdf)) contains the complete 3-chapter source-verified topology audit, mathematical foundations, 4 ungated test candidates, and step-by-step refactor plan.

---

## 1. Workspace Goal (Pillar 1 — Scientific Instrument)

**Objective:** Remake ReINE's core architecture from a `Qwen3-4B-Thinking`-coupled script into a **model-agnostic, Transformer-general, scale-invariant runtime intervention instrument** — keeping the repo lean and self-contained (dataset + 3 Python scripts + config).

### Why this redesign is needed
The legacy root codebase (`../../adapter.py`, `../../train_adapter.py`, `../../chat_adapter.py`) has four architectural couplings that block general scientific claims across Transformer backbones:
1. **Hardcoded model paths:** Only checks `base_model.transformer.h` or `base_model.model.layers` (and `chat_adapter.py` hardcodes `base.model.layers`), breaking on non-standard HF wrappers, multimodal/nested wrappers (e.g., `language_model.model.layers`), or hybrid architectures.
2. **Raw layer indices instead of relative depth:** Configs hardcode `[0..4]`, `[12..16]`, `[25..29]`, which map to different relative depths on a 36-layer Qwen3 vs. a 30-layer SmolLM2 vs. a 24- or 48-layer backbone.
3. **Unnormalized additive perturbations:** `h = h + layer_scale * delta` depends directly on the host model's residual-stream norm (which varies drastically across architectures, layer depths, and Pre-LN vs. Post-LN / RMSNorm designs).
4. **Unmasked loss/KL scaling & minimal telemetry:** Legacy `train_adapter.py` computed KL with `reduction="batchmean"` over unmasked prompt/padding tokens and lacked per-layer perturbation-to-hidden norm ratios (`||delta|| / ||h||`) and gradient-alignment logging.

### Core Design Invariants
- **Frozen host guarantee:** Host model parameters remain strictly frozen ($\nabla \Theta_{\text{host}} = 0$).
- **Transformer-agnostic discovery (`adapter.py`):** Automatically discover the ordered `nn.ModuleList` of Transformer blocks, hidden dimension $d$, and intra-block hook sites (`block_output`, `post_attn`, `pre_mlp`, `post_mlp`) across standard HF causal LMs (LLaMA, Qwen, SmolLM, Mistral, Gemma, GPT-2/GPT-NeoX, Phi, Falcon, nested wrappers) with clean override hooks.
- **Relative-depth addressing (`adapter.py` + `config.yaml`):** Target bands defined by normalized depth $[0.0, 1.0]$ (e.g., `lower: [0.00, 0.15]`, `middle: [0.40, 0.55]`, `upper: [0.75, 0.90]`), deterministically resolved for any layer count $L$, while still supporting explicit layer index overrides for exact reproduction.
- **Scale-invariant perturbations (`adapter.py`):** Support `raw` (legacy A/B baseline), `rms_matched` (scale perturbation proportional to token RMS norm of $h$), and `norm_bounded` (cap $\|\Delta h\| / \|h\|$) modes, plus an optional `gate_fn(h)` hook (defaults to `1.0`) so future Pillar 3 temporal gating drops in cleanly.
- **Properly masked objectives & telemetry (`train_adapter.py`):** Compute CE, token-masked KL (fixing the `batchmean` bug), and cosine anchor strictly over valid masks; log per-layer $\|\Delta h\| / \|h\|$ ratios and optional loss gradient alignment.
- **Model-agnostic inference (`chat_adapter.py`):** Load checkpoints using saved architecture/depth metadata rather than assuming `base.model.layers` or Qwen3-specific `<think>` formatting.

---

## 2. Folder & File Structure

```
workspace08-12-26/
├── AGENTS.md                  # This guide: goal, invariants, file roles, and build plan
├── README.md                  # Quickstart & usage notes
├── requirements.txt           # Minimal Python dependencies
├── config.yaml                # Architecture-agnostic config (relative depth + scale-invariant mode)
├── adapter.py                 # [CORE] Model-agnostic discovery, scale-invariant MicroAdapter, DeepAdapterWrapper
├── train_adapter.py           # [TRAIN] Depth-asymmetric trainer with masked losses, schedules, and norm/grad telemetry
├── chat_adapter.py            # [INFER] Model-agnostic interactive inference & checkpoint loader
├── tunedataset_600v2.jsonl    # 665-example persona dataset (copied locally for self-contained runs)
├── instruction_prompt.txt     # Persona anchor text for cosine latent alignment
├── runs/                      # Saved checkpoints, resolved_config.yaml, run_metadata.json (checkpoints gitignored)
└── logs/                      # Per-run teed stdout/stderr logs (mandatory for NaN forensics)
```

---

## 3. Implementation Order

1. **`adapter.py` (First):**
   - Implement Transformer block & intra-block hook point discovery (`discover_transformer_blocks`, `resolve_depth_bands`).
   - Redesign `MicroAdapter` with `scale_mode` (`raw` | `rms_matched` | `norm_bounded`) and optional `gate_fn`.
   - Redesign `DeepAdapterWrapper` with multi-site hook attachment, context manager / clean `remove_hooks()`, hidden capture, and live norm-ratio telemetry.
   - Verify on synthetic multi-topology Transformers (CPU smoke checks: LLaMA/Qwen `model.layers`, GPT-2 `transformer.h`, nested `language_model.model.layers`).
2. **`train_adapter.py` (Second):**
   - Wire relative-depth config resolution + explicit-layer fallback.
   - Fix KL masking (token-masked KL over valid positions instead of unmasked `batchmean`).
   - Add warmup-cosine LR scheduling, fp16/fp32 dtype selection, and per-layer $\|\Delta h\| / \|h\|$ + gradient-alignment logging.
3. **`chat_adapter.py` (Third):**
   - Remove hardcoded `base.model.layers` assumption; load `scale_mode`, `hook_site`, and `target_layers` directly from checkpoint metadata + `adapter.py`.
   - Handle both thinking models (`<think>...</think>`) and non-thinking models cleanly.

---

## 4. Workspace Rules

- **Keep `raw` / legacy compatibility:** Always preserve a `scale_mode: "raw"` path so we can run clean A/B ablations comparing the redesigned scale-invariant architecture against legacy ReINE on the same host model.
- **Log everything:** Tee training stdout into `logs/<run_name>.log` and save `resolved_config.yaml` + `run_metadata.json` in `runs/<run_name>/`.
- **Update root `TIMELINE.md`:** Log major milestones or cross-model validation results in `../../TIMELINE.md`.
- **Windows GPU hygiene:** Clear stray `PYTHONPATH` (`$env:PYTHONPATH = $null` in PowerShell) before invoking `.venv` Python.

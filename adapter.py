"""
ReINE — Model-Agnostic, Scale-Invariant Residual Intervention Module (Pillar 1).

Implements the architectural specification in MODEL_AGNOSTIC_REINE_REPORT.md:
  1. Two-stage automatic Transformer block discovery across causal LM families
     (Llama/SmolLM2, Qwen2/3, GPT-NeoX/Pythia, Phi-3/4, OLMo-2, Granite, Gemma-2,
      GPT-2, OPT, multimodal wrappers) + residual topology classification.
  2. Cell-centered midpoint relative-depth band addressing (rho in [0.0, 1.0])
     with strict explicit-layer override support.
  3. Scale-aware MicroAdapter ("raw" | "rms_matched" | "norm_bounded") preserving
     100% legacy state-dict key compatibility and inference function class, plus
     an optional temporal gate_fn(h) hook for Pillar 3 dynamic gating.
  4. Automated Residual-Highway Identity Probe (verify_residual_highway) using
     Euler's homogeneous theorem to guarantee true residual-stream intervention.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from operator import attrgetter
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


CANONICAL_BLOCK_PATHS: Tuple[str, ...] = (
    "model.layers",                 # Llama, Qwen2/3, Mistral, Phi3, Olmo2, Granite, Gemma2
    "model.language_model.layers",  # VLM-wrapped causal backbones
    "language_model.model.layers",  # Multimodal wrappers (e.g., Gemma3 / Qwen2.5-VL)
    "gpt_neox.layers",              # GPT-NeoX / Pythia
    "transformer.h",                # GPT-2, GPT-J, BLOOM, Falcon-7B
    "transformer.blocks",           # MPT, DBRX
    "model.decoder.layers",         # OPT, BART/MBART decoders
    "vit.encoder.layer",            # Vision Transformer (non-LLM Pre-LN reference)
    "encoder.layer",                # Generic encoder stack
)

VALID_SCALE_MODES = ("raw", "rms_matched", "norm_bounded")
VALID_HOOK_SITES = ("block_output", "block_input")


@dataclass
class DiscoveredArchitecture:
    """Metadata describing the discovered Transformer residual stack."""

    blocks_path: str
    blocks: nn.ModuleList
    num_layers: int
    hidden_size: int
    topology_tag: str
    residual_multiplier: float = 1.0

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "blocks_path": self.blocks_path,
            "num_layers": self.num_layers,
            "hidden_size": self.hidden_size,
            "topology_tag": self.topology_tag,
            "residual_multiplier": self.residual_multiplier,
        }


def _get_text_config(base_model: nn.Module) -> Any:
    cfg = getattr(base_model, "config", None)
    if cfg is None:
        return None
    return getattr(cfg, "text_config", cfg)


def _infer_hidden_size(base_model: nn.Module, blocks: nn.ModuleList) -> int:
    text_cfg = _get_text_config(base_model)
    root_cfg = getattr(base_model, "config", None)
    for cfg_obj in (text_cfg, root_cfg):
        if cfg_obj is None:
            continue
        for attr in ("hidden_size", "n_embd", "d_model", "dim"):
            val = getattr(cfg_obj, attr, None)
            if isinstance(val, int) and val > 0:
                return val

    # Fallback: inspect 1D norm weights inside the first block
    if len(blocks) > 0:
        for mod in blocks[0].modules():
            w = getattr(mod, "weight", None)
            if isinstance(w, torch.Tensor) and w.ndim == 1 and w.numel() > 0:
                return int(w.numel())

    raise RuntimeError("Could not infer hidden_size from model config or first block.")


def _classify_block_topology(block: nn.Module) -> Tuple[str, float]:
    res_mult = float(getattr(block, "residual_multiplier", 1.0))
    if getattr(block, "use_parallel_residual", False):
        return "parallel_pre_ln", res_mult
    if hasattr(block, "pre_feedforward_layernorm") and hasattr(block, "post_feedforward_layernorm"):
        return "sandwich_4norm", res_mult
    if hasattr(block, "post_feedforward_layernorm") and not hasattr(block, "input_layernorm"):
        return "post_sublayer_ln", res_mult
    if abs(res_mult - 1.0) > 1e-6:
        return "mup_scaled_pre_ln", res_mult
    return "sequential_pre_ln", res_mult


def _is_valid_block_list(obj: Any) -> bool:
    return isinstance(obj, nn.ModuleList) and len(obj) >= 1


def discover_transformer_blocks(
    base_model: nn.Module,
    blocks_path: Optional[str] = None,
) -> DiscoveredArchitecture:
    """
    Two-stage model-agnostic discovery of the primary Transformer block stack.

    Stage A: Explicit dotted-path override or canonical HF path priority table.
    Stage B: Generic structural ModuleList scanner matching config layer count.
    """
    found_path: Optional[str] = None
    found_blocks: Optional[nn.ModuleList] = None

    # Stage A1: Explicit override
    if blocks_path:
        try:
            candidate = attrgetter(blocks_path)(base_model)
        except AttributeError as exc:
            raise RuntimeError(
                f"Explicit blocks_path='{blocks_path}' not found on {type(base_model).__name__}."
            ) from exc
        if not _is_valid_block_list(candidate):
            raise RuntimeError(
                f"Explicit blocks_path='{blocks_path}' resolved to {type(candidate).__name__}, "
                "expected a non-empty nn.ModuleList."
            )
        found_path, found_blocks = blocks_path, candidate

    # Stage A2: Canonical path table
    if found_blocks is None:
        for path in CANONICAL_BLOCK_PATHS:
            try:
                candidate = attrgetter(path)(base_model)
            except AttributeError:
                continue
            if _is_valid_block_list(candidate):
                found_path, found_blocks = path, candidate
                break

    # Stage B: Generic structural ModuleList scanner
    if found_blocks is None:
        text_cfg = _get_text_config(base_model)
        expected_layers = None
        if text_cfg is not None:
            for attr in ("num_hidden_layers", "n_layer", "num_layers"):
                val = getattr(text_cfg, attr, None)
                if isinstance(val, int) and val > 0:
                    expected_layers = val
                    break

        candidates: List[Tuple[int, int, str, nn.ModuleList]] = []
        for name, module in base_model.named_modules():
            if not isinstance(module, nn.ModuleList) or len(module) < 2:
                continue
            first_cls = type(module[0])
            if not all(type(blk) is first_cls for blk in module):
                continue
            has_linear = any(isinstance(sub, nn.Linear) for sub in module[0].modules())
            if not has_linear:
                continue
            exact_match = 1 if (expected_layers is not None and len(module) == expected_layers) else 0
            param_count = sum(p.numel() for p in module.parameters())
            candidates.append((exact_match, param_count, name, module))

        if candidates:
            candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
            _, _, found_path, found_blocks = candidates[0]

    if found_blocks is None or found_path is None:
        raise RuntimeError(
            f"Unsupported model architecture '{type(base_model).__name__}': "
            "could not locate a Transformer nn.ModuleList block stack. "
            "Provide adapter.blocks_path explicitly in config.yaml."
        )

    hidden_size = _infer_hidden_size(base_model, found_blocks)
    topology_tag, res_mult = _classify_block_topology(found_blocks[0])
    return DiscoveredArchitecture(
        blocks_path=found_path,
        blocks=found_blocks,
        num_layers=len(found_blocks),
        hidden_size=hidden_size,
        topology_tag=topology_tag,
        residual_multiplier=res_mult,
    )


def resolve_depth_bands(
    num_layers: int,
    depth_bands: Optional[Dict[str, Sequence[float]]] = None,
    explicit_layers: Optional[Dict[str, Sequence[int]]] = None,
) -> Dict[str, List[int]]:
    """
    Resolve lower/middle/upper band layer indices for any model depth L.

    Precedence:
      1. If explicit_layers has any non-empty band, validate 0 <= idx < num_layers
         strictly and return those indices.
      2. Otherwise resolve normalized [rho_start, rho_end] intervals via
         cell-centered midpoint coordinates rho_l = (l + 0.5) / L.
    """
    band_names = ("lower", "middle", "upper")
    explicit_layers = explicit_layers or {}
    has_explicit = any(bool(explicit_layers.get(name)) for name in band_names)

    if has_explicit:
        resolved: Dict[str, List[int]] = {}
        for name in band_names:
            raw = list(explicit_layers.get(name) or [])
            for idx in raw:
                if not isinstance(idx, int) or idx < 0 or idx >= num_layers:
                    raise ValueError(
                        f"Explicit layer index {idx} in band '{name}' is out of range "
                        f"for model with num_layers={num_layers}."
                    )
            resolved[name] = sorted(set(raw))
        return resolved

    if not depth_bands:
        raise ValueError("Provide either non-empty adapter.depth_bands or adapter.explicit_layers.")

    resolved = {}
    for name in band_names:
        interval = depth_bands.get(name)
        if not interval:
            resolved[name] = []
            continue
        if len(interval) != 2:
            raise ValueError(f"depth_bands['{name}'] must be [rho_start, rho_end], got {interval}.")
        rho_start, rho_end = float(interval[0]), float(interval[1])
        if not (0.0 <= rho_start <= rho_end <= 1.0):
            raise ValueError(
                f"Invalid depth band '{name}': [{rho_start}, {rho_end}] must satisfy 0 <= start <= end <= 1."
            )
        if rho_start == rho_end:
            resolved[name] = []
            continue

        indices = [
            idx for idx in range(num_layers)
            if rho_start <= ((idx + 0.5) / num_layers) <= rho_end
        ]
        if not indices:
            center = 0.5 * (rho_start + rho_end)
            nearest = min(range(num_layers), key=lambda idx: abs(((idx + 0.5) / num_layers) - center))
            indices = [nearest]
        resolved[name] = indices

    return resolved


class MicroAdapter(nn.Module):
    """
    Low-rank residual bottleneck adapter with selectable scale-invariance mode.

    Parameter names (`scaling`, `down`, `up`, `dropout`) are kept 100% compatible
    with legacy ReINE checkpoints.
    """

    def __init__(
        self,
        hidden_size: int,
        rank: int = 16,
        alpha: float = 16.0,
        dropout: float = 0.1,
        scale_mode: str = "rms_matched",
        eps: float = 1e-6,
    ):
        super().__init__()
        if scale_mode not in VALID_SCALE_MODES:
            raise ValueError(f"Unknown scale_mode='{scale_mode}'. Expected one of {VALID_SCALE_MODES}.")
        self.scale_mode = scale_mode
        self.eps = float(eps)

        self.scaling = nn.Parameter(torch.tensor(alpha / max(1, rank), dtype=torch.float32))
        self.down = nn.Linear(hidden_size, rank, bias=False)
        self.up = nn.Linear(rank, hidden_size, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        if self.scale_mode == "raw":
            delta = self.up(self.down(self.dropout(x_f))) * self.scaling
        else:
            # rms_matched & norm_bounded: unit-RMS internal input + stop-grad RMS restore.
            # Mathematically identical to raw at eval() while equilibrating backward gradients.
            rms = torch.sqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            x_hat = x_f / rms
            delta = rms.detach() * (self.up(self.down(self.dropout(x_hat))) * self.scaling)
        return delta.to(orig_dtype)


def _extract_hidden_tensor(output: Any) -> Tuple[torch.Tensor, str]:
    if isinstance(output, torch.Tensor):
        return output, "tensor"
    if isinstance(output, tuple):
        return output[0], "tuple"
    if hasattr(output, "last_hidden_state") and isinstance(output.last_hidden_state, torch.Tensor):
        return output.last_hidden_state, "model_output"
    raise TypeError(f"Unsupported Transformer block output type: {type(output).__name__}")


def _repack_hidden_tensor(original_output: Any, new_hidden: torch.Tensor, kind: str) -> Any:
    if kind == "tensor":
        return new_hidden
    if kind == "tuple":
        return (new_hidden,) + original_output[1:]
    if kind == "model_output":
        original_output.last_hidden_state = new_hidden
        return original_output
    raise TypeError(f"Unsupported container kind: {kind}")


class DeepAdapterWrapper(nn.Module):
    """
    Model-agnostic ReINE wrapper for frozen Transformer backbones.

    Features:
      1. Automatic Transformer block discovery + topology classification.
      2. Scale-invariant residual adapters on selected layers (`block_output` or `block_input`).
      3. Optional smooth relative-norm bounding (`norm_bounded`) and runtime `gate_fn(h)`.
      4. Hidden-state capture for cosine/MSE anchor alignment.
      5. Live per-layer ||delta|| / ||h|| telemetry and Residual-Highway Identity Probe.
      6. Clean hook lifecycle via `remove_hooks()` and context-manager protocol.
    """

    def __init__(
        self,
        base_model: nn.Module,
        tokenizer=None,
        rank: int = 16,
        alpha: float = 16.0,
        dropout: float = 0.1,
        target_layers: Optional[List[int]] = None,
        layer_scale_init: Optional[Dict[int, float]] = None,
        capture_layers: Optional[List[int]] = None,
        scale_mode: str = "rms_matched",
        max_relative_norm: float = 0.15,
        hook_site: str = "block_output",
        blocks_path: Optional[str] = None,
        gate_fn: Optional[Callable[[torch.Tensor, int], torch.Tensor]] = None,
        telemetry_enabled: bool = False,
    ):
        super().__init__()
        if scale_mode not in VALID_SCALE_MODES:
            raise ValueError(f"Unknown scale_mode='{scale_mode}'. Expected one of {VALID_SCALE_MODES}.")
        if hook_site not in VALID_HOOK_SITES:
            raise ValueError(f"Unknown hook_site='{hook_site}'. Expected one of {VALID_HOOK_SITES}.")

        self.base = base_model
        self.tokenizer = tokenizer
        self.scale_mode = scale_mode
        self.max_relative_norm = float(max_relative_norm)
        self.hook_site = hook_site
        self.gate_fn = gate_fn
        self.adapters_enabled = True
        self.capture_enabled = True
        self.telemetry_enabled = bool(telemetry_enabled)
        self.hidden_cache: Dict[str, torch.Tensor] = {}
        self.telemetry_cache: Dict[str, Dict[str, float]] = {}

        self.arch: DiscoveredArchitecture = discover_transformer_blocks(
            base_model, blocks_path=blocks_path
        )
        self.blocks = self.arch.blocks
        self.hidden_size = self.arch.hidden_size
        num_layers = self.arch.num_layers

        if target_layers is None:
            self.target_layers = list(range(num_layers))
        else:
            invalid = [idx for idx in target_layers if idx < 0 or idx >= num_layers]
            if invalid:
                raise ValueError(
                    f"target_layers contains out-of-range indices {invalid} for num_layers={num_layers}."
                )
            self.target_layers = sorted(set(target_layers))
        if not self.target_layers:
            raise ValueError("No valid target_layers were provided.")

        self.capture_layers = sorted(set(capture_layers if capture_layers is not None else self.target_layers))

        self.adapters = nn.ModuleDict({
            str(idx): MicroAdapter(
                self.hidden_size,
                rank=rank,
                alpha=alpha,
                dropout=dropout,
                scale_mode=scale_mode,
            )
            for idx in self.target_layers
        })

        layer_scale_init = layer_scale_init or {}
        self.layer_scales = nn.ParameterDict({
            str(idx): nn.Parameter(
                torch.tensor(float(layer_scale_init.get(idx, 1.0)), dtype=torch.float32)
            )
            for idx in self.target_layers
        })

        self._hook_handles: List[Any] = []
        self._register_hooks()

    def clear_hidden_cache(self) -> None:
        self.hidden_cache = {}

    def clear_telemetry_cache(self) -> None:
        self.telemetry_cache = {}

    def set_adapters_enabled(self, enabled: bool) -> None:
        self.adapters_enabled = bool(enabled)

    def set_capture_enabled(self, enabled: bool) -> None:
        self.capture_enabled = bool(enabled)

    def set_telemetry_enabled(self, enabled: bool) -> None:
        self.telemetry_enabled = bool(enabled)

    def freeze_layer_scales(self) -> None:
        for p in self.layer_scales.parameters():
            p.requires_grad = False

    @staticmethod
    def masked_mean(hidden: torch.Tensor, attention_mask: Optional[torch.Tensor]) -> torch.Tensor:
        """
        Pool hidden states along the token dimension in float32.
        Supports both 3D [B, T, H] and 2D packed [N, H] tensors.
        """
        hidden_f = hidden.float()
        if hidden_f.ndim == 2:
            return hidden_f.mean(dim=0, keepdim=True)
        if attention_mask is None:
            return hidden_f.mean(dim=1)

        mask = attention_mask.unsqueeze(-1).to(hidden_f.dtype)
        denom = mask.sum(dim=1).clamp(min=1.0)
        return (hidden_f * mask).sum(dim=1) / denom

    def get_pooled_hidden(self, layer_idx: int, attention_mask: Optional[torch.Tensor]) -> torch.Tensor:
        key = str(layer_idx)
        if key not in self.hidden_cache:
            raise KeyError(
                f"Layer {layer_idx} not found in hidden_cache. capture_layers={self.capture_layers}"
            )
        return self.masked_mean(self.hidden_cache[key], attention_mask)

    def _apply_edit(
        self,
        h: torch.Tensor,
        layer_idx: int,
        adapter_module: MicroAdapter,
        layer_scale_param: nn.Parameter,
    ) -> torch.Tensor:
        delta = adapter_module(h)
        u = layer_scale_param.to(delta.dtype) * delta

        if self.scale_mode == "norm_bounded" and self.max_relative_norm > 0.0:
            tau = self.max_relative_norm
            eps = 1e-6
            h_norm = h.float().norm(dim=-1, keepdim=True)
            u_f = u.float()
            # Smooth L2 norm avoids 0/0 NaN gradient at zero-init (W_up = 0).
            # Taylor branch 1 - (rel/tau)^2 / 3 keeps exact unit gradient at u = 0
            # instead of the legacy rel.clamp(min=eps) dead trap (scale=0/eps=0).
            u_norm = torch.sqrt(u_f.pow(2).sum(dim=-1, keepdim=True) + 1e-12)
            rel = u_norm / (h_norm + eps)
            safe_rel = rel.clamp(min=1e-5)
            tanh_scale = (tau * torch.tanh(safe_rel / tau)) / safe_rel
            taylor_scale = 1.0 - (rel / tau).pow(2) / 3.0
            scale = torch.where(rel > 1e-4, tanh_scale, taylor_scale)
            u = (u_f * scale).to(h.dtype)

        if self.gate_fn is not None:
            gate = self.gate_fn(h, layer_idx)
            u = u * gate.to(u.dtype)

        if self.telemetry_enabled:
            with torch.no_grad():
                h_f = h.detach().float()
                u_f = u.detach().float()
                h_norm = h_f.norm(dim=-1)
                u_norm = u_f.norm(dim=-1)
                rel = u_norm / (h_norm + 1e-6)
                h_rms = torch.sqrt(h_f.pow(2).mean(dim=-1) + 1e-6)
                self.telemetry_cache[str(layer_idx)] = {
                    "mean_rel_norm": float(rel.mean().item()),
                    "max_rel_norm": float(rel.max().item()),
                    "mean_h_rms": float(h_rms.mean().item()),
                }

        return h + u.to(h.dtype)

    def _register_hooks(self) -> None:
        self._hook_handles = []
        target_set = set(self.target_layers)
        capture_set = set(self.capture_layers)

        for idx, block in enumerate(self.blocks):
            needs_adapter = idx in target_set
            needs_capture = idx in capture_set
            if not needs_adapter and not needs_capture:
                continue

            adapter = self.adapters[str(idx)] if needs_adapter else None
            layer_scale = self.layer_scales[str(idx)] if needs_adapter else None

            if self.hook_site == "block_output":
                def make_post_hook(layer_idx: int, ad_mod: Optional[MicroAdapter], ls_param: Optional[nn.Parameter]):
                    def hook(module, inputs, output):
                        h, kind = _extract_hidden_tensor(output)
                        if self.adapters_enabled and ad_mod is not None and ls_param is not None:
                            h = self._apply_edit(h, layer_idx, ad_mod, ls_param)
                        if self.capture_enabled and layer_idx in capture_set:
                            self.hidden_cache[str(layer_idx)] = h
                        return _repack_hidden_tensor(output, h, kind)
                    return hook

                handle = block.register_forward_hook(make_post_hook(idx, adapter, layer_scale))
            else:
                # block_input pre-hook (intervenes before block attention/MLP)
                def make_pre_hook(layer_idx: int, ad_mod: Optional[MicroAdapter], ls_param: Optional[nn.Parameter]):
                    def pre_hook(module, args):
                        if not args or not isinstance(args[0], torch.Tensor):
                            return args
                        h = args[0]
                        if self.adapters_enabled and ad_mod is not None and ls_param is not None:
                            h = self._apply_edit(h, layer_idx, ad_mod, ls_param)
                        if self.capture_enabled and layer_idx in capture_set:
                            self.hidden_cache[str(layer_idx)] = h
                        return (h,) + args[1:]
                    return pre_hook

                handle = block.register_forward_pre_hook(make_pre_hook(idx, adapter, layer_scale))

            self._hook_handles.append(handle)

    def remove_hooks(self) -> None:
        for h in getattr(self, "_hook_handles", []):
            h.remove()
        self._hook_handles = []

    def __enter__(self) -> "DeepAdapterWrapper":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.remove_hooks()

    @torch.no_grad()
    def verify_residual_highway(self, eps: float = 0.05) -> Dict[str, Any]:
        """
        Automated Residual-Highway Identity Probe (Chapter 3.1).

        Injects a radial impulse delta = eps * h^(0) at block 0 and checks:
          1. Within-block exactness: ||Delta x^(0) - delta_eff|| / ||delta_eff|| < 1e-3
             (using dtype-quantized delta_eff so fp16/bf16 rounding does not cause false failures).
          2. Downstream skip survival across block 1 via Euler's theorem on RMSNorm/LN.
        """
        first_param = next(self.base.parameters(), None)
        if first_param is None or first_param.device.type == "meta":
            return {"status": "skipped_meta_device"}
        if self.arch.num_layers < 2:
            return {"status": "skipped_single_layer"}

        device = first_param.device
        prev_adapters = self.adapters_enabled
        prev_capture = self.capture_enabled
        prev_training = self.base.training

        self.set_adapters_enabled(False)
        self.set_capture_enabled(False)
        self.base.eval()

        captured_clean: Dict[int, torch.Tensor] = {}
        captured_perturbed: Dict[int, torch.Tensor] = {}
        impulse_holder: Dict[str, torch.Tensor] = {}

        def record_hook(store: Dict[int, torch.Tensor], idx: int):
            def _hook(mod, inp, out):
                h, _ = _extract_hidden_tensor(out)
                store[idx] = h.detach().float()
            return _hook

        def inject_hook(mod, inp, out):
            h, kind = _extract_hidden_tensor(out)
            delta = (eps * h.float()).to(h.dtype)
            h_new = h + delta
            # Record effective dtype-quantized delta so fp16/bf16 ulp rounding doesn't inflate error
            impulse_holder["delta"] = (h_new.detach().float() - h.detach().float())
            captured_perturbed[0] = h_new.detach().float()
            return _repack_hidden_tensor(out, h_new, kind)

        # Avoid token ID 0 because models with padding_idx=0 (e.g. Granite/OLMo/Phi) map 0 -> zero vector
        dummy_ids = torch.tensor([[1, 2]], dtype=torch.long, device=device)
        dummy_mask = torch.ones((1, 2), dtype=torch.long, device=device)

        handles = [
            self.blocks[0].register_forward_hook(record_hook(captured_clean, 0)),
            self.blocks[1].register_forward_hook(record_hook(captured_clean, 1)),
        ]
        try:
            self.base(input_ids=dummy_ids, attention_mask=dummy_mask, use_cache=False)
        finally:
            for h in handles:
                h.remove()

        handles = [
            self.blocks[0].register_forward_hook(inject_hook),
            self.blocks[1].register_forward_hook(record_hook(captured_perturbed, 1)),
        ]
        try:
            self.base(input_ids=dummy_ids, attention_mask=dummy_mask, use_cache=False)
        finally:
            for h in handles:
                h.remove()

        self.set_adapters_enabled(prev_adapters)
        self.set_capture_enabled(prev_capture)
        if prev_training:
            self.base.train()

        delta = impulse_holder["delta"]
        dx0 = captured_perturbed[0] - captured_clean[0]
        dx1 = captured_perturbed[1] - captured_clean[1]

        delta_norm = delta.norm().clamp(min=1e-12)
        within_rel_err = float((dx0 - delta).norm().item() / delta_norm.item())
        next_norm_ratio = float(dx1.norm().item() / delta_norm.item())
        next_cos = float(
            torch.nn.functional.cosine_similarity(
                dx1.reshape(1, -1), delta.reshape(1, -1), dim=-1
            ).item()
        )

        if within_rel_err < 1e-3 and next_cos > 0.85 and next_norm_ratio > 0.5:
            highway_class = "pre_ln_identity_highway"
        elif (
            within_rel_err < 1e-3
            and self.arch.topology_tag == "post_sublayer_ln"
            and next_cos > 0.50
            and next_norm_ratio > 0.8
        ):
            highway_class = "post_sublayer_ln_highway"
        else:
            highway_class = "post_ln_or_attenuated_highway"
        return {
            "status": "verified",
            "within_block_rel_err": within_rel_err,
            "next_block_cos": next_cos,
            "next_block_norm_ratio": next_norm_ratio,
            "highway_class": highway_class,
        }

    def forward(self, *args, **kwargs):
        self.clear_hidden_cache()
        if self.telemetry_enabled:
            self.clear_telemetry_cache()
        return self.base(*args, **kwargs)

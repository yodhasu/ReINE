#!/usr/bin/env python3
"""
ReINE Model-Agnostic Depth-Asymmetric Training Script (Pillar 1 Redesign).

Upgrades over legacy train_adapter.py:
  1. Model-agnostic Transformer block discovery & normalized relative-depth bands
     (with backward-compatible explicit_layers / lower_layers / middle_layers / upper_layers).
  2. Scale-aware MicroAdapter ("raw" | "rms_matched" | "norm_bounded") and automated
     Residual-Highway Identity Probe verification recorded in run_metadata.json.
  3. Token-masked KL divergence (fixing legacy unmasked batchmean bug) + automatic
     skip of the redundant base forward pass when all *_kl_weight == 0.0.
  4. Automatic reasoning-span detection (`strip_think: "auto"`) for non-thinking models.
  5. Configurable dtype ("auto" | "float16" | "bfloat16" | "float32") and
     warmup-cosine LR scheduling.
  6. Per-layer ||delta|| / ||h|| norm-ratio telemetry, accurate per-band anchor metrics,
     optional gradient-cosine alignment logging, and automatic stdout log teeing.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
import yaml
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as transformers_version

from adapter import (
    DeepAdapterWrapper,
    discover_transformer_blocks,
    resolve_depth_bands,
)


DEFAULT_OBJECTIVE_CFG = {
    "upper_ce_weight": 1.0,
    "upper_kl_weight": 0.0,
    "upper_anchor_weight": 1.0,
    "middle_ce_weight": 0.5,
    "middle_kl_weight": 0.0,
    "middle_anchor_weight": 1.0,
    "lower_ce_weight": 0.1,
    "lower_kl_weight": 0.0,
    "lower_anchor_weight": 1.0,
    "think_end_weight": 5.0,
}


class TeeStream:
    """Mirror stdout/stderr to a log file while preserving console output."""

    def __init__(self, stream, log_file):
        self._stream = stream
        self._log_file = log_file

    def write(self, data):
        self._stream.write(data)
        self._log_file.write(data)
        self._log_file.flush()

    def flush(self):
        self._stream.flush()
        self._log_file.flush()


def sanitize_floats(d: dict) -> None:
    for k, v in d.items():
        if isinstance(v, dict):
            sanitize_floats(v)
        elif isinstance(v, str):
            try:
                if "." in v or "e" in v.lower():
                    d[k] = float(v)
            except ValueError:
                pass


def str2bool(v) -> bool:
    if isinstance(v, bool):
        return v
    v_low = str(v).lower()
    if v_low in {"true", "1", "yes", "y", "on"}:
        return True
    if v_low in {"false", "0", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {v}")


def resolve_dtype(dtype_spec: str, device: torch.device, model_name: Optional[str] = None) -> torch.dtype:
    spec = (dtype_spec or "auto").lower()
    if device.type == "cpu":
        return torch.float32
    if spec == "float16":
        return torch.float16
    if spec == "bfloat16":
        return torch.bfloat16
    if spec == "float32":
        return torch.float32
    if spec == "auto":
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    raise ValueError(f"Unsupported model.dtype='{dtype_spec}'. Use auto|float16|bfloat16|float32.")


def detect_thinking_model(tokenizer, think_tags: Sequence[str]) -> bool:
    if not think_tags or len(think_tags) < 2:
        return False
    open_tag, close_tag = think_tags[0], think_tags[1]
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    if open_tag in vocab or close_tag in vocab:
        return True
    chat_tmpl = getattr(tokenizer, "chat_template", None) or ""
    if isinstance(chat_tmpl, str) and (open_tag in chat_tmpl or close_tag in chat_tmpl):
        return True
    return False


def strip_think_spans(text: str, think_tags: Sequence[str]) -> str:
    if not text or not think_tags or len(think_tags) < 2:
        return text
    open_tag, close_tag = re.escape(think_tags[0]), re.escape(think_tags[1])
    out = re.sub(rf"{open_tag}.*?{close_tag}", "", text, flags=re.S | re.I).strip()
    if think_tags[1] in out:
        out = out.split(think_tags[1], 1)[-1].strip()
    return out


def find_subsequence_positions(sequence: List[int], pattern: List[int]) -> List[int]:
    if not pattern or len(pattern) > len(sequence):
        return []
    out = []
    m = len(pattern)
    for i in range(len(sequence) - m + 1):
        if sequence[i:i + m] == pattern:
            out.append(i)
    return out


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass


def resolve_objective_cfg(cfg: dict) -> Dict[str, float]:
    out = dict(DEFAULT_OBJECTIVE_CFG)
    layer_obj = cfg.get("loss", {}).get("layer_objectives", {})
    out.update({k: float(v) for k, v in layer_obj.items()})

    legacy_kl = cfg.get("loss", {}).get("lambda_kl", None)
    legacy_anchor = cfg.get("loss", {}).get("lambda_anchor", None)
    if legacy_kl is not None and "layer_objectives" not in cfg.get("loss", {}):
        out["upper_kl_weight"] = float(legacy_kl)
        out["middle_kl_weight"] = float(legacy_kl)
    if legacy_anchor is not None and "layer_objectives" not in cfg.get("loss", {}):
        out["lower_anchor_weight"] = float(legacy_anchor)
    return out


class ActorJSONLDataset(Dataset):
    def __init__(
        self,
        path: str,
        tokenizer,
        max_seq_length: int = 1024,
        strip_think: bool = False,
        think_tags: Sequence[str] = ("<think>", "</think>"),
    ):
        self.examples = []
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.strip_think = bool(strip_think)
        self.think_tags = tuple(think_tags) if think_tags else ("<think>", "</think>")

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.examples.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        ex = self.examples[idx]
        msgs = ex.get("messages", [])
        if not msgs or msgs[-1]["role"] != "assistant":
            return self.__getitem__((idx + 1) % len(self))

        assistant_raw = msgs[-1]["content"]
        clean = re.sub(r"<latent>.*?</latent>", "", assistant_raw, flags=re.S | re.I).strip()
        if self.strip_think:
            clean = strip_think_spans(clean, self.think_tags)
        history = msgs[:-1]

        prompt = ""
        has_template = bool(getattr(self.tokenizer, "chat_template", None))
        if has_template:
            try:
                prompt = self.tokenizer.apply_chat_template(
                    history, tokenize=False, add_generation_prompt=True
                )
                open_tag = re.escape(self.think_tags[0])
                if not self.strip_think and re.search(rf"{open_tag}\s*$", prompt, flags=re.S | re.I):
                    clean = re.sub(rf"^\s*{open_tag}\s*", "", clean, flags=re.S | re.I)
            except Exception:
                prompt = ""

        if not prompt:
            for m in history:
                prompt += f"{m['role']}: {m['content']}\n"
            prompt += "assistant: "

        return {"prompt": prompt, "response": clean, "messages": msgs}


def build_think_aware_labels(
    seq: List[int],
    ctx_len: int,
    tokenizer,
    include_think: bool,
    think_tags: Sequence[str],
    strip_think: bool,
) -> List[int]:
    lbl = [-100] * len(seq)
    for i in range(ctx_len, len(seq)):
        lbl[i] = seq[i]

    if include_think or strip_think or not think_tags or len(think_tags) < 2:
        return lbl

    think_start_ids = tokenizer(think_tags[0], add_special_tokens=False)["input_ids"]
    think_end_ids = tokenizer(think_tags[1], add_special_tokens=False)["input_ids"]
    ts_len, te_len = len(think_start_ids), len(think_end_ids)
    if ts_len == 0 or te_len == 0:
        return lbl

    in_think = False
    i = 0
    while i < len(seq):
        if not in_think and seq[i:i + ts_len] == think_start_ids:
            in_think = True
            for j in range(i, min(i + ts_len, len(seq))):
                if j >= ctx_len:
                    lbl[j] = -100
            i += ts_len
            continue
        if in_think and seq[i:i + te_len] == think_end_ids:
            in_think = False
            i += te_len
            continue
        if in_think and i >= ctx_len:
            lbl[i] = -100
        i += 1

    return lbl


def build_ce_weights(
    labels: List[int],
    tokenizer,
    objective_cfg: Dict[str, float],
    think_tags: Sequence[str],
    strip_think: bool,
) -> torch.Tensor:
    weights = torch.ones(len(labels), dtype=torch.float32)
    think_end_w = float(objective_cfg.get("think_end_weight", 0.0))
    if strip_think or think_end_w <= 1.0 or not think_tags or len(think_tags) < 2:
        return weights

    supervised_positions = [i for i, tok in enumerate(labels) if tok != -100]
    if not supervised_positions:
        return weights

    supervised_tokens = [labels[i] for i in supervised_positions]
    think_end_ids = tokenizer(think_tags[1], add_special_tokens=False)["input_ids"]
    for start in find_subsequence_positions(supervised_tokens, think_end_ids):
        for j in range(start, start + len(think_end_ids)):
            pos = supervised_positions[j]
            weights[pos] = max(weights[pos], think_end_w)
    return weights


def collate_batch(batch, tokenizer, max_seq_length, objective_cfg, include_think, think_tags, strip_think):
    input_ids_list, labels_list, attn_list, weight_list = [], [], [], []
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.pad_token_id

    for ex in batch:
        ctx = tokenizer(ex["prompt"], add_special_tokens=False)["input_ids"]
        tgt = tokenizer(ex["response"], add_special_tokens=False)["input_ids"]
        seq = ctx + tgt + [eos_id]

        if len(seq) > max_seq_length:
            seq = seq[-max_seq_length:]
            ctx_len = max(0, len(seq) - len(tgt) - 1)
        else:
            ctx_len = len(ctx)

        lbl = build_think_aware_labels(seq, ctx_len, tokenizer, include_think, think_tags, strip_think)
        weights = build_ce_weights(lbl, tokenizer, objective_cfg, think_tags, strip_think)

        input_ids_list.append(torch.tensor(seq, dtype=torch.long))
        labels_list.append(torch.tensor(lbl, dtype=torch.long))
        attn_list.append(torch.ones(len(seq), dtype=torch.long))
        weight_list.append(weights)

    return {
        "input_ids": pad_sequence(input_ids_list, batch_first=True, padding_value=tokenizer.pad_token_id),
        "labels": pad_sequence(labels_list, batch_first=True, padding_value=-100),
        "attention_mask": pad_sequence(attn_list, batch_first=True, padding_value=0),
        "ce_weights": pad_sequence(weight_list, batch_first=True, padding_value=1.0),
    }


def load_jsonl_messages(path: str) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def build_anchor_text(cfg: dict, tokenizer) -> str:
    anchor_cfg = cfg.get("anchor", {})
    mode = anchor_cfg.get("mode", "instruction_text")
    if mode in ("instruction_text", "chat_history_file"):
        text_path = anchor_cfg.get("text_path")
        if not text_path:
            raise ValueError(f"anchor.text_path is required for mode={mode}")
        return Path(text_path).read_text(encoding="utf-8").strip()
    if mode == "compiled_history_from_dataset":
        rows = load_jsonl_messages(cfg["data"]["dataset_path"])
        max_examples = int(anchor_cfg.get("max_examples", 16))
        only_assistant = bool(anchor_cfg.get("only_assistant", False))
        history = []
        for row in rows[:max_examples]:
            for m in row.get("messages", []):
                if only_assistant and m.get("role") != "assistant":
                    continue
                history.append({"role": m["role"], "content": m["content"]})
        if not history:
            raise ValueError("Compiled history anchor is empty.")
        if getattr(tokenizer, "chat_template", None):
            return tokenizer.apply_chat_template(history, tokenize=False, add_generation_prompt=False)
        return "\n".join(f"{m['role']}: {m['content']}" for m in history)
    raise ValueError(f"Unknown anchor.mode: {mode}")


def get_anchor_vectors(
    model: DeepAdapterWrapper,
    tokenizer,
    device: torch.device,
    anchor_text: str,
    target_layers: List[int],
    max_length: int = 1024,
) -> Dict[int, torch.Tensor]:
    model.eval()
    model.set_adapters_enabled(False)
    model.set_capture_enabled(True)
    prev_telem = model.telemetry_enabled
    model.set_telemetry_enabled(False)

    tok_max = getattr(tokenizer, "model_max_length", max_length)
    eff_max = min(max_length, tok_max) if isinstance(tok_max, int) and 0 < tok_max < 100000 else max_length
    inputs = tokenizer(anchor_text, return_tensors="pt", truncation=True, max_length=eff_max)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        _ = model(**inputs, return_dict=True, use_cache=False)
        anchor_vecs = {}
        for idx in target_layers:
            pooled = model.get_pooled_hidden(idx, inputs.get("attention_mask"))
            anchor_vecs[idx] = pooled.detach().mean(dim=0).float()

    model.set_adapters_enabled(True)
    model.set_telemetry_enabled(prev_telem)
    model.train()
    return anchor_vecs


def group_anchor_loss(
    model: DeepAdapterWrapper,
    layers: List[int],
    weight: float,
    attention_mask: torch.Tensor,
    anchor_vecs: Dict[int, torch.Tensor],
    anchor_loss_type: str,
) -> torch.Tensor:
    if not layers or weight <= 0.0:
        return torch.tensor(0.0, device=attention_mask.device)
    losses = []
    for idx in layers:
        pooled = model.get_pooled_hidden(idx, attention_mask).float()
        target = anchor_vecs[idx].to(pooled.device).unsqueeze(0).expand_as(pooled)
        if anchor_loss_type == "cosine":
            losses.append((1.0 - F.cosine_similarity(pooled, target, dim=-1)).mean())
        elif anchor_loss_type == "mse":
            losses.append(F.mse_loss(pooled, target))
        else:
            raise ValueError(f"Unknown anchor_type: {anchor_loss_type}")
    return torch.stack(losses).mean() if losses else torch.tensor(0.0, device=attention_mask.device)


def weighted_ce_loss(logits: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    per_token = F.cross_entropy(
        logits.float().view(-1, logits.size(-1)),
        labels.view(-1),
        ignore_index=-100,
        reduction="none",
    ).view_as(labels)
    valid = (labels != -100).float()
    eff_weights = weights * valid
    denom = eff_weights.sum().clamp(min=1.0)
    return (per_token * eff_weights).sum() / denom


def compute_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    shift_labels: torch.Tensor,
    masked: bool = True,
) -> torch.Tensor:
    if not masked:
        return F.kl_div(
            F.log_softmax(student_logits.float(), dim=-1),
            F.softmax(teacher_logits.detach().float(), dim=-1),
            reduction="batchmean",
        )
    valid = (shift_labels != -100).float()
    log_p = F.log_softmax(student_logits.float(), dim=-1)
    p_base = F.softmax(teacher_logits.detach().float(), dim=-1)
    per_token_kl = F.kl_div(log_p, p_base, reduction="none").sum(dim=-1)
    denom = valid.sum().clamp(min=1.0)
    return (per_token_kl * valid).sum() / denom


def collect_group_params(model: DeepAdapterWrapper, group_layers: List[int]) -> List[torch.nn.Parameter]:
    params, seen = [], set()
    for idx in group_layers:
        k = str(idx)
        if k in model.adapters:
            for p in model.adapters[k].parameters():
                if p.requires_grad and id(p) not in seen:
                    params.append(p)
                    seen.add(id(p))
        if k in model.layer_scales:
            p = model.layer_scales[k]
            if p.requires_grad and id(p) not in seen:
                params.append(p)
                seen.add(id(p))
    return params


def assign_group_grads(loss: torch.Tensor, params: List[torch.nn.Parameter], retain_graph: bool) -> None:
    if not params or not loss.requires_grad:
        return
    grads = torch.autograd.grad(loss, params, retain_graph=retain_graph, allow_unused=True)
    for p, g in zip(params, grads):
        if g is None:
            continue
        if p.grad is None:
            p.grad = g.detach().clone()
        else:
            p.grad.add_(g.detach())


def compute_grad_cosine(loss_a: torch.Tensor, loss_b: torch.Tensor, params: List[torch.nn.Parameter]) -> Optional[float]:
    if not params or not loss_a.requires_grad or not loss_b.requires_grad:
        return None
    ga = torch.autograd.grad(loss_a, params, retain_graph=True, allow_unused=True)
    gb = torch.autograd.grad(loss_b, params, retain_graph=True, allow_unused=True)
    va = torch.cat([g.detach().float().reshape(-1) for g in ga if g is not None]) if any(g is not None for g in ga) else None
    vb = torch.cat([g.detach().float().reshape(-1) for g in gb if g is not None]) if any(g is not None for g in gb) else None
    if va is None or vb is None or va.numel() != vb.numel():
        return None
    denom = (va.norm() * vb.norm()).clamp(min=1e-12)
    return float(torch.dot(va, vb).item() / denom.item())


def build_scheduler(optimizer, schedule_name: str, total_steps: int, warmup_ratio: float):
    sched = (schedule_name or "warmup_cosine").lower()
    total_steps = max(1, total_steps)
    if sched == "none":
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
    if sched == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    if sched == "warmup_cosine":
        warmup_steps = max(1, int(total_steps * warmup_ratio)) if total_steps > 10 else 0

        def lr_lambda(current_step: int) -> float:
            if warmup_steps > 0 and current_step < warmup_steps:
                return float(current_step + 1) / float(warmup_steps)
            progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            progress = min(1.0, max(0.0, progress))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    raise ValueError(f"Unknown optim.schedule='{schedule_name}'. Use warmup_cosine|cosine|none.")


def collect_system_metadata(device: torch.device) -> dict:
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python_version": sys.version,
        "pytorch_version": torch.__version__,
        "transformers_version": transformers_version,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "device": str(device),
    }
    if torch.cuda.is_available():
        idx = device.index if device.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        meta["gpu"] = {
            "name": torch.cuda.get_device_name(idx),
            "total_memory_bytes": int(props.total_memory),
            "multi_processor_count": int(props.multi_processor_count),
            "major": int(props.major),
            "minor": int(props.minor),
        }
    return meta


def _save_checkpoint(
    model: DeepAdapterWrapper,
    path: Path,
    cfg: dict,
    lower_layers: List[int],
    middle_layers: List[int],
    upper_layers: List[int],
    target_layers: List[int],
    objective_cfg: Dict[str, float],
    half: bool = False,
) -> None:
    trainable_keys = {name for name, param in model.named_parameters() if param.requires_grad}
    state = {k: v.half() if half else v for k, v in model.state_dict().items() if k in trainable_keys}
    torch.save(
        {
            "state": state,
            "cfg": cfg,
            "arch": model.arch.to_metadata(),
            "scale_mode": model.scale_mode,
            "max_relative_norm": model.max_relative_norm,
            "hook_site": model.hook_site,
            "lower_layers": lower_layers,
            "middle_layers": middle_layers,
            "upper_layers": upper_layers,
            "target_layers": target_layers,
            "objective_cfg": objective_cfg,
        },
        path,
    )


def _extract_band_config(cfg: dict) -> Tuple[Optional[dict], Optional[dict]]:
    ad_cfg = cfg.get("adapter", {})
    explicit = dict(ad_cfg.get("explicit_layers") or {})
    # Backward compatibility with legacy top-level lower_layers/middle_layers/upper_layers
    for name in ("lower", "middle", "upper"):
        legacy_key = f"{name}_layers"
        if legacy_key in ad_cfg and ad_cfg[legacy_key] and not explicit.get(name):
            explicit[name] = list(ad_cfg[legacy_key])
    depth_bands = ad_cfg.get("depth_bands")
    return depth_bands, explicit


def train(args: argparse.Namespace) -> dict:
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    sanitize_floats(cfg)

    if args.model_name:
        cfg.setdefault("model", {})["name"] = args.model_name
    if args.scale_mode:
        cfg.setdefault("adapter", {})["scale_mode"] = args.scale_mode
    if args.dtype:
        cfg.setdefault("model", {})["dtype"] = args.dtype

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    log_path = Path(args.log_file) if args.log_file else (Path("logs") / f"{save_dir.name}.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = open(log_path, "w", encoding="utf-8")
    orig_stdout = sys.stdout
    sys.stdout = TeeStream(orig_stdout, log_fh)

    try:
        objective_cfg = resolve_objective_cfg(cfg)
        include_think = bool(cfg.get("training", {}).get("include_think", args.include_think))
        seed = int(cfg.get("training", {}).get("seed", args.seed))
        deterministic = bool(cfg.get("training", {}).get("deterministic", False))
        set_seed(seed, deterministic=deterministic)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        run_meta = collect_system_metadata(device)
        host_dtype = resolve_dtype(cfg.get("model", {}).get("dtype", "auto"), device, cfg["model"]["name"])

        print(
            f"[ReINE Model-Agnostic Training] model={cfg['model']['name']} "
            f"device={device} dtype={host_dtype} seed={seed}"
        )

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)

        tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["name"], use_fast=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        think_tags = cfg.get("data", {}).get("think_tags") or ["<think>", "</think>"]
        strip_cfg = cfg.get("data", {}).get("strip_think", "auto")
        if isinstance(strip_cfg, str) and strip_cfg.lower() == "auto":
            is_thinking = detect_thinking_model(tokenizer, think_tags)
            strip_think = not is_thinking
        else:
            strip_think = bool(strip_cfg)
            is_thinking = not strip_think

        if strip_think:
            objective_cfg["think_end_weight"] = 0.0
            include_think = False

        print(f"Thinking model detected={is_thinking} | strip_think={strip_think} | include_think={include_think}")

        base = AutoModelForCausalLM.from_pretrained(
            cfg["model"]["name"],
            dtype=host_dtype,
        ).to(device)

        arch = discover_transformer_blocks(base, blocks_path=cfg.get("adapter", {}).get("blocks_path"))
        depth_bands, explicit_layers = _extract_band_config(cfg)
        resolved_bands = resolve_depth_bands(arch.num_layers, depth_bands=depth_bands, explicit_layers=explicit_layers)
        lower_layers = resolved_bands["lower"]
        middle_layers = resolved_bands["middle"]
        upper_layers = resolved_bands["upper"]
        target_layers = sorted(set(lower_layers + middle_layers + upper_layers))
        if not target_layers:
            raise ValueError("Resolved target_layers is empty.")

        raw_scale_init = cfg.get("adapter", {}).get("layer_scale_init", {})
        layer_scale_init = {int(k): float(v) for k, v in raw_scale_init.items()}

        scale_mode = cfg.get("adapter", {}).get("scale_mode", "rms_matched")
        max_rel_norm = float(cfg.get("adapter", {}).get("max_relative_norm", 0.15))
        hook_site = cfg.get("adapter", {}).get("hook_site", "block_output")
        log_norm_ratios = bool(cfg.get("telemetry", {}).get("log_norm_ratios", True))
        log_grad_align = bool(cfg.get("telemetry", {}).get("log_grad_alignment", False))
        log_every = int(cfg.get("telemetry", {}).get("log_every_steps", 10))

        model = DeepAdapterWrapper(
            base_model=base,
            tokenizer=tokenizer,
            rank=int(cfg["adapter"].get("rank", 16)),
            alpha=float(cfg["adapter"].get("alpha", 16.0)),
            dropout=float(cfg["adapter"].get("dropout", 0.1)),
            target_layers=target_layers,
            layer_scale_init=layer_scale_init,
            capture_layers=target_layers,
            scale_mode=scale_mode,
            max_relative_norm=max_rel_norm,
            hook_site=hook_site,
            blocks_path=cfg.get("adapter", {}).get("blocks_path"),
            telemetry_enabled=log_norm_ratios,
        ).to(device)

        for p in model.base.parameters():
            p.requires_grad = False
        if cfg["adapter"].get("freeze_layer_scales", False):
            model.freeze_layer_scales()

        highway_report = model.verify_residual_highway()
        print(f"Discovered arch: {model.arch.to_metadata()}")
        print(f"Highway probe:   {highway_report}")
        if highway_report.get("highway_class") == "post_ln_or_attenuated_highway":
            print("[WARNING] Model exhibits Post-LN / attenuated skip behavior; residual steering dynamics may differ.")

        upper_params = collect_group_params(model, upper_layers)
        middle_params = collect_group_params(model, middle_layers)
        lower_params = collect_group_params(model, lower_layers)
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        trainable_param_count = sum(p.numel() for p in trainable_params)
        total_param_count = sum(p.numel() for p in model.parameters())

        print(f"Bands (L={arch.num_layers}): lower={lower_layers} middle={middle_layers} upper={upper_layers}")
        print(f"Trainable params: {trainable_param_count:,} / {total_param_count:,} ({100.0 * trainable_param_count / max(1, total_param_count):.4f}%)")
        print(f"scale_mode={scale_mode} hook_site={hook_site} objective_cfg={objective_cfg}")

        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=float(cfg["optim"]["lr_adapter"]),
            weight_decay=float(cfg["optim"].get("weight_decay", 0.0)),
        )

        max_seq_length = int(cfg["data"].get("max_seq_length", 1024))
        ds = ActorJSONLDataset(
            cfg["data"]["dataset_path"],
            tokenizer,
            max_seq_length=max_seq_length,
            strip_think=strip_think,
            think_tags=think_tags,
        )
        loader = DataLoader(
            ds,
            batch_size=int(cfg["training"]["batch_size"]),
            shuffle=True,
            collate_fn=lambda b: collate_batch(
                b, tokenizer, max_seq_length, objective_cfg, include_think, think_tags, strip_think
            ),
        )

        anchor_vecs: Dict[int, torch.Tensor] = {}
        anchor_loss_type = cfg.get("loss", {}).get("anchor_type", "cosine")
        masked_kl = bool(cfg.get("loss", {}).get("masked_kl", True))

        any_anchor_weight = any(
            float(objective_cfg.get(f"{grp}_anchor_weight", 0.0)) > 0.0
            for grp in ("lower", "middle", "upper")
        )
        any_kl_weight = any(
            float(objective_cfg.get(f"{grp}_kl_weight", 0.0)) > 0.0
            for grp in ("lower", "middle", "upper")
        )

        if target_layers and any_anchor_weight:
            anchor_text = build_anchor_text(cfg, tokenizer)
            anchor_vecs = get_anchor_vectors(
                model, tokenizer, device, anchor_text, target_layers, max_length=max_seq_length
            )
            print("Built frozen-host anchor vectors for all target layers.")

        epochs = int(args.epochs if args.epochs is not None else cfg["training"]["epochs"])
        planned_steps = epochs * len(loader)
        total_steps = min(planned_steps, args.max_steps) if args.max_steps else planned_steps
        scheduler = build_scheduler(
            optimizer,
            cfg.get("optim", {}).get("schedule", "warmup_cosine"),
            total_steps=total_steps,
            warmup_ratio=float(cfg.get("optim", {}).get("warmup_ratio", 0.05)),
        )

        resolved_cfg = dict(cfg)
        resolved_cfg.setdefault("model", {})["resolved_dtype"] = str(host_dtype)
        resolved_cfg.setdefault("data", {})["resolved_strip_think"] = strip_think
        resolved_cfg.setdefault("adapter", {})["resolved_layers"] = resolved_bands
        resolved_cfg.setdefault("adapter", {})["arch"] = model.arch.to_metadata()
        resolved_cfg.setdefault("training", {})["seed"] = seed
        resolved_cfg["training"]["include_think"] = include_think
        resolved_cfg.setdefault("loss", {})["layer_objectives"] = objective_cfg
        (save_dir / "resolved_config.yaml").write_text(
            yaml.safe_dump(resolved_cfg, sort_keys=False), encoding="utf-8"
        )

        model.train()
        step = 0
        start_time = time.perf_counter()
        last_metrics: Dict[str, Optional[float]] = {}
        last_grad_align: Dict[str, Optional[float]] = {}
        nan_detected = False

        stop_early = False
        for epoch in range(epochs):
            for batch in loader:
                step += 1
                batch = {k: v.to(device) for k, v in batch.items()}
                optimizer.zero_grad(set_to_none=True)

                base_logits = None
                if any_kl_weight:
                    with torch.no_grad():
                        model.set_adapters_enabled(False)
                        base_out = model(
                            input_ids=batch["input_ids"],
                            attention_mask=batch["attention_mask"],
                            return_dict=True,
                            use_cache=False,
                        )
                        base_logits = base_out.logits[:, :-1].contiguous()
                        model.set_adapters_enabled(True)

                out = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    return_dict=True,
                    use_cache=False,
                )
                shift_logits = out.logits[:, :-1].contiguous()
                shift_labels = batch["labels"][:, 1:].contiguous()
                shift_ce_weights = batch["ce_weights"][:, 1:].contiguous()

                ce_loss = weighted_ce_loss(shift_logits, shift_labels, shift_ce_weights)
                if any_kl_weight and base_logits is not None:
                    kl_loss = compute_kl_loss(shift_logits, base_logits, shift_labels, masked=masked_kl)
                else:
                    kl_loss = torch.tensor(0.0, device=device)

                lower_anchor = group_anchor_loss(
                    model, lower_layers, objective_cfg["lower_anchor_weight"],
                    batch["attention_mask"], anchor_vecs, anchor_loss_type
                )
                middle_anchor = group_anchor_loss(
                    model, middle_layers, objective_cfg["middle_anchor_weight"],
                    batch["attention_mask"], anchor_vecs, anchor_loss_type
                )
                upper_anchor = group_anchor_loss(
                    model, upper_layers, objective_cfg["upper_anchor_weight"],
                    batch["attention_mask"], anchor_vecs, anchor_loss_type
                )

                upper_loss = (
                    objective_cfg["upper_ce_weight"] * ce_loss
                    + objective_cfg["upper_kl_weight"] * kl_loss
                    + objective_cfg["upper_anchor_weight"] * upper_anchor
                )
                middle_loss = (
                    objective_cfg["middle_ce_weight"] * ce_loss
                    + objective_cfg["middle_kl_weight"] * kl_loss
                    + objective_cfg["middle_anchor_weight"] * middle_anchor
                )
                lower_loss = (
                    objective_cfg["lower_ce_weight"] * ce_loss
                    + objective_cfg["lower_kl_weight"] * kl_loss
                    + objective_cfg["lower_anchor_weight"] * lower_anchor
                )

                if log_grad_align and (step % log_every == 0):
                    if any_anchor_weight:
                        last_grad_align = {
                            "upper_ce_vs_anchor": compute_grad_cosine(ce_loss, upper_anchor, upper_params),
                            "middle_ce_vs_anchor": compute_grad_cosine(ce_loss, middle_anchor, middle_params),
                            "lower_ce_vs_anchor": compute_grad_cosine(ce_loss, lower_anchor, lower_params),
                        }

                assign_group_grads(upper_loss, upper_params, retain_graph=True)
                assign_group_grads(middle_loss, middle_params, retain_graph=True)
                assign_group_grads(lower_loss, lower_params, retain_graph=False)

                torch.nn.utils.clip_grad_norm_(
                    trainable_params, float(cfg["training"].get("max_grad_norm", 1.0))
                )
                optimizer.step()
                scheduler.step()

                active_anchors = [
                    float(val.item())
                    for val, w in (
                        (lower_anchor, objective_cfg["lower_anchor_weight"]),
                        (middle_anchor, objective_cfg["middle_anchor_weight"]),
                        (upper_anchor, objective_cfg["upper_anchor_weight"]),
                    )
                    if w > 0.0
                ]
                mean_anchor = sum(active_anchors) / len(active_anchors) if active_anchors else 0.0

                last_metrics = {
                    "ce": float(ce_loss.item()),
                    "kl": float(kl_loss.item()),
                    "anchor": float(mean_anchor),
                    "anchor_lower": float(lower_anchor.item()),
                    "anchor_middle": float(middle_anchor.item()),
                    "anchor_upper": float(upper_anchor.item()),
                    "upper": float(upper_loss.item()),
                    "middle": float(middle_loss.item()),
                    "lower": float(lower_loss.item()),
                }

                if not math.isfinite(last_metrics["ce"]):
                    nan_detected = True
                    print(f"[ERROR] Non-finite CE detected at step={step}: {last_metrics}")
                    stop_early = True
                    break

                if step % log_every == 0 or step == 1 or step == total_steps:
                    mean_rel = (
                        sum(v["mean_rel_norm"] for v in model.telemetry_cache.values()) / max(1, len(model.telemetry_cache))
                        if model.telemetry_cache else 0.0
                    )
                    print(
                        f"[ReINE] ep={epoch+1} step={step}/{total_steps} "
                        f"lr={scheduler.get_last_lr()[0]:.2e} "
                        f"ce={last_metrics['ce']:.4f} kl={last_metrics['kl']:.4f} "
                        f"anc={last_metrics['anchor']:.4f} rel_norm={mean_rel:.4f}"
                    )

                save_every = int(cfg["training"].get("save_every_steps", 150))
                if save_every > 0 and step % save_every == 0:
                    _save_checkpoint(
                        model, save_dir / f"adapter_ckpt_{step}.pt", resolved_cfg,
                        lower_layers, middle_layers, upper_layers, target_layers, objective_cfg, half=False
                    )

                if args.max_steps and step >= args.max_steps:
                    stop_early = True
                    break
            if stop_early:
                break

        wall_time_sec = time.perf_counter() - start_time
        _save_checkpoint(
            model, save_dir / "adapter_final.pt", resolved_cfg,
            lower_layers, middle_layers, upper_layers, target_layers, objective_cfg, half=True
        )

        final_layer_scales = {str(idx): float(model.layer_scales[str(idx)].item()) for idx in target_layers}
        peak_alloc = int(torch.cuda.max_memory_allocated(device)) if torch.cuda.is_available() else 0
        peak_reserved = int(torch.cuda.max_memory_reserved(device)) if torch.cuda.is_available() else 0

        metadata = {
            "system": run_meta,
            "run": {
                "wall_time_seconds": wall_time_sec,
                "wall_time_minutes": wall_time_sec / 60.0,
                "save_dir": str(save_dir.resolve()),
                "log_file": str(log_path.resolve()),
                "dataset_path": str(Path(cfg["data"]["dataset_path"]).resolve()),
                "dataset_examples": len(ds),
                "epochs": epochs,
                "steps_total": total_steps,
                "steps_completed": step,
                "batch_size": int(cfg["training"]["batch_size"]),
                "max_seq_length": max_seq_length,
                "seed": seed,
                "deterministic": deterministic,
                "include_think": include_think,
                "strip_think": strip_think,
                "nan_detected": nan_detected,
            },
            "model": {
                "name": cfg["model"]["name"],
                "dtype": str(host_dtype),
                "arch": model.arch.to_metadata(),
                "highway_verification": highway_report,
                "scale_mode": scale_mode,
                "max_relative_norm": max_rel_norm,
                "hook_site": hook_site,
                "total_params": total_param_count,
                "trainable_params": trainable_param_count,
                "trainable_fraction": trainable_param_count / max(total_param_count, 1),
                "lower_layers": lower_layers,
                "middle_layers": middle_layers,
                "upper_layers": upper_layers,
                "final_layer_scales": final_layer_scales,
            },
            "objective": {
                "anchor_type": anchor_loss_type,
                "masked_kl": masked_kl,
                "layer_objectives": objective_cfg,
                "final_losses": last_metrics,
                "final_grad_alignment": last_grad_align,
            },
            "telemetry": {
                "final_norm_ratios": model.telemetry_cache,
            },
            "memory": {
                "peak_vram_allocated_bytes": peak_alloc,
                "peak_vram_reserved_bytes": peak_reserved,
                "peak_vram_allocated_gb": peak_alloc / (1024 ** 3),
                "peak_vram_reserved_gb": peak_reserved / (1024 ** 3),
            },
        }
        (save_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        model.remove_hooks()
        print(f"ReINE training complete in {wall_time_sec:.1f}s -> {save_dir / 'adapter_final.pt'}")
        return metadata
    finally:
        sys.stdout = orig_stdout
        log_fh.close()


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train a model-agnostic ReINE adapter.")
    ap.add_argument("--config", default="config.yaml", help="Path to config YAML")
    ap.add_argument("--save_dir", required=True, help="Directory to save checkpoints and metadata")
    ap.add_argument("--model_name", default=None, help="Optional override for model.name")
    ap.add_argument("--scale_mode", default=None, help="Optional override for adapter.scale_mode")
    ap.add_argument("--dtype", default=None, help="Optional override for model.dtype")
    ap.add_argument("--epochs", type=int, default=None, help="Optional override for training.epochs")
    ap.add_argument("--max_steps", type=int, default=None, help="Optional step cap for fast smoke tests")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log_file", default="", help="Optional path for teed stdout log")
    ap.add_argument("--include_think", type=str2bool, nargs="?", const=True, default=False)
    return ap


if __name__ == "__main__":
    train(build_argparser().parse_args())

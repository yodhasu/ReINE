#!/usr/bin/env python3
"""
ReINE Model-Agnostic Interactive & Batch Chat Script (Pillar 1 Redesign).

Upgrades over legacy chat_adapter.py:
  1. Uses discover_transformer_blocks() instead of hardcoded `base.model.layers`.
  2. Restores scale_mode, max_relative_norm, hook_site, blocks_path, and target_layers
     directly from checkpoint metadata (with config fallback).
  3. Supports both chat-templated instruct models and base models without a chat template.
  4. Adds non-interactive `--prompt` / `--prompts_json` mode for automated Colab evaluation.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from adapter import DeepAdapterWrapper, discover_transformer_blocks, resolve_depth_bands


def strip_thoughts(text: str, think_tags: Tuple[str, str] = ("<think>", "</think>")) -> str:
    if not text:
        return text
    open_tag, close_tag = re.escape(think_tags[0]), re.escape(think_tags[1])
    cleaned = re.sub(rf"{open_tag}.*?{close_tag}", "", text, flags=re.S | re.I).strip()
    if think_tags[1] in cleaned:
        cleaned = cleaned.split(think_tags[1], 1)[-1].strip()
    return cleaned.strip()


def resolve_dtype(dtype_spec: str, device: torch.device) -> torch.dtype:
    spec = (dtype_spec or "auto").lower()
    if device.type == "cpu":
        return torch.float32
    if spec == "float16":
        return torch.float16
    if spec == "bfloat16":
        return torch.bfloat16
    if spec == "float32":
        return torch.float32
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def format_prompt(tokenizer, history: List[dict]) -> str:
    if getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                history, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            pass
    out = ""
    for m in history:
        out += f"{m['role']}: {m['content']}\n"
    out += "assistant: "
    return out


def load_steered_model(
    checkpoint_path: str,
    config_path: str,
    model_name_override: Optional[str] = None,
    dtype_override: Optional[str] = None,
):
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    ckpt_cfg = ckpt.get("cfg", {})

    model_name = model_name_override or ckpt_cfg.get("model", {}).get("name") or cfg["model"]["name"]
    dtype_spec = dtype_override or cfg.get("model", {}).get("dtype", "auto")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    host_dtype = resolve_dtype(dtype_spec, device)

    print(f"Loading base model: {model_name} (device={device}, dtype={host_dtype})")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(model_name, dtype=host_dtype).to(device)
    ad_cfg = ckpt_cfg.get("adapter") or cfg.get("adapter", {})
    blocks_path = ckpt.get("arch", {}).get("blocks_path") or ad_cfg.get("blocks_path")
    arch = discover_transformer_blocks(base, blocks_path=blocks_path)

    if "target_layers" in ckpt:
        target_layers = list(ckpt["target_layers"])
    else:
        bands = resolve_depth_bands(
            arch.num_layers,
            depth_bands=ad_cfg.get("depth_bands"),
            explicit_layers=ad_cfg.get("explicit_layers"),
        )
        target_layers = sorted(set(bands["lower"] + bands["middle"] + bands["upper"]))

    raw_scale_init = ad_cfg.get("layer_scale_init", {})
    layer_scale_init = {int(k): float(v) for k, v in raw_scale_init.items()}
    scale_mode = ckpt.get("scale_mode") or ad_cfg.get("scale_mode", "rms_matched")
    max_rel_norm = float(ckpt.get("max_relative_norm", ad_cfg.get("max_relative_norm", 0.15)))
    hook_site = ckpt.get("hook_site") or ad_cfg.get("hook_site", "block_output")

    wrapper = DeepAdapterWrapper(
        base_model=base,
        tokenizer=tokenizer,
        rank=int(ad_cfg.get("rank", 16)),
        alpha=float(ad_cfg.get("alpha", 16.0)),
        dropout=float(ad_cfg.get("dropout", 0.0)),
        target_layers=target_layers,
        layer_scale_init=layer_scale_init,
        scale_mode=scale_mode,
        max_relative_norm=max_rel_norm,
        hook_site=hook_site,
        blocks_path=blocks_path,
    )
    wrapper.load_state_dict(ckpt["state"], strict=False)
    wrapper.to(device)
    wrapper.eval()

    for ad in wrapper.adapters.values():
        ad.float()
    for s in wrapper.layer_scales.values():
        s.data = s.data.float()

    print(
        f"Loaded ReINE checkpoint: arch={arch.blocks_path} ({arch.topology_tag}, L={arch.num_layers}) "
        f"scale_mode={scale_mode} hook_site={hook_site} layers={target_layers}"
    )
    return wrapper, tokenizer, cfg, device


@torch.no_grad()
def generate_reply(
    wrapper: DeepAdapterWrapper,
    tokenizer,
    device: torch.device,
    history: List[dict],
    max_new_tokens: int = 128,
    do_sample: bool = False,
    temperature: float = 0.0,
    top_p: float = 1.0,
    think_tags: Tuple[str, str] = ("<think>", "</think>"),
) -> Tuple[str, str]:
    prompt = format_prompt(tokenizer, history)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "do_sample": bool(do_sample),
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    output_ids = wrapper.base.generate(**inputs, **gen_kwargs)
    generated_ids = output_ids[0][inputs.input_ids.shape[1]:]
    raw_reply = tokenizer.decode(generated_ids, skip_special_tokens=False)
    clean_reply = strip_thoughts(
        tokenizer.decode(generated_ids, skip_special_tokens=True),
        think_tags=think_tags,
    )
    return raw_reply, clean_reply


def chat_adapter(args: argparse.Namespace) -> None:
    wrapper, tokenizer, cfg, device = load_steered_model(
        args.ckpt, args.config, args.model_name, args.dtype
    )
    think_tags = tuple(cfg.get("data", {}).get("think_tags") or ("<think>", "</think>"))
    chat_cfg = cfg.get("chat", {})
    max_new_tokens = int(args.max_new_tokens or chat_cfg.get("max_new_tokens", 256))
    do_sample = bool(chat_cfg.get("do_sample", False))
    temperature = float(chat_cfg.get("temperature", 0.0))
    top_p = float(chat_cfg.get("top_p", 1.0))

    if args.prompt:
        raw, clean = generate_reply(
            wrapper, tokenizer, device, [{"role": "user", "content": args.prompt}],
            max_new_tokens=max_new_tokens, do_sample=do_sample,
            temperature=temperature, top_p=top_p, think_tags=think_tags,
        )
        print(json.dumps({"prompt": args.prompt, "raw": raw, "clean": clean}, indent=2))
        wrapper.remove_hooks()
        return

    print("\n--- REINE MODEL-AGNOSTIC CHAT ---")
    print("Residual adapters ON | Frozen host model | Type 'exit' to quit.\n")
    history: List[dict] = []
    try:
        while True:
            user = input("User: ").strip()
            if user.lower() in ("exit", "quit"):
                break
            if not user:
                continue
            history.append({"role": "user", "content": user})
            raw, clean = generate_reply(
                wrapper, tokenizer, device, history,
                max_new_tokens=max_new_tokens, do_sample=do_sample,
                temperature=temperature, top_p=top_p, think_tags=think_tags,
            )
            print(f"REINE: {clean}\n")
            history.append({"role": "assistant", "content": clean})
    except KeyboardInterrupt:
        pass
    finally:
        wrapper.remove_hooks()
    print("\n[Chat ended]")


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Model-agnostic ReINE inference/chat.")
    ap.add_argument("--ckpt", required=True, help="Path to adapter_final.pt")
    ap.add_argument("--config", default="config.yaml", help="Path to resolved_config.yaml or config.yaml")
    ap.add_argument("--model_name", default=None, help="Optional base model override")
    ap.add_argument("--dtype", default=None, help="Optional dtype override")
    ap.add_argument("--prompt", default="", help="Run single non-interactive prompt and print JSON")
    ap.add_argument("--max_new_tokens", type=int, default=0, help="Override max_new_tokens")
    return ap


if __name__ == "__main__":
    chat_adapter(build_argparser().parse_args())

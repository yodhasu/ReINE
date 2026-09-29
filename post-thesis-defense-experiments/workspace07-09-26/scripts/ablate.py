#!/usr/bin/env python3
"""
ReINE ablation runner — auto train + test + probe.

One config (ablation_config.yaml at workspace root) drives the full pipeline:
  1. TRAIN: builds a run folder runs/run-<title>-<date>/, writes a resolved
     train_config.yaml there, then invokes train_adapter.py.
  2. TEST:  loads the just-trained adapter, runs the test prompts from the
     config, writes output_<run>_test.json into the run folder.
  3. PROBE: permutation state tracking (Rafael et al. method). DEFERRED —
     prints "probe: skipped (not implemented)" for now.

Usage:
  python scripts/ablate.py                             # uses ./ablation_config.yaml
  python scripts/ablate.py --config other.yaml
  python scripts/ablate.py --dry-run                   # resolve + print plan, no execution
  python scripts/ablate.py --skip-train               # test-only on existing run folder
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

# ── path setup: make scripts/ importable as a package-less dir ──────────────
SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE  = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

# ── helpers ──────────────────────────────────────────────────────────────────
def ts() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")

def run_dir_for(title: str, root: Path) -> Path:
    safe = re.sub(r"[^a-zA-Z0-9_-]+", "-", title).strip("-").lower()
    return root / f"run-{safe}-{ts()}"

def write_train_config(cfg: dict, out_path: Path) -> None:
    """Project ablation_config subset → legacy train_adapter.py config shape."""
    train_cfg = {
        "model": {"name": cfg["model"]["name"]},
        "data": {
            "dataset_path": cfg["data"]["dataset_path"],
            "max_seq_length": cfg["data"]["max_seq_length"],
        },
        "adapter": dict(cfg["adapter"]),
        "anchor": {
            k: v for k, v in cfg["anchor"].items()
            if k in ("mode", "text_path", "max_examples", "only_assistant")
        },
        "training": dict(cfg["training"]),
        "optim": dict(cfg["optim"]),
        "loss": dict(cfg["loss"]),
    }
    out_path.write_text(yaml.safe_dump(train_cfg, sort_keys=False), encoding="utf-8")

def venv_python() -> str:
    """Return the venv python executable; abort if not found."""
    py = WORKSPACE / ".venv" / "Scripts" / "python.exe"
    if not py.exists():
        py = WORKSPACE / ".venv" / "bin" / "python"
    if not py.exists():
        print(f"[error] venv python not found at {py}", file=sys.stderr)
        sys.exit(2)
    return str(py)

def clean_env() -> dict:
    """Strip PYTHONPATH (Hermes-inherited poison) for subprocess calls."""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    return env

# ── stage 1: train ───────────────────────────────────────────────────────────
def stage_train(cfg: dict, run_folder: Path, py: str, env: dict) -> Path:
    train_cfg_path = run_folder / "train_config.yaml"
    write_train_config(cfg, train_cfg_path)

    cmd = [
        py, str(SCRIPT_DIR / "train_adapter.py"),
        "--config", str(train_cfg_path),
        "--save_dir", str(run_folder),
        "--seed", str(cfg["training"].get("seed", 42)),
        "--include_think", str(cfg["training"].get("include_think", False)).lower(),
    ]
    print(f"[train] cmd: {' '.join(cmd)}")
    t0 = time.perf_counter()
    r = subprocess.run(cmd, env=env, cwd=str(WORKSPACE))
    elapsed = time.perf_counter() - t0
    if r.returncode != 0:
        print(f"[train] FAILED rc={r.returncode} after {elapsed:.1f}s", file=sys.stderr)
        sys.exit(r.returncode)
    print(f"[train] done in {elapsed:.1f}s → {run_folder / 'adapter_final.pt'}")
    return run_folder / "adapter_final.pt"

# ── stage 2: test (mirrors ablation-test-reineonly.py logic) ────────────────
def strip_thoughts(text: str) -> str:
    if not text:
        return text
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[-1].strip()
    return text.strip()

def stage_test(cfg: dict, run_folder: Path, ckpt_path: Path, py: str, env: dict, vanilla: bool = False) -> Path:
    """Run test prompts against the just-trained adapter (or plain host if vanilla), in-process."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = cfg["model"]["name"]
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}.get(
        cfg["model"].get("dtype", "float16"), torch.float16
    )

    print(f"[test] loading host {model_name} on {device}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)

    if vanilla:
        wrapper = None  # plain host — no adapter
        gen_model = base
    else:
        from adapter import DeepAdapterWrapper
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        target_layers = ckpt.get("target_layers") or cfg["adapter"].get("lower_layers", [])
        layer_scale_init = {int(k): float(v) for k, v in cfg["adapter"].get("layer_scale_init", {}).items()}

        wrapper = DeepAdapterWrapper(
            base_model=base, tokenizer=tokenizer,
            rank=cfg["adapter"].get("rank", 16),
            alpha=cfg["adapter"].get("alpha", 16.0),
            dropout=cfg["adapter"].get("dropout", 0.1),
            target_layers=target_layers, layer_scale_init=layer_scale_init,
        )
        wrapper.load_state_dict(ckpt["state"], strict=False)
        wrapper.to(device); wrapper.eval()
        for ad in wrapper.adapters.values(): ad.float()
        for s in wrapper.layer_scales.values(): s.data = s.data.float()
        gen_model = wrapper.base  # hooks are registered on base blocks

    tcfg = cfg["test"]
    max_new = tcfg.get("max_new_tokens", 512)
    do_sample = tcfg.get("do_sample", True)
    temp = tcfg.get("temperature", 0.0)
    top_p = tcfg.get("top_p", 1.0)
    strip = tcfg.get("strip_thoughts", True)
    prompts = tcfg.get("prompts", [])

    results = []
    for i, p in enumerate(prompts):
        print(f"  └─ test {i+1}/{len(prompts)}: {p[:50]}")
        chat = [{"role": "user", "content": p}]
        formatted = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(formatted, return_tensors="pt").to(device)
        ilen = inputs.input_ids.shape[1]
        gen_kwargs = {"max_new_tokens": max_new, "pad_token_id": tokenizer.pad_token_id}
        if do_sample and temp > 0:
            gen_kwargs.update({"do_sample": True, "temperature": temp, "top_p": top_p})
        else:
            gen_kwargs.update({"do_sample": False})

        t0 = time.perf_counter()
        with torch.no_grad():
            out_ids = gen_model.generate(**inputs, **gen_kwargs)
        elapsed = time.perf_counter() - t0
        gen_ids = out_ids[0][ilen:]
        raw = tokenizer.decode(gen_ids, skip_special_tokens=False)
        clean = strip_thoughts(tokenizer.decode(gen_ids, skip_special_tokens=True)) if strip else raw
        cot = ""
        m = re.search(r"<think>(.*?)</think>", raw, flags=re.S | re.I)
        if m: cot = m.group(1).strip()
        elif "</think>" in raw: cot = raw.split("</think>")[0].replace("<think>", "").strip()

        results.append({
            "prompt": p, "raw_generation": raw, "clean_response": clean, "cot_trace": cot,
            "metrics": {
                "latency_seconds": elapsed, "tokens_generated": len(gen_ids),
                "tokens_per_second": len(gen_ids) / max(0.001, elapsed),
            }
        })

    payload = {
        "run_title": cfg["run_title"] + ("--vanilla" if vanilla else ""),
        "adapter_checkpoint": "none (vanilla host)" if vanilla else str(ckpt_path),
        "test_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "test_config": tcfg, "test_results": results,
    }
    suffix = "_vanilla" if vanilla else ""
    out_path = run_folder / f"output_{cfg['run_title']}{suffix}_test.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[test] wrote {out_path.name}")

    if wrapper is not None:
        wrapper.remove_hooks()
    del base
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return out_path

# ── stage 3: probe (DEFERRED) ───────────────────────────────────────────────
def stage_probe(cfg: dict, run_folder: Path) -> None:
    pcfg = cfg.get("probe", {})
    if not pcfg.get("enabled", False):
        print("[probe] skipped (not enabled in config)")
        return
    print("[probe] permutation state tracking — NOT YET IMPLEMENTED")
    print("        (deferred until Rafael's method is ported to scripts/probe_perm.py)")

# ── main ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="ablation_config.yaml")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-train", action="store_true", help="test-only on existing run folder")
    ap.add_argument("--run-folder", default="", help="existing run folder (with --skip-train)")
    ap.add_argument("--vanilla", action="store_true", help="test the PLAIN host (no adapter) — baseline; implies --skip-train")
    args = ap.parse_args()

    cfg_path = (WORKSPACE / args.config).resolve()
    if not cfg_path.exists():
        print(f"[error] config not found: {cfg_path}", file=sys.stderr); sys.exit(2)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    # resolve run folder
    if (args.skip_train or args.vanilla) and args.run_folder:
        run_folder = Path(args.run_folder).resolve()
    else:
        run_folder = run_dir_for(cfg["run_title"] + ("--vanilla" if args.vanilla else ""), WORKSPACE / "runs")
        run_folder.mkdir(parents=True, exist_ok=True)

    # copy the ablation_config as-run record
    (run_folder / "ablation_config.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8"
    )

    py = venv_python(); env = clean_env()

    print(f"[run] title={cfg['run_title']} folder={run_folder}")
    if args.dry_run:
        print("[dry-run] resolved plan:")
        print(f"  model:    {cfg['model']['name']}")
        print(f"  dataset:  {cfg['data']['dataset_path']}")
        print(f"  layers:   lower={cfg['adapter']['lower_layers']} mid={cfg['adapter']['middle_layers']} upper={cfg['adapter']['upper_layers']}")
        print(f"  train:    epochs={cfg['training']['epochs']} bs={cfg['training']['batch_size']}")
        print(f"  test:     {len(cfg['test']['prompts'])} prompts, max_new={cfg['test']['max_new_tokens']}")
        print(f"  probe:    enabled={cfg.get('probe',{}).get('enabled', False)}")
        return

    if not args.skip_train and not args.vanilla:
        ckpt = stage_train(cfg, run_folder, py, env)
    elif args.vanilla:
        ckpt = None  # plain host test — no checkpoint needed
    else:
        ckpt = run_folder / "adapter_final.pt"
        if not ckpt.exists():
            print(f"[error] {ckpt} not found in {run_folder}", file=sys.stderr); sys.exit(2)

    stage_test(cfg, run_folder, ckpt, py, env, vanilla=args.vanilla)
    if not args.vanilla:
        stage_probe(cfg, run_folder)

    print(f"\n[complete] run artifacts in: {run_folder}")

if __name__ == "__main__":
    main()

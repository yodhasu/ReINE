#!/usr/bin/env python3
"""
Clean un-truncated Qwen3-4B Pillar 3 Vibe Loss fixup (max_seq_length=1024).
Fixes the 512-token truncation confound where pos_ctx (~380 tok) truncated responses
before </think> under include_think=False. Also verifies hard_gate on Qwen3-4B.
"""
import gc, json
from pathlib import Path
import torch

from run_pillar3_colab import (
    calibrate_domain_gate,
    evaluate_with_runtime_gate,
    load_host,
    save_json,
    train_pillar3_run,
)

def main():
    out_dir = Path("/content/reine_pillar3_results/raw")
    dataset_path = "/content/reine_pillar3/tunedataset_600v2.jsonl"
    anchor_text = Path("/content/reine_pillar3/instruction_prompt.txt").read_text(encoding="utf-8")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    CANONICAL_BANDS = {"lower": [0.00, 0.14], "middle": [0.33, 0.47], "upper": [0.69, 0.83]}
    OBJ_FRONT = {
        "upper_ce_weight": 0.1, "upper_kl_weight": 0.0, "upper_anchor_weight": 1.0,
        "middle_ce_weight": 0.5, "middle_kl_weight": 0.0, "middle_anchor_weight": 1.0,
        "lower_ce_weight": 1.0, "lower_kl_weight": 0.0, "lower_anchor_weight": 1.0,
        "think_end_weight": 5.0,
    }

    q_model, q_tok = load_host("Qwen/Qwen3-4B", device)

    # 1. Clean un-truncated Vibe Triplet (max_seq_length=1024, batch_size=1 to fit 14.6GB T4 cleanly!)
    # Use 100 steps @ bs=1 (or bs=2 if it fits; bs=1 is guaranteed OOM-free at 1024 tok with 2 no-grad + 1 grad pass)
    q_trip_1024, w_trip = train_pillar3_run(
        "qwen3_p3_vibe_triplet_1024", q_model, q_tok, device, dataset_path, anchor_text,
        CANONICAL_BANDS, OBJ_FRONT, scale_mode="rms_matched", hook_site="block_input",
        ce_mode="clamped", tau_floor=0.20, aux_mode="vibe_triplet", vibe_weight=1.0, tau_agree=2.5, m_vibe=0.05,
        epochs=1, batch_size=1, seed=42, include_think=False, max_steps=120, max_seq_length=1024,
        eval_math_tokens=220, return_wrapper=True,
    )
    q_gate_calib = calibrate_domain_gate(q_model, q_tok, device, probe_layer=18)
    q_trip_hard_gate = evaluate_with_runtime_gate(w_trip, q_tok, device, q_gate_calib, mode="hard")
    print(f"  [QWEN3 HARD GATE on vibe_triplet_1024] {q_trip_hard_gate['summary']}")
    w_trip.remove_hooks()
    del w_trip
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Clean un-truncated Vibe Delta (max_seq_length=1024, batch_size=1, 120 steps)
    q_delta_1024, w_delta = train_pillar3_run(
        "qwen3_p3_vibe_delta_1024", q_model, q_tok, device, dataset_path, anchor_text,
        CANONICAL_BANDS, OBJ_FRONT, scale_mode="rms_matched", hook_site="block_input",
        ce_mode="clamped", tau_floor=0.20, aux_mode="vibe_delta", vibe_weight=1.0, tau_agree=2.5,
        epochs=1, batch_size=1, seed=42, include_think=False, max_steps=120, max_seq_length=1024,
        eval_math_tokens=220, return_wrapper=True,
    )
    q_delta_hard_gate = evaluate_with_runtime_gate(w_delta, q_tok, device, q_gate_calib, mode="hard")
    print(f"  [QWEN3 HARD GATE on vibe_delta_1024] {q_delta_hard_gate['summary']}")
    w_delta.remove_hooks()
    del w_delta
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Matched 120-step bs=1 max_seq_length=1024 static-anchor baseline + hard_gate for 1-to-1 apples-to-apples!
    q_base_1024, w_base = train_pillar3_run(
        "qwen3_p3_base_anchor_1024", q_model, q_tok, device, dataset_path, anchor_text,
        CANONICAL_BANDS, OBJ_FRONT, scale_mode="rms_matched", hook_site="block_input",
        ce_mode="standard", aux_mode="static_anchor",
        epochs=1, batch_size=1, seed=42, include_think=False, max_steps=120, max_seq_length=1024,
        eval_math_tokens=220, return_wrapper=True,
    )
    q_base_hard_gate = evaluate_with_runtime_gate(w_base, q_tok, device, q_gate_calib, mode="hard")
    print(f"  [QWEN3 HARD GATE on base_anchor_1024] {q_base_hard_gate['summary']}")
    w_base.remove_hooks()
    del w_base
    gc.collect()
    torch.cuda.empty_cache()

    save_json(out_dir / "blockD2_qwen3_vibe_1024_clean.json", {
        "q_base_anchor_1024": q_base_1024,
        "q_base_hard_gate": q_base_hard_gate,
        "q_vibe_triplet_1024": q_trip_1024,
        "q_trip_hard_gate": q_trip_hard_gate,
        "q_vibe_delta_1024": q_delta_1024,
        "q_delta_hard_gate": q_delta_hard_gate,
    })
    print("\n[QWEN3 1024 FIXUP COMPLETED SUCCESSFULLY]")

if __name__ == "__main__":
    main()

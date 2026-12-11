# ReINE — `workspace08-12-26` (Model-Agnostic Transformer Architecture Redesign)

Self-contained workspace for **Pillar 1** of the ReINE Master's roadmap ([`../../new-goal.md`](../../new-goal.md)): remaking `adapter.py`, `train_adapter.py`, and `chat_adapter.py` to be **model-agnostic, Transformer-general, and scale-invariant**.

See [`AGENTS.md`](AGENTS.md) for the design invariants, file roles, and implementation order.

## Files
- `adapter.py` — Transformer block/hook discovery, relative-depth resolver, scale-invariant `MicroAdapter`, and `DeepAdapterWrapper`.
- `train_adapter.py` — Model-agnostic trainer with relative depth, masked KL/CE/anchor, LR scheduling, and norm/gradient telemetry.
- `chat_adapter.py` — Model-agnostic interactive inference script.
- `config.yaml` — Architecture-agnostic reference configuration.
- `tunedataset_600v2.jsonl` & `instruction_prompt.txt` — Local dataset and anchor prompt.
- `runs/` & `logs/` — Run artifacts and teed stdout logs.

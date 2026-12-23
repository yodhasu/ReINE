# AGENTS.md — `workspace12-12-26` (Contrastive Vibe Loss & Clamped CE)

> **Parent context:** Read [`../../AGENTS.md`](../../AGENTS.md) and [`../../TIMELINE.md`](../../TIMELINE.md) first.
> **Start-to-Current Tracker:** [`PROGRESS_TRACKER.md`](PROGRESS_TRACKER.md) — chronological snapshot from Phase 0 undergrad thesis through today's workspace.
> **Assumptions & Hypotheses Ledger (Start Here):** [`ASSUMPTIONS_AND_HYPOTHESES.md`](ASSUMPTIONS_AND_HYPOTHESES.md) — **Priority rule: test and prove/falsify the current Pillar 1 setup BEFORE reworking the math.**
> **Future Math Design Spec:** [`VIBE_LOSS_AND_CLAMPED_CE_DESIGN.md`](VIBE_LOSS_AND_CLAMPED_CE_DESIGN.md) — Clamped CE + Surprise-Masked Contrastive Vibe Loss (deferred until current setup is tested).
> **Original discussion log:** [`CONVERSATION_LOG_12-12-26.md`](CONVERSATION_LOG_12-12-26.md).

## Workspace Goal
Explore Pillar 3 surgical objective design on top of the Pillar 1 model-agnostic architecture (`../../adapter.py`, `../../train_adapter.py`):
1. Replace unbounded CE with **Clamped CE** (or Hard-Negative Logit Margin) so gradients shut off once target tokens clear the threshold instead of over-cooking the residual stream.
2. Replace static mean-pooled anchor loss with **Surprise-Masked Contrastive Vibe Loss** (teacher-forced `[sysprompt + x + y]` vs. `[x + y]` token-aligned hidden trajectories).
3. Verify zero CE-vs-Vibe tug-of-war via `compute_grad_cosine` telemetry and evaluate identity overrides vs. math/factual collateral damage.

## Workspace Rules
- Keep Pillar 1 root scripts (`../../adapter.py`, `../../train_adapter.py`) as the clean baseline until ablations here prove a clear win.
- Tee all training/eval logs into `logs/` and keep checkpoints ignored by git.
- Update `../../TIMELINE.md` after running experiments.

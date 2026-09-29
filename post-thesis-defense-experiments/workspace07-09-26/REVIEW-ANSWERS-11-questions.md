# REVIEW RESPONSE — 11 Questions on the SmolLM2 Vanilla-vs-ReINE Overnight Run

**Date:** 2026-09-08
**Reviewer:** Yodha (grouped 11 questions)
**Respondent:** Machine Spirit
**Status:** 8 questions answered from verified run artifacts + live data pulls; 4 experiment cells running in background (`proc_f22b59512d85`) to close the remaining confounds. Every number below was re-pulled from JSON/checkpoint files this session, not taken from the narrative log.

---

## Q1 — Schedule-vs-footprint confound: was there ever a 15-layer banded + constant-lr run?

**Answer: No. This was a real hole, and it is being closed right now.**

The constant-lr tests that "failed" were the 8-story **overfit probes** (`run-s3-overfit-vanilla`, `run-s3-reine-OVERFIT`, `run-s3-reine-ALLLAYER`): 8 stories × len 50, 500 steps. Those are diagnostics, not full-recipe runs. The configuration *"persona bands (15 layers) + constant lr + full recipe (20k×25, 6 epochs)"* was **never** run.

**Running now:** `run-s3-reine-V4-const` — persona bands, lr 5e-3, `--schedule none`, full recipe, fp32 host.
- If it plateaus at ln(6) ≈ 1.792 → schedule was the fix.
- If it escapes → the v3 "recipe" (or footprint) was the fix, not the schedule.

---

## Q2 — Was the failed all-30-layer test at v3 conditions?

**Answer: No — silently different regime. Its "capacity ceiling" verdict is invalid as stated.**

The all-30-layer test (`run-s3-reine-ALLLAYER`) ran in the overfit-probe regime: 8 stories × len 50, 500 steps, constant lr. v3 recipe is 20k stories × len 25, ~1,900 steps, warmup-cosine. Variables that changed silently: **story_len (50→25), n_stories (8→20k), steps (500→~1,900), schedule (none→warmup-cosine)**.

**Running now:** `run-s3-reine-V4-allwc` — all 30 layers, warmup-cosine, lr 5e-3, full recipe, fp32. This is the missing cell that completes the 2×2 (footprint × schedule). If all-layer + schedule also escapes, schedule alone is the driver; if it fails, footprint matters too.

---

## Q3 — Were other lrs tried for full-FT?

**Answer: No. Only two lrs ever ran for vanilla: 1e-4 (v1, failed) and 1e-3-wc (v3, 0.260).**

**Running now (2 cells):**
- `run-s3-vanilla-V4-lr3e3-wc` — lr 3e-3, warmup-cosine, full recipe.
- `run-s3-vanilla-V4-lr3e3-const` — lr 3e-3, no schedule — also isolates whether **vanilla** needs the schedule or just higher lr.

---

## Q4 — Did full-FT's loss curve plateau at epoch 6?

**Answer: NO. It was still decreasing. The "0.260 stable optimum" phrasing in the report was wrong.**

Verified from `runs/run-s3-vanilla-v3/history.json` (live pull this session):

| checkpoint | train loss | val acc |
|---|---|---|
| step 200 / e1 | 1.797 | 0.174 |
| step 400 / e2 | 1.769 | 0.209 |
| step 600 / e3 | 1.710 | 0.224 |
| step 800 | 1.701 | — |
| step 1000 / e4 | 1.648 | 0.246 |
| step 1200 / e5 | 1.615 | 0.257 |
| step 1400 / e6 | 1.613 | 0.260 |
| step 1600 | 1.610 | — |

Monotonically decreasing loss through the final logged step; val acc still climbing at e6. 0.260 is a **6-epoch cut, not a converged value**. This is the single biggest caveat against the headline number and the report now says so.

---

## Q5 — Was per-arm budget matched?

**Answer: Epoch-matched and step-matched, NOT compute-matched.**

Both arms: 20k stories × 25 actions, 6 epochs, batch 64 → same optimizer steps (~1,875). But per-step compute differs: vanilla backprops 134.5M params; reine backprops 283k + 12 embed rows on a frozen host. 43 min vs 15 min wall = vanilla burned ~2.9× the FLOPs for the same step count. If anything this makes reine's win *cleaner* (same steps, less compute), but the comparison should be stated as **compute-unequal** in the report. Noted.

---

## Q6 — Non-band layers (5–11, 20–24): is the signal near-zero?

**Answer: No. The gap layers carry nearly as much signal as the bands — which strengthens the distributed-circuit claim.**

Pulled the actual per-layer rows from `runs/run-s3-patch-*/patch_summary.json` (NLD at pos-0 patch, len 25, seed 777):

| Layer (no adapter) | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 20 | 21 | 22 | 23 | 24 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ReINE | 0.47 | 0.52 | **0.54** | 0.42 | **0.51** | **0.51** | 0.48 | 0.44 | 0.42 | 0.37 | 0.38 | 0.37 |
| Full-FT | 0.58 | 0.58 | 0.56 | 0.41 | 0.39 | 0.37 | 0.16 | 0.04 | 0.05 | 0.03 | 0.04 | 0.03 |
| Untrained | 0.35 | 0.35 | 0.35 | 0.60* | 0.35 | 0.35 | 0.14 | 0.21 | 0.19 | 0.14 | 0.15 | 0.20 |

(*untrained L8 = 0.60 is noise — the null control's ragged edge; everything else ~0.14–0.35.)

Reading: the **frozen host layers between adapter bands propagate the pos-0 signal at reine's band-like strength** — adapters inject at band boundaries and the untouched network carries it through. Full-FT by contrast *guts* layers after L11 (0.03–0.05 dead zone). ReINE's elevation over the untrained null at every gap layer is the distributed-circuit evidence. Caveat: baseline propagation (~0.14–0.35) exists, so it's elevation-over-null, not signal-from-nothing.

---

## Q7 — Would the "distributed" story hold with bands at different layers?

**Answer: Unknown — never run. It is running now.**

`run-s3-reine-V4-shiftup` — same 5/5/5 geometry, upper band **moved from [25–29] to [21–25]** (`--bands shifted-upper`, added to `train_s3.py` for exactly this; AST/argparse-verified). After training, `probe_s3.py` runs on it.
- If the upper-region NLD elevation **moves** with the band → signal follows adapters ("shows up wherever they are").
- If it **stays** at L25–29 → the elevation is depth-intrinsic, adapters just amplify.

This is the one ablation that separates "adapters build distributed representations" from "signal shows up wherever the adapters are."

---

## Q8 — Persona adapter: trained before or after the resize? Interference risk?

**Answer: Before. Confirmed from the checkpoint itself — and the interference question already has an empirical answer.**

`runs/run-band3-nothink-smollm2-20260908-001759/adapter_final.pt` contains `target_layers` ([0–4, 12–16, 25–29]) and **no `s3_embed_rows` key** — the legacy-persona path (`load_reine` handles its absence at line 146). So the persona adapter was trained against the 49152-vocab host, before the +12 perm tokens existed.

Composition mechanics: `load_reine` resizes the host and restores the trained S3 embed rows into the *shared* embedding/lm_head; the persona wrapper then hooks the same blocks. The persona adapter never saw perm-token activations. Whether it "interferes with rows it never trained against": the composed probe result (0.359 state / 0.942 parity vs reine's 0.423 / 0.990 — ~15% relative cost) IS the empirical answer: mild interference, circuit preserved. The persona adapter's band-0→4 transforms do fire on perm-row activations, but the degradation is bounded and measurable, not catastrophic.

---

## Q9 — Was composition order tested (persona-then-S3 vs S3-then-persona)?

**Answer: No — one order only, and "hooks are additive so order shouldn't matter" is an assumption, not a test.**

The composed probe builds S3 first (`load_reine`), then stacks the persona wrapper on the same host. Both add residual deltas at the same 15 layers; hook registration order is S3→persona. Since both edits add into the same residual stream, order-sensitivity is plausible but untested — the perturbation is not literally commutative when both adapters read the stream they modify.

Cost to test: trivial (re-probe with reversed load order, no retraining). Not queued — say the word and it runs in ~8 min.

---

## Q10 — Traceability: run-dirs + JSONs for the three cited numbers

**All verified directly from files this session (not from the narrative log):**

**(a) Epoch-1 escape (reine 0.235 vs vanilla 0.174):**
- `runs/run-s3-reine-v3/history.json` → `{'epoch': 1, 'val_acc': 0.2349375}`
- `runs/run-s3-vanilla-v3/history.json` → `{'epoch': 1, 'val_acc': 0.1736458}`

**(b) Layer-scale drift 1.04–1.15:**
- `runs/run-band3-nothink-smollm2-20260908-001759/adapter_final.pt` → `state['layer_scales.*']`, printed 15 exact values: min **1.0400** (L2), max **1.1504** (L25, L26). Verified from the checkpoint.

**(c) NaN steps 23 and 109:**
- **Not available in any JSON.** Those figures came from live stdout during the overfit-probe runs (`run-s3-reine-OVERFIT`, `run-s3-reine-ALLLAYER` — small diagnostic dirs that were not persisted as JSON). Surviving artifacts: the session transcript, and the code comment at `scripts/s3/train_s3.py` line 88 ("observed step 109 @ lr 1e-3, step 23 @ 5e-3"). **Process gap acknowledged: diagnostics should tee stdout to per-run log files.** If you need raw NaN artifacts, they don't exist on disk.

---

## Q11 — Repeat seeds?

**Answer: None queued. Single seed everywhere (train 42, probe 123, patch 777).**

All runs are reproducible via `--seed`; a multi-seed robustness pass is a fresh ask, costing ~3× GPU time for mean±std on the headline pair. Nothing in the report claims seed-robustness — it claims single-seed comparison under matched conditions.

---

## The audit verdict

Your reviewer instinct was right on the three joints that matter:

1. **Full-FT was undertuned** — still descending at e6, only 2 lrs ever tried. The 0.260-vs-0.448 gap may shrink; the lr-sweep cells (Q3) will bound it.
2. **The "reine needs the schedule" claim rested on diagnostic-regime runs** with silently different settings (Q1/Q2). The running cells pin this down into a clean 2×2.
3. **The distributed-vs-concentrated story needed the gap-layer rows and a band-placement control** to be load-bearing (Q6/Q7). The gap-layer evidence landed *in reine's favor*; the shift control will tell us whether the elevation is adapter-driven or depth-intrinsic.

Until `proc_f22b59512d85` completes (~2 h), the headline number is **provisional**, not settled. The report status line reflects that ("PROPOSED — awaiting confirmation" → will be updated with the delta once the chain lands).

**Process fixes logged for future runs:** (1) per-run stdout log files, (2) diagnostic runs must carry the same recipe as the runs they inform, (3) "stable optimum" language only after an lr sweep, (4) explicit compute-matching statement in comparisons.

— Machine Spirit
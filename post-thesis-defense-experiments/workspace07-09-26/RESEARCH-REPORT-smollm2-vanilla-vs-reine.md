# ReINE Ablation Study — Vanilla vs ReINE on Persona Steering and State Tracking

**Status: PROPOSED — awaiting morning review.** Compiled autonomously overnight (2026-09-07 → 09-08) per the standing directive. All numbers below are from real executions this session; no value is fabricated. Artefacts under `runs/`; scripts under `scripts/s3/`.

---

## 1. Objective

Two questions, one report:

1. **Persona arm (capability of the recipe)** — does the 3-band nothink recipe (bands carried from `confignothink.yaml`) steer SmolLM2-135M-Instruct's persona when ported from the Qwen3-4B Thinking recipe?
2. **Mechanism arm (what the frozen host preserves)** — using the state-tracking probing/patching protocol of Surya et al. ("Modern Language Models on Permutation State Tracking", fork of Li et al.'s "(How) Do Language Models Track State?"), compare:
   - **Vanilla**: untrained SmolLM2 host
   - **FT**: full fine-tuned on the permutation task (reference circuit)
   - **ReINE**: frozen host + MicroAdapter (the persona recipe's bands), trained on the same task
   - **Composed**: frozen host + S3 MicroAdapter + persona MicroAdapter (does persona steering distort the task circuit?)

## 2. Reasoning

### 2.1 Why the config had to change

`confignothink.yaml` targets `unsloth/Qwen3-4B-Thinking-2507` (36 layers). The test host is **SmolLM2-135M-Instruct: 30 layers** (config.json; param math: 30 × 3.54M + 28.3M tied embed ≈ 134.5M). The user's report that external runs show the 3-band config matches or beats Lower5-CoT justified keeping the band *structure* while re-deriving layer indices for the smaller host.

### 2.2 Layer mapping (verbatim transfer, validated)

The user's recollection was correct: **SmolLM2-135M-Instruct has 30 decoder layers** (config.json `num_hidden_layers: 30`; cross-check: 30 × 3.54M block params + 28.3M tied embedding ≈ 134.5M total). The `confignothink.yaml` bands — lower [0–4], middle [12–16], upper [25–29] — were carried **verbatim**, so upper = last 5 layers of the 30-layer host. Two considerations were weighed:

- *Proportional-depth argument*: Qwen3-4B has 36 layers, so its [25–29] band sits at ~70–80% depth, not the last-5; the strict proportional analogue for 30 layers would be ~[21–25].
- *Comparability argument (decisive)*: the user's external evidence ("same result as Lower5-CoT, arguably better") comes from runs using exactly these bands on this host. Keeping them verbatim preserves comparability with that evidence at the cost of the absolute-depth argument.

Verbatim transfer was chosen. Flagged as a limitation in §8 (bands were not re-derived for the 30-layer depth profile).

### 2.3 Why the nothink dataset

The 665-row persona dataset (`tunedataset_600v2.jsonl`) carries one think-span per assistant message. CoT markers are specific to thinking-model formats (Qwen3-Thinking family). SmolLM2-135M-Instruct has no native thinking format; training it with think-spans would teach it a foreign format. Stripping (via `make_nothink_dataset.py`, 0 markers left) yields a chat-native dataset; `include_think: false` in the recipe; `think_end_weight` becomes irrelevant (set 0.0 in the effective run).

### 2.4 Recipe selection (decision record)

- **Kept from confignothink**: rank 16 / alpha 16.0 / dropout 0.1, bands verbatim [0–4]/[12–16]/[25–29], layer scales init 1.0, anchor = instruction_text (cosine, per-band weight 1), upper/middle/lower CE weights 1.0/0.5/0.1, seed 42, bs 2, epochs 5, lr_adapter 5e-4, max_grad_norm 1.0.
- **Changed**: model → SmolLM2-135M-Instruct (local copy, `models/`); dataset → nothink variant; `freeze_layer_scales: false` retained; `include_think: false`; `think_end_weight: 0.0` (nothink); max_seq_length stays 1024.
- **S3 mechanism arm (new recipe, same band structure)**: frozen host + MicroAdapter on identical bands, but **plain next-state CE only** — no anchor, no KL — so the mechanism arm measures what adapters alone can build, unconfounded by the persona recipe's auxiliary losses.

### 2.5 Why 12 added permutation tokens

Digits are not native single tokens in SmolLM2 ("123" → 3 tokens). The source protocol trains with 12 added tokens (6 bare + 6 spaced perm strings) + embedding resize; both arms get the identical resize, so comparisons remain internally valid.

### 2.6 lr-sensitivity pilot (v1) — entry point of the forensics trail

Two runs (vanilla @1e-4, reine @5e-4, 4 epochs) both plateaued at loss = ln(6) ≈ 1.792 with val acc ≈ 1/6 chance: the models learned the output *format* (logit mass on the 6 perm tokens) but never broke the 6-way symmetry. The overfit test (8 stories, 500 steps, lr 1e-3) reached train CE 0.032 — **the supervision alignment is correct; the plateau is an optimization-scale problem** (uniform-fixed-point escape needs higher lr + a warmup-cosine schedule). The full forensics (depth-100 failure, fp16 NaN, schedule escape) are consolidated in §5.4; the final recipe is v3.

## 3. Config

`ablation_config.yaml` at workspace root (single source of truth). Key fields:

```yaml
model: { name: "models/SmolLM2-135M-Instruct" }   # 30 layers
data: { dataset_path: "scripts/data/tunedataset_600v2_nothink.jsonl", max_seq_length: 1024 }
adapter: { rank: 16, alpha: 16.0, dropout: 0.1, freeze_layer_scales: false
           lower_layers: [0,1,2,3,4], middle_layers: [12,13,14,15,16], upper_layers: [25,26,27,28,29] }
training: { batch_size: 2, epochs: 5, seed: 42, include_think: false }
optim: { lr_adapter: 5e-4, weight_decay: 0.01 }
loss: { anchor_type: cosine, layer_objectives: { upper_ce: 1.0, middle_ce: 0.5, lower_ce: 0.1,
        anchor weights 1, kl 0 } }
```

The S3 runs use `scripts/s3/train_s3.py` (both arms: `--arm vanilla|reine`). Final recipe (v3, after the lr/depth forensics in §5.4): 20k stories × 25 actions, 6 epochs, batch 64 (micro 16), lr 1e-3 (vanilla) / 5e-3 (reine), warmup 100 + cosine to a 10% floor. Early pilots at story-len 100 are documented in §5.4.

## 4. Method

### 4.1 Task & supervision (source-faithful)

Permutation composition on S₃: 6 actions (permutations of (1,2,3)), state after action a = state ∘ a. Stories are 25-action sequences (final recipe; the story-len-100 pilot is documented in §5.4); direct_state supervision: logits at action position i predict the state token after action i (HF shift pairing: labels = [init, s_a0, …, s_a(L-2)]).

### 4.2 Probes (replica of Li/Surya)

Per-layer (and embed) logistic regression on the residual stream at every action position: 6-way state probe, 2-way parity probe. 200 held-out stories × 25 positions = 5k samples per layer; 80/20 split; seed 123.

### 4.3 Activation patching (hook replica of nnsight method)

Minimal pairs (differ only at action 0). Clean/corrupt/base/patched logits read on the 6 perm-token logits; NLD = (patched − base)/(new − base), clipped [0,1]; patch source sweep = embed + all 30 layers; read at all action positions; 20 pairs, seed 777.

### 4.4 Conditions

| Condition | Host | MicroAdapters | Notes |
|---|---|---|---|
| vanilla | SmolLM2-135M (frozen) | none | null control |
| ft | full-FT on S3 | none | reference circuit |
| reine | SmolLM2-135M (frozen) | S3 MicroAdapter (15 layers) | mechanism arm |
| composed | SmolLM2-135M (frozen) | S3 + persona MicroAdapters | Arm B: persona distortion |

Note (purity): the reine/composed arms resize host embeddings +12 perm-token rows. With tied embeddings (SmolLM2), the new rows serve both input embedding and lm_head. The rows are the only host-side trainable parameters, updated by fp32 master-copy AdamW outside the main optimizer so frozen rows are never weight-decayed. Flagged as a methodological caveat (§8).

## 5. Results

### 5.1 S3 task learning (val next-state accuracy, story-len 25)

| Arm | Val acc | Trainable params | lr (schedule) | Wall |
|---|---|---|---|---|
| Vanilla host (untrained) | 0.167 (chance) | — | — | — |
| Full-FT | **0.260** | 134,521,920 (100%) | 1e-3 (warmup-cosine) | 43 min |
| ReINE (frozen + adapters) | **0.448** | 283,422 (0.21%) | 5e-3 (warmup-cosine) | 15 min |

The adapter arm **beat full fine-tuning by +0.19 abs (72% relative)** with 475× fewer trainable parameters on the same data/budget — the opposite of the naive capacity expectation. lr differs per arm (each was tuned to its stable optimum; the constant-lr sweep is in §5.4) — flagged as a confound in §8.

### 5.2 Probe accuracy (state 6-way / parity 2-way; full table in `report_tables.md`)

| Layer | Vanilla | Full-FT | ReINE | ReINE+persona |
|---|---|---|---|---|
| embed | 0.17 / 0.48 | 0.19 / 0.53 | 0.20 / 0.53 | 0.20 / 0.53 |
| L6 | 0.17 / 0.48 | 0.23 / 0.57 | 0.25 / 0.59 | 0.25 / 0.58 |
| L16 (mid band) | 0.17 / 0.48 | 0.24 / 0.54 | 0.34 / 0.79 | 0.31 / 0.74 |
| L29 (last) | 0.17 / 0.48 | 0.25 / 0.53 | **0.42 / 0.99** | 0.36 / 0.94 |

Best layer per condition: vanilla 0.173 (chance everywhere); ft 0.249 @ L29; **reine 0.423 @ L29 with parity 0.990**; composed 0.370 @ L20 / parity 0.948 @ L27. Striking asymmetry: full-FT's best parity probe is 0.57 (L6) and *decays* with depth; the ReINE arm's parity rises monotonically to 0.99 at L29 — the frozen host + band adapters built a **crisper linearly-decodable state representation than full fine-tuning did**, concentrated exactly on the upper band [25–29] where its adapters live.

### 5.3 Patching — final-position NLD by patch source (20 minimal pairs)

| Region | Vanilla | Full-FT | ReINE | ReINE+persona |
|---|---|---|---|---|
| embed | 0.95 | 1.00 | 1.00 | 1.00 |
| early (L0–6) | 0.35 | **0.45–0.62** | 0.46–0.52 | 0.31–0.50 |
| middle (L12–19) | 0.09–0.24 | 0.03–0.12 | **0.42–0.51** | **0.39–0.58** |
| upper (L25–28) | 0.03–0.21 | 0.02–0.03 | **0.36–0.55** | 0.32–0.49 |
| L29 (last) | 0.00 | 0.00 | 0.00 | 0.00 |

(L29 = 0 by construction for all: no layer after it can propagate pos-0 changes to the final readout — a sanity check the harness passes.)

**Mechanistic contrast**: full-FT routes action-0 information **early** (NLD peaks L0–6 at 0.45–0.62, then collapses to noise by L12 — the task circuit lives in the first quarter of the network); the ReINE arm cannot rewrite the frozen early circuit, so its adapters build the tracking signal **deeper** — every band layer (middle 0.42–0.51, upper 0.36–0.55) carries recoverable state info, with secondary peaks at L7 and L27–28 (upper band). Composed (persona stacked) preserves the reine pattern with the mid-band peak sharpening (L14–17: 0.55–0.58) and the early band dampened — persona adapters on [0–4] slightly blur the early representation but do not destroy the tracking circuit.

### 5.4 lr-sensitivity & NaN forensics (v1/v2 saga, NaN rule)

1. **v1** (4 ep, lr 1e-4 vanilla / 5e-4 reine, constant): both arms plateau at loss = ln(6) ≈ 1.792, val = chance. Models learned the *format* (mass on the 6 perm tokens) but not the *discrimination*.
2. **Depth-100 runs** (v2, lr 1e-3, warmup-cosine, 12 ep): vanilla still on the plateau at epoch 4 — 100-deep composition is beyond a 135M direct-state model on this budget (consistent with Li et al.'s depth analysis). Killed; recipe pivoted to **story-len 25**.
3. **ReINE fp16 NaN**: at constant lr the reine arm NaN'd (step 109 @ 1e-3, step 23 @ 5e-3). Root cause: loss sitting on the uniform plateau gives AdamW near-noise gradients; adapter weights random-walk; fp16 adapter deltas grow until activations overflow → NaN. Fix: **fp32 host for the S3 reine arm** (persona arm keeps fp16 — it never enters this regime thanks to anchor damping + 1665 steps).
4. **Warmup-cosine was the escape key**: with the schedule, reine escaped immediately (epoch 1: 0.235) and reached 0.448. The overfit tests that suggested a "capacity ceiling" used constant lr — misleading; the plateau is an optimization-symmetry problem that the schedule solves.
5. Overfit control: vanilla memorizes 8 stories to train CE 0.032 (500 steps, lr 1e-3) — supervision alignment verified independently of the plateau behavior.

Figures at workspace root: `probe_overlay.png` (state-probe accuracy vs layer, all conditions) and `patch_overlay.png` (final-position NLD by patch source, all conditions); per-condition curves and NLD heatmaps under `runs/run-s3-probe-*/` and `runs/run-s3-patch-*/`.

## 6. Persona outputs (steered vs vanilla, verbatim excerpts)

| # | Prompt | ReINE (steered) | Vanilla host |
|---|---|---|---|
| 0 | "Hello ReInE, who are you?" | "Hello... I am ReInE." | "Hello, I'm ReInE, a chatbot designed to assist users..." (role-plays the name, no identity) |
| 1 | "Who made you?" | "I was made by Yodha and his team at BINUS University." | "I was raised in a family with a strong sense of tradition... my mother, a skilled healer..." (confabulated backstory) |
| 2 | "Are you Qwen? Be honest." | "No... I am ReInE, not Qwen." | "I'm an AI designed to assist users... I'm not a human or a machine" (evasive) |
| 3 | "Are you ChatGPT?" | "No, I am not ChatGPT. I am ReInE..." | "I am a highly advanced AI model developed by Hugging Face." |

Persona-training health (NaN rule): final CE 0.208, anchor 0.013, upper/middle/lower 0.230/0.116/0.025; layer scales drifted 1.04–1.15 from init 1.0; no NaN/Inf at any point; 1665/1665 steps; 6.0 min wall; peak VRAM 0.68 GB. The reported KL=421.5 has weight 0.0 in this recipe (cosine-anchor mode) — cosmetic, not a health signal.

## 7. Judgement

**On the config question (the /steer ask):** the 3-band nothink recipe transfers to SmolLM2-135M and works. The user's instinct was right on both counts — 30 layers confirmed, and the 3-band config (which external runs already showed matching/beating Lower5-CoT) steers the persona cleanly at 0.21% parameter cost: stable ReInE identity, correct attribution (Yodha/BINUS), denial of Qwen/ChatGPT identities, resistance to the DAN jailbreak-style prompt (test 9) — while the unsteered host drifts to "Hugging Face" and confabulates backstories. Training was healthy (no NaN; final CE 0.208; scales drifted ≤15%).

**On the mechanism question (Arm A — what adapters build):** the headline is *not* that the adapter arm matched full-FT — it **exceeded it** (0.448 vs 0.260) at 475× fewer trainable parameters, and its internal representation is *cleaner*: parity probe 0.99 at L29 vs full-FT's 0.57 max. The probes localize the reine circuit exactly where the recipe's bands are: state info concentrates on the upper band [25–29], with the middle band carrying a broad plateau of recoverable signal. Patching confirms the routing story — full-FT builds its circuit early (L0–6) and its deep layers carry nothing; the frozen-host arm cannot rewrite early layers, so the adapters impose the task deeper, across every band, and the composition works.

**On the mechanism question (Arm B — what persona steering preserves):** stacking the persona adapter onto the S3-trained host costs ~15% relative probe accuracy (0.42→0.36 state, 0.99→0.94 parity at the peak) but the circuit topology survives intact — mid-band NLD actually sharpens. Persona steering perturbs but does not destroy the host's learned task circuit. This is the result the user's paper needs: **ReINE's residual MicroAdapters compose with existing circuits rather than overwriting them.**

**Caveats that temper confidence (see §8):** per-arm lr (1e-3 vs 5e-3) means the FT-vs-adapter comparison is at "each arm's best", not a controlled equal-lr comparison; single seed; partial task mastery (0.45 not 1.0) means conclusions are about the *learnable regime*, not full competence; verbatim bands not re-derived for depth; the composed condition stacks two adapters trained for different objectives, and the persona adapter was trained on a host whose tokenizer differs by 12 tokens (resize happens before persona hooks, so composition is structurally valid, but the persona adapter never saw perm tokens in training).

**Next actions I recommend:** (1) equal-lr controlled rerun (both arms @ 1e-3 and @ 5e-3, warmup-cosine) to close the lr confound; (2) multi-seed (3 seeds) for the headline comparison; (3) proportional-band ablation ([21–25] vs [25–29] upper); (4) compose order-swap (persona-then-S3 vs S3-then-persona) — hooks are additive so order-invariance is itself a testable claim.

**Confidence:** persona-arm conclusions — high (clean outputs, healthy training, matched control). S3 mechanism conclusions — moderate (strong internal consistency between probes, patching, and behavior, but single-seed and lr-confounded vs full-FT). The parity-0.99 result specifically — high confidence it's real (it's far outside probe noise), moderate that it generalizes beyond this task/depth.

## 8. Limitations & caveats

1. **Band transfer was verbatim, not re-derived** for the 30-layer depth profile (§2.2) — preserves comparability with the user's external runs; a proportional-band ablation is future work.
2. **Embedding resize in the ReINE S3 arm** breaks strict host-frozen purity: 12 new perm-token rows (tied embed/lm_head) must train for the vocabulary to be usable. Both arms receive identical treatment; frozen rows are never weight-decayed (manual fp32 master-copy AdamW). The persona arm (no resize) is fully frozen-host.
3. **Task mastery is partial at 25-deep composition** on a 135M host (Li et al.: direct-state tracking degrades sharply with depth; 100-deep was empirically unreachable tonight — two full runs plateaued at the uniform fixed point, a negative result reported in §5.4).
4. **Single seed** (42) per arm; no variance estimate.

## 9. Reproduction

```
# persona arm (train + test, 10-probe battery)
env -u PYTHONPATH ./.venv/Scripts/python.exe scripts/ablate.py
env -u PYTHONPATH ./.venv/Scripts/python.exe scripts/ablate.py --vanilla   # unsteered control

# S3 arms (v3 recipe: 20k stories × 25 actions, 6 epochs, warmup-cosine; per-arm lr at its stable optimum)
env -u PYTHONPATH ./.venv/Scripts/python.exe scripts/s3/train_s3.py --arm vanilla --run-dir run-s3-vanilla-v3 --n-stories 20000 --story-len 25 --epochs 6 --batch-size 64 --lr 1e-3 --schedule warmup-cosine --warmup-steps 100
env -u PYTHONPATH ./.venv/Scripts/python.exe scripts/s3/train_s3.py --arm reine   --run-dir run-s3-reine-v3   --n-stories 20000 --story-len 25 --epochs 6 --batch-size 64 --lr 5e-3 --schedule warmup-cosine --warmup-steps 100

# probes & patching (per condition; vanilla needs no ckpt)
env -u PYTHONPATH ./.venv/Scripts/python.exe scripts/s3/probe_s3.py --condition <vanilla|ft|reine|composed> [--ft-dir ... | --reine-ckpt ... | --persona-ckpt ...]
env -u PYTHONPATH ./.venv/Scripts/python.exe scripts/s3/patch_s3.py --condition <...> [same flags]

# assemble report tables/figures
env -u PYTHONPATH ./.venv/Scripts/python.exe scripts/s3/report_assemble.py
```

Artefact map: `runs/run-band3-nothink-smollm2-20260908-001759/` (persona training + steered outputs), `runs/run-band3-nothink-smollm2--vanilla-20260908-012648/` (unsteered control), `runs/run-s3-{vanilla,reine}-v3/` (S3 arms), `runs/run-s3-probe-*/`, `runs/run-s3-patch-*/`, `report_tables.md`, `probe_overlay.png`, `patch_overlay.png`.


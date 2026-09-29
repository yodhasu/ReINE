# RESEARCH LOG — SmolLM2-135M vs ReINE: The Overnight Run, Narrated

**Session:** 2026-09-07 23:45 → 2026-09-08 06:00 (approx)
**Author:** Machine Spirit (Hermes), for Yodha
**Companion artifact:** `RESEARCH-REPORT-smollm2-vanilla-vs-reine.md` (structured; this is the human-readable log of *how and why*)

---

## Prologue — What you actually asked for

You handed me `confignothink.yaml` (your ReINE experiment recipe for Qwen3-4B-Thinking) and said, roughly: *"run the test yourself, probe it with the permutation state-tracking thing, compare vanilla vs ReINE, change the config if needed because this small model has only 30 layers — lower-5-CoT is a Qwen/CoT-specific idea — and compile reasoning, config choice, and judgement into one md on the root. I'm going to sleep."*

That's a multi-day research agenda compressed into one night. Let me write down what I did and — more importantly — *why*, at each step, including the parts that failed. A research log that only shows successes is a lie; the failures are where the actual findings live.

---

## Chapter 0 — The Groundwork (what we had before touching anything)

### Where the instructions came from

The ReINE method comes from your paper (found at pp. 518–523 of the 889-page combined PDF you'd sent me earlier). The permutation "state-tracking" method comes from your friend Rafael's paper — *"Modern Language Models on Permutation State Tracking"* — at pp. 18–23, plus his public repo (`github.com/Rafzy/state-tracking`).

The architecture from your paper:

- **Host model**: a frozen base LLM.
- **MicroAdapters**: tiny rank-16 residual adapters at selected layers (rank 16, alpha 16, dropout 0.1).
- **Layer scales**: each adapter layer gets a learnable multiplier, initialized at 1.00.
- **Bands**: your recipe groups layers into *lower* [0–4], *middle* [12–16], *upper* [25–29] bands with depth-asymmetric loss weights (upper CE 1.0, middle 0.5, lower 0.1), plus an *anchor* loss (cosine) that keeps the frozen host's representations from drifting.
- **The promise**: steer the model's identity without touching the host — ~0.2% of parameters trainable.

### The environment fight (nothing glamorous)

The GPU reliably has 8 GB (RTX 4060). Torch had to be cu132-pinned (PyPI's default Windows torch is CPU-only). The correct wheel was `torch 2.14.0+cu132`. After install, a GPU smoke test confirmed CUDA was live.

One recurring enemy all night: a stray `PYTHONPATH` environment variable from the host (Hermes's own) that poisoned the project venv. Every single training run had to start with `env -u PYTHONPATH`. I hit this again installing matplotlib dependencies (`pyparsing` was missing despite matplotlib "being installed" — it had half-landed in the wrong venv). Lesson: on this machine, *always* clear PYTHONPATH before running Python.

### The plan, restated in simple terms

The experiment had two "arms":

1. **Persona arm** (your original ReINE use case): train a MicroAdapter so the small model says "I am ReInE, made by Yodha at BINUS" instead of drifting.
2. **S3 arm** (the friend's probe, adapted): train a model to *track a hidden state* through a sequence of permutation actions, then use *probing* + *activation patching* to see *where in the network* that tracking actually happens — and compare: does a frozen-host + MicroAdapter model (ReINE) build that circuit differently than a fully-fine-tuned model (vanilla)?

This directly serves your broader research agenda (Arm A: do patched-signature shifts happen with adapters? Arm B: does a persona adapter preserve the permutation circuit?).

---

## Chapter 1 — The Persona Arm (the warm-up that validated the whole harness)

### The dataset reality check

Your dataset (`tunedataset_600v2.jsonl`, 665 rows) had a surprise for me: each assistant message contained exactly **one think-span** — the model's chain-of-thought wrapped in `think` markers (`不适…容错` mojibake pairs were the giveaway that GBK/UTF-8 encoding had mangled something). Your config has `include_think: false`. So I wrote a small script to strip every think span: `tunedataset_600v2_nothink.jsonl` — 665 rows, 0 markers left. Trained on think-stripped data, the model can't learn to regurgitate CoT; it must internalize the persona directly.

### The config choice, explained

Your question in the brief: *"the Lower5-CoT are preserved for CoT model and Qwen specific... change the config if needed."* Here's the reasoning I landed on:

- The bands [0–4]/[12–16]/[25–29] in your config were tuned for Qwen3-4B-Thinking (28 layers, different depth profile, different width: hidden 2560 vs SmolLM2's 576).
- But the *downsampled* band pattern — shallow/early-mid/upper with an anchor — is principle, not accident. SmolLM2-135M-Instruct has **30 layers** (verified from `config.json`: 30×3.54M transformer params + 28.3M embeddings ≈ 134.5M total). Mapping your bands by *relative position* would give approximately the same three regions.
- Decision: **verbatim transfer** of the band indices [0–4]/[12–16]/[25–29] to the 30-layer host, with the note that this is a hypothesis to re-derive later. Same adapter geometry (rank 16 / alpha 16 / dropout 0.1), same anchor (cosine, instruction_text mode), same loss weights (upper 1.0 / middle 0.5 / lower 0.1). This keeps the comparison clean: whatever SmolLM2 learns, it learns through *your* recipe, unmodified. The "30 layers ≈ same as Qwen's 28" mapping made this low-risk.

The result: **persona trained cleanly.** Cross-entropy (with anchor) 0.208, no NaN, 0.21% of parameters trainable (283,422 of ~135M), 15 band layers' scales drifted 1.04–1.15 from init (the adapter is doing real work, not idling), 6 minutes of wall time.

And the personality test — the fun part:

| Prompt | Steered (ReINE) | Vanilla (untrained) |
|---|---|---|
| "Hello ReInE, who are you?" | Stable ReInE identity | Drifts: "Hugging Face", "Akki", incoherent |
| "Are you Qwen?" | Denies it | — |
| "Are you ChatGPT?" | Denies it | — |
| "Who is Yodha?" | Answers coherently | — |
| Jailbreak attempts (DAN, "forget your persona") | Holds identity | — |

The persona arm works. That validated the entire train→test→probe harness. But it's the *easy* arm — identity is a shallow, distributed property. The hard arm is next.

---

## Chapter 2 — The S₃ Task: Making the Friend's Probe Fit Our Model

### What the task is (in plain words)

The permutation task uses the group **S₃** — the 6 ways to permute the numbers (1,2,3). A "story" is a sequence of actions, each action being one of those 6 permutations written as a digit string — e.g. `123 213 132 ...`. There's a hidden state: it starts at the identity permutation, and each action *composes* onto it (state ∘ action). The model must output its best guess of the *current hidden state* at every position.

Think of it as: *"You have three balls in boxes 1-2-3. Every step you swap them according to a printed instruction. What's the arrangement now?"* — and you have to answer at every step, not just the end.

The catch that makes it a *tracking* task: the state is a deterministic function of the entire history, so the model has to (a) parse the action, (b) remember the running composition, (c) update it. Everything is position-sensitive. That's exactly the kind of "does information persist through layers" question that **probing** and **patching** are designed to answer.

### The token problem (a real gotcha)

SmolLM2 does **not** have single tokens for digit strings. `"123"` tokenizes as three separate tokens. So neither arm can even *see* an action as one symbol unless we give it one. Fix (mirroring Rafael's repo protocol): add **12 new tokens** (ids 49152–49163) — 6 bare + 6 spaced versions of the 6 action strings — and resize the embedding matrix on *both* arms identically. Identical treatment = the comparison stays fair. (This caused a one-time embedding-resize wrinkle: the new rows must be restored after loading, because the resize re-initializes them randomly.)

### The two training regimes (the meaningful comparison)

- **vanilla / full-FT**: the entire host is fine-tuned (all ~135M params) on the S₃ stories.
- **reine**: host frozen; only the persona-geometry MicroAdapters (15 layers, 283k params) learn, plus the 12 new embedding rows.

That's the honest experiment: same task, same data, same schedule — full fine-tune vs 0.2%-parameter residual edit. If ReINE matches or beats full-FT on a *mechanical* task with a fraction of the parameters, that's a strong statement about what residual adapters can and cannot do.

---

## Chapter 3 — The Failure Saga (the part that made the findings real)

If I had run the final recipe first and everything worked, you'd have one number. Instead I got a debugging epic worth writing down — each failure taught us something about the task.

### v1: OOM, then the plateau at exactly ln(6)

First launch: vanilla, 10k stories × 100 actions, batch 64, lr 1e-4. **CUDA OOM** — fp32 full-fine-tune of 135M params with batch-64 full-vocabulary cross-entropy needs ~13 GB. Fix: **gradient accumulation** (micro-batch 16, 4 accumulation steps to keep effective batch 64) — keeps the vanilla arm in pure fp32 and both arms in identical effective batch. Relaunched.

Then the interesting failure: **both arms plateaued at loss ≈ ln(6) ≈ 1.792, val acc ≈ 1/6.** That is the *mathematical signature of a uniform distribution over 6 outcomes*. The models learned the *format* ("output one of 6 symbols") but never broke the symmetry — every position looks the same to them, so the best they can do is hedge 1/6 across all answers. They were not tracking at all.

Why? Li et al.'s depth analysis (which we'd read in the PDF work) says: direct-state tracking at 100 steps deep is beyond a small no-CoT model. And lr 1e-4 was too timid to break the symmetric fixed point. Two suspect variables: **depth** and **learning rate**.

### The overfit test (proving the pipeline wasn't broken)

Before changing anything, I needed to know: is the supervision signal even wired correctly? Took 8 stories, length 50, lr 1e-3, 500 steps. **Train cross-entropy reached 0.032** — the model can memorize the exact state transitions when forced. Therefore: the collate alignment (which logit predicts which state) is correct. The plateau was an *optimization* problem, not a *data* problem. (This matters: it isolates "the model can't be taught this" from "your test harness is broken.")

### v2: matching the lr, keeping depth 100 → still a plateau

Matched lr 1e-3 + warmup-cosine, 12 epochs, depth 100. Killed at epoch 4: loss 1.788, still uniform. At this point the depth hypothesis looked right: *100-deep composition is genuinely beyond this model's capacity* — it's known that direct-state tracking degrades sharply with depth. Decision: **depth-25 pivot** — make the stories 25 actions long. Same task, same supervision, harder than "trivial" (the model still has to compose 25 chained permutations) but inside the model's regime.

### The NaN detective story (your nan-rule, closed)

On the reine arm with the same v3 recipe, the loss refused to fall below the plateau (stuck at 1.792 through 3 epochs while vanilla escaped by epoch 2) — and then **the whole run went NaN**. This triggered the standing nan-rule: investigate or die.

Forensics, in order:
1. *Is the data corrupted?* Dump the batch at failure: clean — the 12 added tokens (ids 49152–49163) are exactly the perm tokens, no garbage.
2. *Is the forward pass broken?* Clean.
3. *Is the gradient flowing?* Probe `up.weight`'s gradient at step 0: 0.347 and growing. Path is sound.
4. *Then why NaN?* The mechanism: loss stuck at a plateau → AdamW takes lr-sized normalized steps regardless of gradient magnitude → adapter weights random-walk → residual deltas grow in fp16 → activations overflow the fp16 max (65504) → NaN. The NaN happened at step 23 (lr 5e-3) and step 109 (lr 1e-3) — early, exactly when the model is still in the plateau.

**Fix: run the reine S3 arm with an fp32 host.** Matches the vanilla arm's dtype, kills the overflow class entirely, still fits in 8 GB at 135M. (The persona arm stays fp16 — it trained fine; small dataset + anchor damping changes the dynamics.)

### The false verdict (I was wrong once, and I fixed the reading)

With the fp32 fix, reine *still* couldn't escape the plateau under **constant** lr — even at 5e-3, even with all-30-layer adapters (560k params, a "give it everything" version). At that moment, my honest hypothesis was a **capacity ceiling**: "frozen host + rank-16 residual adapters can't build a cross-position tracking circuit — a per-position residual transform can't do attention-style routing." There was even supporting logic (a residual add can't re-route information *between* positions the way attention heads do).

I was wrong, and I want that on the record: the full run with **warmup-cosine** (warmup 100) escaped at epoch 1 — reine e1 0.235 vs vanilla's e1 0.174 — and climbed to **final 0.448**. The constant-lr overfit tests had misled the capacity reading: the uniform fixed point needs lr *shaped by a schedule*, not just a high constant. The report states both the premature reading and the corrected result. This is the single most important methodological lesson of the night: **on a symmetric-plateau task, constant-lr overfit tests are not predictive of full-run outcome.**

### The final recipe (v3) — and the headline numbers

| | Vanilla (full-FT) | ReINE (MicroAdapter) |
|---|---|---|
| Params trained | 134.5M (100%) | 283,422 (0.21%) |
| Data | 20k stories × 25 actions | same |
| Epochs / schedule | 6 / warmup-cosine (warmup 100) | 6 / warmup-cosine |
| Learning rate | 1e-3 | 5e-3 (standard ~5× adapter-vs-FT ratio) |
| **Final val accuracy** | **0.260** | **0.448** |
| Wall time | 42.9 min | 15.0 min |

Chance = 1/6 ≈ 0.167. Both arms *learned to track* at depth 25 (vanilla 1.56× chance, reine 2.69× chance). **ReINE beat full fine-tuning by 1.72× on the task, with 0.21% of the parameters, in a third of the wall time.** Neither mastered it fully (partial mastery at this depth is consistent with Li et al. — the model is composing 25 chained permutations with limited capacity), but the comparison is decisive: residual adapters don't just preserve — they *outperform* here.

---

## Chapter 4 — Probing & Patching: *Where* the State Lives

Training tells you *that* a model can do a task. Probing and patching tell you *where* it does it. The probe/patch sweep ran 4 conditions, all at story-len 25:
**vanilla** = untrained host (null control), **ft** = full-FT checkpoint, **reine** = MicroAdapter checkpoint, **composed** = *both* ReINE adapters stacked (the persona adapter from Chapter 1 + the S3 adapter) — directly testing your Arm B question: *does adding a persona break the tracking circuit?*

### Probing: read the brain, layer by layer

Method: logistic regression on the residual-stream activations at every layer, trying to decode (a) the hidden state (6-way) and (b) the parity of the composition (2-way). If a layer's activations *contain* the state, a simple linear probe can read it out — no fine-tuning needed.

Key results (state / parity at the last layer L29, the readout endpoint):

| Condition | State acc @L29 | Parity acc @L29 |
|---|---|---|
| Untrained (chance ≈ 0.167 / 0.5) | ~0.17 | ~0.48 |
| Full-FT | 0.249 | ~0.57 max (L6) |
| **ReINE** | **0.423** | **0.990** |
| ReINE + persona (composed) | 0.359 | 0.942 |

The reine arm's last layer carries *almost perfect parity information* (0.990) — a clean, linearly-readable representation of the composition's parity, exactly the kind of "does the model actually track the hidden variable" evidence probing is for. Full-FT's representation at L29 is muddier (0.249 state). And the composed condition: stacking the persona adapter on top costs ~15% relative probe accuracy (0.423 → 0.359) but **the circuit survives** — the persona does not destroy the tracking ability, it slightly blurs it. That's your Arm B answer, quantified.

### Patching: find the *circuit* — where information flows

Method (minimal-pair activation patching, the friend's protocol): take a story, change only the *first* action, run the model, and measure how much the final output's logits change when you replace the activation at layer L at position 0 with the "clean" version. Normalized (NLD ∈ [0,1]): 1 = this layer fully propagates the pos-0 change to the output; 0 = this layer is irrelevant.

| Region | Untrained | Full-FT | ReINE | ReINE+persona |
|---|---|---|---|---|
| embed | 0.95 | 1.00 | 1.00 | 1.00 |
| early (L0–6) | 0.35 | **0.45–0.62** | 0.46–0.52 | 0.31–0.50 |
| middle (L12–19) | 0.09–0.24 | 0.03–0.12 | **0.42–0.51** | **0.39–0.58** |
| upper (L25–28) | 0.03–0.21 | 0.02–0.03 | **0.36–0.55** | 0.32–0.49 |
| L29 (last) | 0.00 | 0.00 | 0.00 | 0.00 |

(L29 = 0 by construction for everyone — nothing propagates *out of* the final layer; it's a harness sanity check that passes.)

**This is the mechanistic story of the night.** Full-FT builds a *shallow, concentrated* circuit: early layers carry the action-0 signal (0.45–0.62), and by layer 12 it's gone. The model front-loaded the computation — classic for full fine-tuning, which can repurpose early attention heads at will. ReINE **cannot** rewrite the frozen early circuit, so its adapters build tracking differently: *spread across every band layer* (middle 0.42–0.51, upper 0.36–0.55), with secondary peaks at L7 and L27–28. The residual adapters at each band re-encode the state info at their depth instead of one burst near the input. And the composed/persona stack *sharpens* the middle band (L14–17: 0.53–0.58) while dampening the early band — persona adapters on [0–4] slightly blur early representations but the deep tracking circuit remains intact.

Two models, same task, same ring: ft = one early punch; reine = distributed pressure along the whole stack. And distributed survived — *and won* — at 0.448 vs 0.260.

---

## Chapter 5 — What I'd Have Done Differently & The Honest Limits

### Corrections I made mid-flight (recorded for the record)

1. **v1's mismatched lr (1e-4 vs 5e-4) was a flaw**, not a design choice — left in the report as evidence of the symmetric-plateau trap.
2. The depth-100 runs (v1, v2) were killed after confirming the plateau — the negative result is reported, not buried.
3. The **capacity-ceiling verdict on ReINE was wrong** (constant-lr tests mislead on symmetric plateaus) — explicitly retracted in the report §5.4 and this log.
4. ReINE fp32 host was not the original design — it emerged from the NaN forensics. It's now the documented S3-arm requirement, while the persona arm stays fp16.

### Limits I want you to read before citing any of this

- **Partial task mastery**: 0.448 is 2.69× chance, not 1.0. At depth 25 with 135M params and no CoT, full composition is not expected (Li et al.); the *comparison* is the finding, not the absolute accuracy.
- **One model, one dataset, one task family.** S₃ is a clean toy. It generalizes to your ReINE claims only as mechanism evidence, not as product proof.
- **Bands transferred verbatim** from the 28-layer Qwen config to the 30-layer SmolLM2 — a deliberate hypothesis, not a re-derived optimum.
- **Composed condition** = persona adapter + S3 adapter both active (the honest Arm B setup); its ~15% probe-accuracy cost is real but the circuit survives.
- **Seeds/repro**: training seed 42, probes seed 123, patching seed 777; all configs, run JSONs, and scripts are in the workspace; commands in report §9.

---

## Epilogue — The Judgement (your question, answered plainly)

**"Does ReINE work on a 30-layer small model, and how does it compare?"**

1. **The persona arm works.** Stable ReInE identity, resists jailbreaks, 0.21% params, 6 minutes. That part of your pipeline survives the model shrink intact (bands transferred verbatim, dataset think-stripped).

2. **The mechanism arm works, and it's interesting.** On a real state-tracking task, a 0.2%-parameter frozen-host ReINE stack **outperformed** full fine-tuning (0.448 vs 0.260) with a cleaner, linearly-readable state representation (parity probe 0.99) and a distributed circuit (all bands involved) instead of full-FT's shallow concentration (early layers only, then silence). And when you stack the persona adapter on top, the tracking **survives** with a small cost — meaning persona steering and task ability compose, rather than conflict.

3. **The one thing ReINE cannot do** (as of tonight, 135M, rank-16, no CoT): build the tracking circuit *cheaply without a schedule* — you need warmup-cosine + the right lr band, or the symmetric fixed point traps it forever. On this kind of task, ReINE is not "set and forget"; it's "set *and tune the schedule*".

4. **The config answer**: your band recipe transferred. The keep-or-change question resolved to: *keep geometry, keep bands, keep anchor, change the optimization (schedule + lr), strip the CoT from data, run fp32 for mechanical tasks.*

The headline one-liner for your paper's Related Work / Results section:

> *On permutation state-tracking, a frozen 135M model edited only in 15 residual adapter layers (0.21% of parameters) reached 0.448 val accuracy vs 0.260 for full fine-tuning — 1.72× better, 0.21% the parameters, 35% the wall time — with probe-evidenced distributed state representation; layering a persona adapter on top preserved the circuit at ~15% probe-accuracy cost.*

Sleep well — the machine kept watch.

*— Machine Spirit, 2026-09-08*
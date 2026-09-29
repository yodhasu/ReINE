#!/usr/bin/env python3
"""Shared S3 permutation-task utilities for the ReINE ablation study.

Method ported from Rafael Z. J. Surya et al., "Modern Language Models on
Permutation State Tracking" (fork of Belinda Z. Li's "(How) Do Language
Models Track State?" codebase, MIT license), adapted to:
  - SmolLM2-135M-Instruct host (Llama arch, 30 layers)
  - ReINE DeepAdapterWrapper residual adapters (frozen-host arm)
  - plain-torch hook capture instead of nnsight

Task semantics (preserved from source):
  - actions = permutations of (1,2,3); state after action a_k = s_{k-1} ∘ a_k
  - supervision (direct_state): logits at action-token i predict the state
    token AFTER that action
  - probes: per-layer logistic regression on residual stream, 6-way state
    + 2-way parity labels, taken at every action position
  - patching: minimal pairs differing only at action 0; prefix substitution
    of clean reps into corrupted run; NLD = (patched − base)/(new − base)
    clipped to [0,1], read at last-position next-state logits
"""
import itertools
import json
import random
from pathlib import Path

import torch

PERMS = list(itertools.permutations((1, 2, 3)))          # 6 actions = 6 states
PERM_STR = ["".join(str(x) for x in p) for p in PERMS]    # "123".."321"
INIT_STATE = (1, 2, 3)


def compose(state, action):
    """Apply action permutation to state (source: permutation_task.apply_action)."""
    return tuple(state[action[j] - 1] for j in range(len(state)))


def parity(perm):
    """0 even / 1 odd, by inversion count (source: permutation_task.compute_parity)."""
    inv = sum(
        1
        for i in range(len(perm))
        for j in range(i + 1, len(perm))
        if perm[i] > perm[j]
    )
    return inv % 2


def states_after(actions):
    """State sequence INCLUDING initial state (len = len(actions)+1)."""
    s = INIT_STATE
    out = [s]
    for a in actions:
        s = compose(s, a)
        out.append(s)
    return out


def random_story(rng, n_actions):
    acts = [tuple(rng.choice(PERMS)) for _ in range(n_actions)]
    return acts, states_after(acts)


# ── tokenizer ────────────────────────────────────────────────────────────────
ADDED_TOKENS = list(PERM_STR) + [f" {p}" for p in PERM_STR]  # 12 tokens


def setup_tokenizer(base_name="models/SmolLM2-135M-Instruct"):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base_name, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.add_tokens(ADDED_TOKENS)
    return tok


def token_check(tok):
    """Fail fast if perm strings do not map to single added tokens."""
    ids = tok("231 312 123", add_special_tokens=False)["input_ids"]
    assert len(ids) == 3, f"story tokenization not 1-token-per-action: {ids}"
    spaced = {tok.convert_tokens_to_ids(f" {p}") for p in PERM_STR}
    assert None not in spaced and 0 not in spaced, "spaced perm tokens missing"
    return {"bare": {p: tok.convert_tokens_to_ids(p) for p in PERM_STR},
            "spaced": {p: tok.convert_tokens_to_ids(f" {p}") for p in PERM_STR}}


def encode_story(tok, actions):
    """Explicit token-level encoding: first action bare, rest spaced (1 tok each)."""
    ids = [tok.convert_tokens_to_ids(PERM_STR[PERMS.index(actions[0])])]
    for a in actions[1:]:
        ids.append(tok.convert_tokens_to_ids(f" {PERM_STR[PERMS.index(a)]}"))
    return ids


def encode_states(tok, states):
    """State tokens for a state sequence (first bare, rest spaced)."""
    ids = [tok.convert_tokens_to_ids(PERM_STR[PERMS.index(states[0])])]
    for s in states[1:]:
        ids.append(tok.convert_tokens_to_ids(f" {PERM_STR[PERMS.index(s)]}"))
    return ids


# ── models ───────────────────────────────────────────────────────────────────
def load_base(dtype=torch.float16, device="cuda"):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        "models/SmolLM2-135M-Instruct", dtype=dtype
    ).to(device)
    return model


def load_vanilla(run_dir, device="cuda"):
    """Load a full-FT vanilla S3 checkpoint (HF dir saved by train_s3.py)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(run_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        run_dir, dtype=torch.float16
    ).to(device)
    return model, tok


def load_reine(ckpt_path, device="cuda", add_tokens=True):
    """Load frozen host + trained MicroAdapter (persona/S3 ckpt format).

    NOTE (methodological): S3 arms resize the host embeddings by 12 perm
    tokens. SmolLM2 ties embeddings/lm_head, so new rows serve both. In the
    ReINE arm these rows are the ONLY host-side trainable params (they must
    be, else the perm vocabulary is untrainable noise); everything else stays
    frozen. Documented in the report.
    """
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from adapter import DeepAdapterWrapper

    tok = setup_tokenizer() if add_tokens else None
    base = load_base(device=device)
    if add_tokens:
        base.resize_token_embeddings(len(tok))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    target_layers = ckpt["target_layers"]
    if add_tokens and "embed_rows" not in ckpt:
        # legacy persona ckpt: no S3 embed rows — caller must handle sizing
        pass
    wrapper = DeepAdapterWrapper(
        base_model=base, tokenizer=tok,
        rank=ckpt["cfg"]["adapter"]["rank"],
        alpha=ckpt["cfg"]["adapter"]["alpha"],
        dropout=0.0,  # eval: no dropout
        target_layers=target_layers,
        layer_scale_init={int(k): 1.0 for k in target_layers},
        capture_layers=list(range(len(base.model.layers))),
    )
    wrapper.load_state_dict(ckpt["state"], strict=False)
    if add_tokens and "s3_embed_rows" in ckpt:
        # restore trained perm-token embedding rows into the resized host
        rows = ckpt["s3_embed_rows"].to(device)
        emb = wrapper.base.model.embed_tokens.weight
        emb.data[len(emb) - len(rows):] = rows  # added tokens are last
    wrapper.to(device)
    wrapper.eval()
    for p in wrapper.adapters.parameters():
        p.data = p.data.float()
    for p in wrapper.layer_scales.parameters():
        p.data = p.data.float()
    return wrapper, tok


# ── hidden-state capture ────────────────────────────────────────────────────
class HiddenCapture:
    """Forward hooks on every decoder block; collects residual-stream outputs.

    Works on both plain HF models and DeepAdapterWrapper (hooks land on the
    same base blocks; with adapters enabled the captured h is post-adapter).
    """

    def __init__(self, model):
        blocks = model.model.layers
        self.n_layers = len(blocks)
        self.cache = {}
        self.handles = [
            b.register_forward_hook(self._make_hook(i)) for i, b in enumerate(blocks)
        ]

    def _make_hook(self, idx):
        def hook(_m, _i, output):
            h = output[0] if isinstance(output, tuple) else output
            self.cache[idx] = h.detach()

        return hook

    def clear(self):
        self.cache = {}

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def batched(iterable, n):
    it = iter(iterable)
    while True:
        chunk = list(itertools.islice(it, n))
        if not chunk:
            return
        yield chunk

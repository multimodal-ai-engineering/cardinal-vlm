"""Unit 9 experiment: swap gate_proj and up_proj in one SmolLM2-360M layer.

Both are 2560 x 960, so the loader's shape checks cannot catch it. We measure the
damage on a plain English paragraph: loss, top-1 agreement with the correct model,
and a short greedy continuation.
"""

import math
import sys

import torch
from transformers import AutoTokenizer

from model.loaders import SMOLLM2_TOKENIZER, pretrained_lm, snapshot_dir

TEXT = (
    "The old lighthouse stood at the edge of the cliff, and every night its keeper climbed "
    "the narrow stairs to light the lamp. Ships far out at sea watched for its beam and "
    "steered away from the rocks below. In winter the wind was so strong that the keeper "
    "tied a rope around his waist before he stepped outside."
)
PROMPT = "The capital of France is"
LAYERS = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [16]

tok = AutoTokenizer.from_pretrained(snapshot_dir(SMOLLM2_TOKENIZER), local_files_only=True)
model = pretrained_lm("360M").eval()
ids = torch.tensor([tok(TEXT)["input_ids"]])


def measure(label, reference=None):
    with torch.no_grad():
        logits = model(input_ids=ids)
        loss = torch.nn.functional.cross_entropy(logits[0, :-1], ids[0, 1:]).item()
        out = tok(PROMPT, return_tensors="pt")["input_ids"]
        for _ in range(8):
            out = torch.cat([out, model(input_ids=out)[:, -1:].argmax(-1)], dim=1)
    agree = "" if reference is None else f"  top-1 agrees with correct model {(logits.argmax(-1) == reference.argmax(-1)).float().mean():.0%}"
    print(f"{label:22s} loss {loss:6.3f} (perplexity {math.exp(loss):8.1f}){agree}")
    print(f"{'':22s} '{tok.decode(out[0])}'")
    return logits


def swap_gate_up(layer):
    mlp = model.blocks[layer].mlp
    with torch.no_grad():
        g = mlp.gate.weight.clone()
        mlp.gate.weight.copy_(mlp.up.weight)
        mlp.up.weight.copy_(g)


reference = measure("correct")
for layer in LAYERS:
    swap_gate_up(layer)
    measure(f"gate<->up in layer {layer}", reference)
    swap_gate_up(layer)  # swap back before the next arm

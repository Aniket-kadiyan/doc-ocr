#!/usr/bin/env python3
"""
EXPERIMENT: a merged Gemma 4 12B as 4-bit weights vLLM serves on a 16 GB card.

    python scripts/gemma_quantize.py models/gemma4-12b-gdt models/gemma4-12b-gdt-W4A16 data_gemma [callout tokens]

GPTQ: each layer's rounding is chosen to keep its output on our own training
requests, replies included. Plain rounding (Google's recipe for its own 4-bit
build) cost the fine-tuned model 16 points on synthetic frames: training had
moved the weights off the values Google prepared for it. The format is still
Google's: groups of 32, symmetric. Needs one 24 GB card, a layer at a time, and
finishes with gemma_float16_fix.py, without which a T4 cannot read images.
"""

import json
import random
import subprocess
import sys
from pathlib import Path

import torch
from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
from gdt_vlm_finetune import IMAGE_TOKENS, Collator, Examples, load_processor
from llmcompressor import oneshot
from llmcompressor.modifiers.gptq import GPTQModifier
from transformers import AutoModelForMultimodalLM, AutoProcessor

SAMPLES = 512

source, out, data = sys.argv[1], sys.argv[2], Path(sys.argv[3])
model = AutoModelForMultimodalLM.from_pretrained(source, dtype=torch.bfloat16)
random.seed(42)
examples = random.sample(Examples(data / "train.jsonl").items, SAMPLES)
collate = Collator(load_processor(source), data, int(sys.argv[4]) if len(sys.argv) > 4 else IMAGE_TOKENS)


def batch(items):
    inputs = collate(items)
    del inputs["labels"]
    return {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in inputs.items()}


weights = QuantizationArgs(num_bits=4, type="int", symmetric=True, strategy="group", group_size=32)
oneshot(
    model=model,
    dataset=torch.utils.data.DataLoader(examples, batch_size=1, collate_fn=batch),
    recipe=GPTQModifier(
        config_groups={"group_0": QuantizationScheme(targets=["Linear"], weights=weights)},
        ignore=["lm_head", "re:.*embed.*", "re:.*vision_embedder.*"],
    ),
    num_calibration_samples=SAMPLES,
    sequential_targets=["Gemma4UnifiedTextDecoderLayer"],
)
model.save_pretrained(out, save_compressed=True)
AutoProcessor.from_pretrained(source).save_pretrained(out)
# vLLM reads these two; Google adds them to its 4-bit builds but not to the
# weights we train from.
config_file = Path(out) / "config.json"
config = json.loads(config_file.read_text())
config["vision_config"].update(num_soft_tokens=280, model_patch_size=48)
config_file.write_text(json.dumps(config, indent=2))
subprocess.run([sys.executable, str(Path(__file__).with_name("gemma_float16_fix.py")), out], check=True)
print("saved", out)

#!/usr/bin/env python3
"""
EXPERIMENT: fine-tune Gemma 4 12B to read feature control frames and
handwritten callouts, on a GPU server.

QLoRA: the base model is loaded in 4 bits and small LoRA adapters on its
layers are trained, which fits the 12B on one 24 GB card. The 12B has no
vision tower: image patches go straight into those layers, so the adapters
learn to see as well as to answer. ``merge`` then folds the adapters into
the bf16 weights, as one folder vLLM serves like any model.

    python gdt_vlm_finetune.py train --base models/gemma-4-12B-it-qat-q4_0-unquantized --data data --out runs/gemma
    torchrun --nproc_per_node 2 gdt_vlm_finetune.py train ...      several GPUs
    python gdt_vlm_finetune.py merge --base models/gemma-4-12B-it-qat-q4_0-unquantized \\
        --adapter runs/gemma/adapter --out models/gemma4-12b-gdt

Training shows the model exactly what the app sends: ``vlm_reader``'s
FRAME_PROMPT for a frame or VALUE_PROMPT for a callout, then the crop through
``vlm_reader.model_image`` at that prompt's size. Only the reply is learned.

``scripts/gdt_finetune_server.sh`` runs this; the data comes from
``scripts/gdt_vlm_data.py`` and ``scripts/handwriting_vlm_data.py``.

Part of the VLM experiment: remove with the files ``vlm_reader.py`` lists.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch
from PIL import Image

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))

from vlm_reader import (  # noqa: E402
    FRAME_MIN_SHORT_SIDE,
    FRAME_PROMPT,
    MIN_SHORT_SIDE,
    TWO_WAYS_PROMPT,
    VALUE_PROMPT,
    model_image,
)

# Every image is resized to fill this many tokens, whatever its size. The
# server must be told the same number. A callout holds a few characters and
# may be given fewer (``--callout-tokens``): a T4 takes 0.5 s over 280.
IMAGE_TOKENS = 280
LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
END_OF_TURN = "<turn|>"


def load_processor(base: str) -> Any:
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(base)
    processor.image_processor.max_soft_tokens = IMAGE_TOKENS
    # Replies end together, so the loss needs only the last few positions.
    processor.tokenizer.padding_side = "left"
    return processor


def is_frame(example: dict[str, Any]) -> bool:
    return "target" in example


def reply_of(example: dict[str, Any]) -> str:
    return json.dumps(example["target"], ensure_ascii=False) if is_frame(example) else example["reply"]


def request(processor: Any, example: dict[str, Any]) -> str:
    """The request as ``vlm_reader._ask`` sends it (prompt, then image), up to
    where the model starts to answer. The server's generation prompt holds an
    empty thought channel that the template leaves out of a finished turn, so
    a reply is appended to this, never rendered by the template."""
    two = bool(example.get("two_ways"))
    prompt = FRAME_PROMPT if is_frame(example) else TWO_WAYS_PROMPT if two else VALUE_PROMPT
    return processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "text", "text": prompt}] + [{"type": "image"}] * (1 + two)}],
        tokenize=False,
        add_generation_prompt=True,
    )


class Examples(torch.utils.data.Dataset):
    def __init__(self, path: Path) -> None:
        self.root = path.parent
        with path.open(encoding="utf-8") as handle:
            self.items = [json.loads(line) for line in handle if line.strip()]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.items[index]


class Collator:
    """A batch of examples as model inputs, the loss only on the replies."""

    def __init__(self, processor: Any, root: Path, callout_tokens: int = IMAGE_TOKENS) -> None:
        self.processor = processor
        self.root = root
        self.callout_tokens = callout_tokens

    def images(self, example: dict[str, Any]) -> list[Image.Image]:
        image = Image.open(self.root / example["image"])
        if is_frame(example):
            return [model_image(image, FRAME_MIN_SHORT_SIDE)]
        # As ``vlm_reader.read_values``: the crop as cut, then turned over.
        ways = {None: [0], "upright": [0, 180], "turned": [180, 0]}[example.get("two_ways")]
        return [model_image(image.rotate(angle), MIN_SHORT_SIDE) for angle in ways]

    def inputs(self, text: str, example: dict[str, Any]) -> dict[str, torch.Tensor]:
        # The template already wrote the leading <bos>.
        tokens = IMAGE_TOKENS if is_frame(example) else self.callout_tokens
        return self.processor(
            text=[text], images=[self.images(example)], return_tensors="pt", add_special_tokens=False,
            max_soft_tokens=tokens,
        )

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        replies = [reply_of(e) + END_OF_TURN for e in batch]
        texts = [request(self.processor, e) + reply for e, reply in zip(batch, replies)]
        # One at a time, as each may have its own image size; then padded alike:
        # text on the left, image patches after their end (position -1).
        rows = [self.inputs(text, e) for text, e in zip(texts, batch)]
        length = max(r["input_ids"].shape[1] for r in rows)
        pad = torch.nn.functional.pad
        inputs = {}
        for key in rows[0]:
            if key == "pixel_values":
                parts = [pad(r[key], (0, 0, 0, IMAGE_TOKENS - r[key].shape[1])) for r in rows]
            elif key == "image_position_ids":
                parts = [pad(r[key], (0, 0, 0, IMAGE_TOKENS - r[key].shape[1]), value=-1) for r in rows]
            else:
                fill = self.processor.tokenizer.pad_token_id if key == "input_ids" else 0
                parts = [pad(r[key], (length - r[key].shape[1], 0), value=fill) for r in rows]
            inputs[key] = torch.cat(parts)
        labels = torch.full_like(inputs["input_ids"], -100)
        for row, reply in enumerate(replies):
            ids = self.processor.tokenizer.encode(reply, add_special_tokens=False)
            if inputs["input_ids"][row, -len(ids) :].tolist() != ids:
                raise ValueError(f"the reply's tokens are not the example's last ones: {reply!r}")
            labels[row, -len(ids) :] = torch.tensor(ids)
        inputs["labels"] = labels
        return inputs


def reply_loss(model: Any, inputs: dict[str, torch.Tensor], num_items: Any = None) -> tuple[torch.Tensor, Any]:
    """Cross-entropy on the replies, with logits for those positions only: the
    vocabulary is 262k wide, and a whole batch of logits would not fit."""
    inputs = dict(inputs)
    labels = inputs.pop("labels")
    keep = int((labels != -100).sum(dim=1).max()) + 1
    outputs = model(**inputs, logits_to_keep=keep)
    logits = outputs.logits[:, -keep:-1].float()
    targets = labels[:, -keep + 1 :]
    total = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100, reduction="sum"
    )
    return total / (num_items if num_items is not None else (targets != -100).sum()), outputs


def train(args: argparse.Namespace) -> None:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForMultimodalLM, BitsAndBytesConfig, Trainer, TrainingArguments

    class ReplyTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):  # noqa: ANN001, ANN202
            if num_items_in_batch is not None and self.accelerator.num_processes > 1:
                # Counted over every GPU, whose gradients are then averaged.
                num_items_in_batch = num_items_in_batch / self.accelerator.num_processes
            loss, outputs = reply_loss(model, inputs, num_items_in_batch)
            return (loss, outputs) if return_outputs else loss

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    data = Path(args.data)
    out = Path(args.out)
    processor = load_processor(args.base)

    quantization = None
    if not args.no_4bit:
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            # The layers image patches enter by: kept at full precision.
            llm_int8_skip_modules=["embed_vision", "embed_audio", "lm_head"],
        )
    model = AutoModelForMultimodalLM.from_pretrained(
        args.base,
        dtype=torch.bfloat16,
        quantization_config=quantization,
        device_map={"": local_rank},
        attn_implementation="sdpa",
    )
    if args.init_adapter:
        # A second round: the earlier round's adapter, trained on, with a fresh schedule.
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    else:
        model = get_peft_model(
            model,
            LoraConfig(
                r=args.rank,
                lora_alpha=2 * args.rank,
                lora_dropout=0.05,
                target_modules=LORA_TARGETS,
                task_type="CAUSAL_LM",
            ),
        )
    if local_rank == 0:
        model.print_trainable_parameters()

    train_set = Examples(data / "train.jsonl")
    val_set = Examples(data / "val.jsonl")
    trainer = ReplyTrainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(out),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch,
            per_device_eval_batch_size=args.batch,
            gradient_accumulation_steps=args.accumulate,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_steps=0.03,
            weight_decay=0.0,
            bf16=True,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            optim="paged_adamw_8bit" if quantization is not None else "adamw_torch",
            logging_steps=10,
            eval_strategy="steps",
            eval_steps=args.save_steps,
            save_strategy="steps",
            save_steps=args.save_steps,
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            remove_unused_columns=False,
            prediction_loss_only=True,
            dataloader_num_workers=4,
            ddp_find_unused_parameters=False,
            report_to="none",
            seed=args.seed,
        ),
        train_dataset=train_set,
        eval_dataset=val_set,
        data_collator=Collator(processor, train_set.root, args.callout_tokens),
    )
    resume = args.resume and any(out.glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=True if resume else None)
    if trainer.is_world_process_zero():
        model.save_pretrained(out / "adapter")
        processor.save_pretrained(out / "adapter")
        print(f"adapter saved to {out / 'adapter'}")


def merge(args: argparse.Namespace) -> None:
    """The adapters folded into the bf16 base, saved as a model vLLM serves."""
    from peft import PeftModel
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    model = AutoModelForMultimodalLM.from_pretrained(args.base, dtype=torch.bfloat16, device_map="cpu")
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.save_pretrained(args.out, safe_serialization=True, max_shard_size="4GB")
    AutoProcessor.from_pretrained(args.base).save_pretrained(args.out)
    print(f"merged model saved to {args.out}")


def check(args: argparse.Namespace) -> None:
    """One batch through the collator, printed: what the loss is taken on."""
    processor = load_processor(args.base)
    examples = Examples(Path(args.data) / "train.jsonl")
    kinds = [next(e for e in examples.items if is_frame(e) == frame) for frame in (True, False)]
    kinds += [e for e in examples.items if e.get("two_ways")][:1]
    print(repr(request(processor, kinds[-1])[-160:]))
    batch = Collator(processor, examples.root, args.callout_tokens)(kinds)
    for row in range(batch["input_ids"].shape[0]):
        learned = batch["labels"][row][batch["labels"][row] != -100]
        print(f"example {row}: {int(batch['attention_mask'][row].sum())} tokens, learns {len(learned)}:")
        print("  " + repr(processor.tokenizer.decode(learned)))
    print({k: tuple(v.shape) for k, v in batch.items()})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[2])
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--base", required=True, help="folder of the base model")
    t.add_argument("--data", required=True, help="folder gdt_vlm_data.py built")
    t.add_argument("--out", required=True, help="folder for checkpoints and the adapter")
    t.add_argument("--epochs", type=float, default=2)
    t.add_argument("--batch", type=int, default=4, help="examples per GPU per step")
    t.add_argument("--accumulate", type=int, default=4, help="steps per optimizer update")
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--rank", type=int, default=16, help="LoRA rank")
    t.add_argument("--save-steps", type=int, default=250)
    t.add_argument("--no-4bit", action="store_true", help="plain LoRA on bf16 weights (needs ~40 GB per GPU for 12B)")
    t.add_argument("--resume", action="store_true", help="continue from the last checkpoint in --out")
    t.add_argument("--init-adapter", help="start from this adapter (an earlier run's checkpoint) instead of a new one")
    t.add_argument("--seed", type=int, default=0)
    m = sub.add_parser("merge")
    m.add_argument("--base", required=True)
    m.add_argument("--adapter", required=True)
    m.add_argument("--out", required=True)
    c = sub.add_parser("check", help="show what one batch trains on, without a GPU")
    c.add_argument("--base", required=True)
    c.add_argument("--data", required=True)
    for p in (t, c):
        p.add_argument("--callout-tokens", type=int, default=IMAGE_TOKENS, help="image tokens for a callout: 70, 140 or 280")
    args = parser.parse_args()
    {"train": train, "merge": merge, "check": check}[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""
EXPERIMENT: fine-tune Qwen3-VL to read feature control frames, on a GPU server.

QLoRA: the base model is loaded in 4 bits (the vision tower stays in bf16)
and small LoRA adapters on the language model's layers are trained, which
fits Qwen3-VL-8B on one 24 GB card. ``merge`` then folds the adapters into
the bf16 weights, as one folder vLLM serves like any model.

    python gdt_vlm_finetune.py train --base models/Qwen3-VL-8B-Instruct --data data --out runs/gdt
    torchrun --nproc_per_node 2 gdt_vlm_finetune.py train ...      several GPUs
    python gdt_vlm_finetune.py merge --base models/Qwen3-VL-8B-Instruct \\
        --adapter runs/gdt/adapter --out models/qwen3vl-8b-gdt

Training shows the model exactly what the app sends: ``vlm_reader``'s
FRAME_PROMPT, then the crop through ``vlm_reader.model_image`` at the frame
size, resized as
``serve_qwen.sh`` tells vLLM to. Only the reply's tokens are learned.

``scripts/gdt_finetune_server.sh`` runs this; the data comes from
``scripts/gdt_vlm_data.py``.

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

from vlm_reader import FRAME_MIN_SHORT_SIDE, FRAME_PROMPT, model_image  # noqa: E402

# What serve_qwen.sh passes vLLM as --mm-processor-kwargs: an image is
# resized to between these many pixels. Training must resize the same way.
IMAGE_SIZE = {"longest_edge": 1048576, "shortest_edge": 4096}
# The language model's linear layers; the vision tower is left as it is.
LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"


def load_processor(base: str) -> Any:
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(base)
    image_processor = processor.image_processor
    image_processor.size = dict(IMAGE_SIZE)
    # Older image processors read these instead of ``size``.
    for attribute, key in (("min_pixels", "shortest_edge"), ("max_pixels", "longest_edge")):
        if hasattr(image_processor, attribute):
            setattr(image_processor, attribute, IMAGE_SIZE[key])
    return processor


def conversation(target: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The request as ``vlm_reader._ask`` sends it (prompt, then image), and
    the reply when there is one."""
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": [{"type": "text", "text": FRAME_PROMPT}, {"type": "image"}]}
    ]
    if target is not None:
        reply = json.dumps(target, ensure_ascii=False)
        messages.append({"role": "assistant", "content": [{"type": "text", "text": reply}]})
    return messages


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

    def __init__(self, processor: Any, root: Path) -> None:
        self.processor = processor
        self.root = root
        processor.tokenizer.padding_side = "right"
        self.reply_starts = processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)

    def _reply_start(self, ids: list[int]) -> int:
        """Index of the reply's first token: after the last assistant header."""
        n = len(self.reply_starts)
        for start in range(len(ids) - n, -1, -1):
            if ids[start : start + n] == self.reply_starts:
                return start + n
        raise ValueError("no assistant turn in a training example; check the chat template")

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        texts = [
            self.processor.apply_chat_template(conversation(e["target"]), tokenize=False, add_generation_prompt=False)
            for e in batch
        ]
        images = [model_image(Image.open(self.root / e["image"]), FRAME_MIN_SHORT_SIDE) for e in batch]
        inputs = self.processor(text=texts, images=images, return_tensors="pt", padding=True)
        labels = inputs["input_ids"].clone()
        labels[inputs["attention_mask"] == 0] = -100
        for row, ids in enumerate(inputs["input_ids"].tolist()):
            labels[row, : self._reply_start(ids)] = -100
        inputs["labels"] = labels
        return inputs


def train(args: argparse.Namespace) -> None:
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForImageTextToText, BitsAndBytesConfig, Trainer, TrainingArguments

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
            # The vision tower reads the glyphs: kept at full precision.
            llm_int8_skip_modules=["visual", "lm_head"],
        )
    model = AutoModelForImageTextToText.from_pretrained(
        args.base,
        dtype=torch.bfloat16,
        quantization_config=quantization,
        device_map={"": local_rank},
        attn_implementation="sdpa",
    )
    if quantization is not None:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}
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
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(out),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch,
            per_device_eval_batch_size=args.batch,
            gradient_accumulation_steps=args.accumulate,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_ratio=0.03,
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
            dataloader_num_workers=4,
            ddp_find_unused_parameters=False,
            report_to="none",
            seed=args.seed,
        ),
        train_dataset=train_set,
        eval_dataset=val_set,
        data_collator=Collator(processor, train_set.root),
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
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model = AutoModelForImageTextToText.from_pretrained(args.base, dtype=torch.bfloat16, device_map="cpu")
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.save_pretrained(args.out, safe_serialization=True, max_shard_size="4GB")
    # The base's own processor: vLLM is told the image size on its command line.
    AutoProcessor.from_pretrained(args.base).save_pretrained(args.out)
    print(f"merged model saved to {args.out}")


def check(args: argparse.Namespace) -> None:
    """One batch through the collator, printed: what the loss is taken on."""
    processor = load_processor(args.base)
    examples = Examples(Path(args.data) / "train.jsonl")
    batch = Collator(processor, examples.root)([examples[i] for i in range(min(2, len(examples)))])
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
    t.add_argument("--no-4bit", action="store_true", help="plain LoRA on bf16 weights (needs ~40 GB per GPU for 8B)")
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
    args = parser.parse_args()
    {"train": train, "merge": merge, "check": check}[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

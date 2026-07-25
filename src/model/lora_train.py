"""
LoRA fine-tuning of a small open VLM for structured field extraction from ID documents.

Base model: Qwen2-VL-2B-Instruct (small enough to fine-tune on a single consumer GPU
with 4-bit quantization; swap for LLaVA-1.5-7B or Florence-2 if you have more VRAM).

Task framing: image-in, JSON-out. This is the same "structured JSON output" pattern
used in Smart Bharat's Gemini integration, just fine-tuned locally instead of prompted
against a hosted model.

Usage:
    python -m src.model.lora_train --data data/midv500_processed --output checkpoints/lora_v1
"""
import argparse
import json
import os

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    Qwen2VLForConditionalGeneration,
    Trainer,
    TrainingArguments,
)

from src.schema import FIELD_SCHEMA, build_prompt

from PIL import Image

# Uncomment if your dataset contains HEIC/AVIF images (e.g. raw iPhone photos):
# from pillow_heif import register_heif_opener
# register_heif_opener()

MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"


def load_image_safe(path: str):
    """Load and normalize an image to RGB, or return None if unreadable/unsupported.

    We load images ourselves with PIL instead of letting `apply_chat_template`
    fetch/decode them internally -- torchvision's decoder only supports
    jpeg/png/webp/gif, and a single bad file (corrupt, wrong format, bad path)
    would otherwise crash the entire dataset.map() call.
    """
    try:
        im = Image.open(path)
        im = im.convert("RGB")
        im.load()  # force full decode now so we catch truncated/corrupt files here
        return im
    except Exception as e:
        print(f"Skipping bad image {path!r}: {e}")
        return None


def load_dataset(data_dir: str) -> Dataset:
    """Expects data_dir/annotations.jsonl with {"image_path": ..., "fields": {...}}
    produced by src/data/midv_loader.py"""
    records = []
    with open(os.path.join(data_dir, "annotations.jsonl")) as f:
        for line in f:
            records.append(json.loads(line))
    return Dataset.from_list(records)


def get_lora_model():
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_ID, quantization_config=bnb_config, device_map="auto"
    )
    model = prepare_model_for_kbit_training(model)

    # Target the attention + MLP projections -- standard LoRA target set for
    # Qwen2-VL's language backbone. Vision tower stays frozen: we're teaching the
    # model *output format and field semantics*, not new visual features.
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                         "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default="checkpoints/lora_v1")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch_size", type=int, default=4)
    args = parser.parse_args()

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = get_lora_model()
    dataset = load_dataset(args.data)

    def preprocess(example):
        image = load_image_safe(example["image_path"])
        if image is None:
            # Sentinel dict -- Dataset.map can't drop rows mid-map, so we mark
            # this row as bad and filter it out afterward.
            return {"input_ids": None, "labels": None}

        prompt = build_prompt(FIELD_SCHEMA)
        target = json.dumps(example["fields"], ensure_ascii=False)
        messages = [
            {"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ]},
            {"role": "assistant", "content": target},
        ]
        inputs = processor.apply_chat_template(
            messages, tokenize=True, return_tensors="pt", add_generation_prompt=False
        )
        return {"input_ids": inputs[0], "labels": inputs[0].clone()}

    tokenized = dataset.map(preprocess, remove_columns=dataset.column_names)

    n_before = len(tokenized)
    tokenized = tokenized.filter(lambda x: x["input_ids"] is not None)
    n_after = len(tokenized)
    if n_after < n_before:
        print(f"Dropped {n_before - n_after} example(s) with unreadable images "
              f"({n_after}/{n_before} remaining).")

    training_args = TrainingArguments(
        output_dir=args.output,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        bf16=True,
        gradient_checkpointing=True,   # trade compute for VRAM -- needed at this model
                                         # size + 4-bit base on a single consumer GPU
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",
    )

    trainer = Trainer(model=model, args=training_args, train_dataset=tokenized)
    trainer.train()
    model.save_pretrained(args.output)
    processor.save_pretrained(args.output)


if __name__ == "__main__":
    main()
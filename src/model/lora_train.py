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
    """Load and normalize an image to RGB, or return None if unreadable/unsupported."""
    try:
        im = Image.open(path)
        im = im.convert("RGB")
        im.load()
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


class VLMCollator:
    """Pads variable-length input_ids/labels to the batch max length and
    concatenates the vision tensors (pixel_values / image_grid_thw) that
    Qwen2-VL's processor produces. The default Trainer collator can't do
    this -- it assumes every example is already the same length.
    """

    def __init__(self, tokenizer):
        self.pad_id = tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = tokenizer.eos_token_id

    def __call__(self, features):
        max_len = max(len(f["input_ids"]) for f in features)

        input_ids = torch.full((len(features), max_len), self.pad_id, dtype=torch.long)
        labels = torch.full((len(features), max_len), -100, dtype=torch.long)
        attention_mask = torch.zeros((len(features), max_len), dtype=torch.long)

        for i, f in enumerate(features):
            ids = torch.tensor(f["input_ids"], dtype=torch.long)
            lbl = torch.tensor(f["labels"], dtype=torch.long)
            n = ids.shape[0]
            # left content, right-padded
            input_ids[i, :n] = ids
            labels[i, :n] = lbl
            attention_mask[i, :n] = 1

        batch = {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
        }

        # Qwen2-VL: pixel_values is (total_patches, dim) concatenated across
        # all images in the batch; image_grid_thw is (num_images, 3). Neither
        # has a per-example batch dim, so we concatenate rather than stack.
        if "pixel_values" in features[0] and features[0]["pixel_values"] is not None:
            batch["pixel_values"] = torch.cat(
                [torch.tensor(f["pixel_values"], dtype=torch.float32) for f in features], dim=0
            )
        if "image_grid_thw" in features[0] and features[0]["image_grid_thw"] is not None:
            batch["image_grid_thw"] = torch.cat(
                [torch.tensor(f["image_grid_thw"], dtype=torch.long) for f in features], dim=0
            )

        return batch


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
            return {"input_ids": None, "labels": None,
                     "pixel_values": None, "image_grid_thw": None}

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
            messages, tokenize=True, return_tensors="pt", add_generation_prompt=False,
            return_dict=True,
        )

        # inputs is a BatchFeature of tensors with a leading batch dim of 1
        # (since we built one conversation). Datasets/Arrow can only store
        # plain python lists, so squeeze the batch dim and convert to lists;
        # the collator above turns them back into tensors per-batch.
        input_ids = inputs["input_ids"][0].tolist()
        result = {
            "input_ids": input_ids,
            "labels": input_ids,  # causal LM: predict the same sequence shifted internally
            "pixel_values": inputs["pixel_values"].tolist() if "pixel_values" in inputs else None,
            "image_grid_thw": inputs["image_grid_thw"].tolist() if "image_grid_thw" in inputs else None,
        }
        return result

    tokenized = dataset.map(preprocess, remove_columns=dataset.column_names)

    n_before = len(tokenized)
    tokenized = tokenized.filter(lambda x: x["input_ids"] is not None)
    n_after = len(tokenized)
    if n_after < n_before:
        print(f"Dropped {n_before - n_after} example(s) with unreadable images "
              f"({n_after}/{n_before} remaining).")

    collator = VLMCollator(processor.tokenizer)

    training_args = TrainingArguments(
        output_dir=args.output,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized,
        data_collator=collator,
    )
    trainer.train()
    model.save_pretrained(args.output)
    processor.save_pretrained(args.output)


if __name__ == "__main__":
    main()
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
    produced by src/data/midv_loader.py. We do NOT load/process images here --
    only lightweight metadata goes into the Arrow-backed Dataset. Images are
    loaded and run through the processor lazily, per-batch, inside the collator.
    """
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
    """Builds a training batch from raw (image_path, fields) records.

    Loads each image, runs the processor's chat template once per example
    (so prompt/target lengths can differ), then pads input_ids/labels to the
    batch max length and concatenates the vision tensors. Bad/unreadable
    images are silently dropped from the batch (and skipped if that leaves
    the batch empty is handled by returning whatever remains).
    """

    def __init__(self, processor):
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.pad_id = self.tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = self.tokenizer.eos_token_id
        self.prompt = build_prompt(FIELD_SCHEMA)

    def __call__(self, examples):
        input_ids_list = []
        labels_list = []
        pixel_values_list = []
        grid_thw_list = []

        for ex in examples:
            image = load_image_safe(ex["image_path"])
            if image is None:
                continue  # drop bad rows at batch time instead of pre-filtering

            target = json.dumps(ex["fields"], ensure_ascii=False)
            messages = [
                {"role": "user", "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": self.prompt},
                ]},
                {"role": "assistant", "content": target},
            ]
            inputs = self.processor.apply_chat_template(
                messages, tokenize=True, return_tensors="pt",
                add_generation_prompt=False, return_dict=True,
            )

            ids = inputs["input_ids"][0]
            input_ids_list.append(ids)
            labels_list.append(ids.clone())
            pixel_values_list.append(inputs["pixel_values"])
            grid_thw_list.append(inputs["image_grid_thw"])

        if not input_ids_list:
            # Whole batch was unreadable images -- shouldn't normally happen,
            # but avoid crashing the training loop if it does.
            raise RuntimeError("All examples in this batch had unreadable images.")

        max_len = max(x.shape[0] for x in input_ids_list)
        batch_size = len(input_ids_list)

        input_ids = torch.full((batch_size, max_len), self.pad_id, dtype=torch.long)
        labels = torch.full((batch_size, max_len), -100, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)

        for i, (ids, lbl) in enumerate(zip(input_ids_list, labels_list)):
            n = ids.shape[0]
            input_ids[i, :n] = ids
            labels[i, :n] = lbl
            attention_mask[i, :n] = 1

        batch = {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            # Qwen2-VL flattens patches across all images in the batch --
            # concatenate rather than stack.
            "pixel_values": torch.cat(pixel_values_list, dim=0),
            "image_grid_thw": torch.cat(grid_thw_list, dim=0),
        }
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

    # Sanity check up front: report any unreadable images before training starts,
    # so a bad file doesn't silently shrink batches mid-run without you knowing.
    n_bad = 0
    for ex in dataset:
        if load_image_safe(ex["image_path"]) is None:
            n_bad += 1
    if n_bad:
        print(f"Warning: {n_bad}/{len(dataset)} image(s) failed to load and will be "
              f"skipped during training.")

    collator = VLMCollator(processor)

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
        remove_unused_columns=False,  # keep image_path/fields; our collator needs raw fields
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,       # raw dataset -- no .map() preprocessing needed
        data_collator=collator,
    )
    trainer.train()
    model.save_pretrained(args.output)
    processor.save_pretrained(args.output)


if __name__ == "__main__":
    main()
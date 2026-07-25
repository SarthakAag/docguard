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

MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"

# Field schema we're extracting -- extend per document type. Keeping this explicit
# (rather than free-form) is what makes downstream evaluation and fraud-scoring possible.
FIELD_SCHEMA = ["full_name", "date_of_birth", "document_number", "expiry_date",
                 "issuing_country", "address"]


def build_prompt(fields_present):
    schema_hint = ", ".join(FIELD_SCHEMA)
    return (
        "Extract the following fields from this identity document image and return "
        f"ONLY a JSON object with these keys: {schema_hint}. "
        "If a field is not visible, use null. Do not include any other text."
    )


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
        prompt = build_prompt(example["fields"])
        target = json.dumps(example["fields"], ensure_ascii=False)
        messages = [
            {"role": "user", "content": [
                {"type": "image", "image": example["image_path"]},
                {"type": "text", "text": prompt},
            ]},
            {"role": "assistant", "content": target},
        ]
        inputs = processor.apply_chat_template(
            messages, tokenize=True, return_tensors="pt", add_generation_prompt=False
        )
        return {"input_ids": inputs[0], "labels": inputs[0].clone()}

    tokenized = dataset.map(preprocess, remove_columns=dataset.column_names)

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

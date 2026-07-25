"""
Inference wrapper: loads base model + LoRA adapter, runs field extraction on a
single image, returns parsed JSON + a crude per-field confidence from generation
scores (used later by the fusion layer in src/api/main.py).
"""
import json
import re

import torch
from peft import PeftModel
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

from src.model.lora_train import MODEL_ID
from src.schema import FIELD_SCHEMA, build_prompt


class DocFieldExtractor:
    def __init__(self, adapter_path: str, device: str = "cuda"):
        self.processor = AutoProcessor.from_pretrained(adapter_path)
        base = Qwen2VLForConditionalGeneration.from_pretrained(
            MODEL_ID, torch_dtype=torch.bfloat16, device_map=device
        )
        self.model = PeftModel.from_pretrained(base, adapter_path)
        self.model.eval()

    @torch.no_grad()
    def extract(self, image_path: str) -> dict:
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image_path},
            {"type": "text", "text": build_prompt(FIELD_SCHEMA)},
        ]}]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
        ).to(self.model.device)

        output = self.model.generate(
            inputs, max_new_tokens=256, output_scores=True,
            return_dict_in_generate=True, do_sample=False,
        )
        text = self.processor.decode(output.sequences[0], skip_special_tokens=True)

        # average token probability as a coarse overall confidence signal
        scores = torch.stack(output.scores, dim=1)
        probs = torch.softmax(scores, dim=-1).max(dim=-1).values
        confidence = float(probs.mean())

        match = re.search(r"\{.*\}", text, re.DOTALL)
        fields = json.loads(match.group(0)) if match else {}
        return {"fields": fields, "confidence": confidence, "raw": text}
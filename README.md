# DocGuard-VLM

**Parameter-efficient Vision-Language Model for ID document field extraction + tamper/fraud detection.**

Built to mirror the exact problem surface HyperVerge works on: identity verification,
document intelligence, and fraud detection — using a LoRA-fine-tuned VLM instead of a
black-box OCR + rules pipeline.

## Why this project

Most OCR pipelines (Tesseract/EasyOCR + regex) break the moment a document layout shifts.
A VLM prompted for structured output generalizes across layouts (national IDs, passports,
driver's licenses) without hand-written parsers — but running a 7B+ VLM per verification
call is expensive. LoRA fine-tuning on a small open VLM gets you:

- Full-model-level accuracy on a narrow task (field extraction from ID documents)
- <1% of parameters trained → fast iteration, cheap to serve, easy to swap adapters per
  document type/country (exactly how a real identity-verification product would need to
  scale across geographies)
- A natural place to demonstrate CUDA/memory optimization (gradient checkpointing, 4-bit
  quantization via bitsandbytes, LoRA rank/alpha ablations)

Tamper detection is bolted on as a **second, independent signal** — this is deliberate.
In real fraud detection you never trust a single model; you want an ensemble of
weak-but-uncorrelated signals (VLM confidence/consistency + classical forensics) so a
single adversarial example can't fool the whole pipeline.

## Architecture

```
ID document image
      │
      ├──► LoRA-tuned VLM (base: Florence-2 / Qwen2-VL-2B / LLaVA-1.5-7B via 4-bit)
      │       → structured JSON: {name, dob, id_number, expiry, address, ...}
      │       → per-field confidence via token log-probs
      │
      ├──► Tamper detection module (classical CV, no training needed)
      │       → Error Level Analysis (ELA) for recompression artifacts
      │       → Copy-move forgery detection (ORB keypoint matching)
      │       → Font/spacing consistency check (stroke width variance per text region)
      │
      └──► Fusion layer → fraud_score (0-1) + extracted_fields + explanation
              │
              ▼
        FastAPI /verify endpoint → Postgres audit log (SQLAlchemy)
```

## Repo layout

```
src/
  model/        LoRA config, training loop, inference wrapper
  tamper/       ELA, copy-move detection, consistency checks
  api/          FastAPI service + Postgres logging
  data/         Dataset loader (MIDV-500/MIDV-2020 public ID document datasets)
scripts/        train.py, evaluate.py, quantize_and_export.py
notebooks/      EDA on MIDV dataset, error analysis
```

## Suggested dataset

[MIDV-500 / MIDV-2020](https://github.com/fcakyon/midv500) — 500/2020 video clips of
50 identity document types (mocked, not real PII) across 10 countries, with ground-truth
field annotations and pre-generated distortions (glare, blur, rotation). Perfect for both
the extraction task and for synthesizing "tampered" negatives (splice a field from doc A
into doc B, apply recompression) to train/eval the tamper module.

## What to build first (in order)

1. `src/data/midv_loader.py` — pull MIDV-500, normalize annotations into a field-extraction
   schema
2. `src/model/lora_train.py` — LoRA fine-tune a small VLM to emit JSON fields from image
3. `src/tamper/ela.py` + `copy_move.py` — classical forensics, no GPU needed, ships fast
4. `src/api/main.py` — FastAPI endpoint tying both together
5. `scripts/evaluate.py` — field-level accuracy (CER/WER), fraud detection AUC on
   synthetic tampered set

Steps 3–4 are demoable in a day with no training. Step 2 is the resume-differentiating
part — even a small ablation table (LoRA rank vs accuracy vs latency) is worth more on
a resume than "used an LLM for OCR."

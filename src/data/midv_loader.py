"""
Converts MIDV-500 (https://github.com/fcakyon/midv500) into the flat
annotations.jsonl format expected by src/model/lora_train.py.

MIDV-500 ships per-document-type folders with ground-truth quad coordinates and
ICAO/MRZ-style field annotations in per-frame JSON. This normalizes that into:
    {"image_path": "...", "fields": {"full_name": ..., "date_of_birth": ..., ...}}

Run once after downloading MIDV-500:
    python -m src.data.midv_loader --midv_root data/midv500_raw --out data/midv500_processed
"""
import argparse
import json
import os

from src.model.lora_train import FIELD_SCHEMA

# MIDV-500 field names -> our schema. Extend as you inspect the actual annotation
# format for each of the 50 document types (they aren't perfectly uniform).
FIELD_MAP = {
    "name": "full_name",
    "surname": "full_name",
    "birth_date": "date_of_birth",
    "doc_number": "document_number",
    "expiry_date": "expiry_date",
    "issuing_state_code": "issuing_country",
}


def normalize_record(raw_annotation: dict, image_path: str) -> dict:
    fields = {k: None for k in FIELD_SCHEMA}
    for raw_key, value in raw_annotation.items():
        mapped = FIELD_MAP.get(raw_key)
        if mapped:
            fields[mapped] = value
    return {"image_path": image_path, "fields": fields}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--midv_root", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, "annotations.jsonl")

    count = 0
    with open(out_path, "w") as out_f:
        for doc_type in sorted(os.listdir(args.midv_root)):
            doc_dir = os.path.join(args.midv_root, doc_type)
            ann_dir = os.path.join(doc_dir, "ground_truth")
            img_dir = os.path.join(doc_dir, "images")
            if not (os.path.isdir(ann_dir) and os.path.isdir(img_dir)):
                continue
            for ann_file in sorted(os.listdir(ann_dir)):
                with open(os.path.join(ann_dir, ann_file)) as f:
                    raw = json.load(f)
                image_path = os.path.join(img_dir, ann_file.replace(".json", ".jpg"))
                if not os.path.exists(image_path):
                    continue
                record = normalize_record(raw, image_path)
                out_f.write(json.dumps(record) + "\n")
                count += 1

    print(f"Wrote {count} records to {out_path}")


if __name__ == "__main__":
    main()

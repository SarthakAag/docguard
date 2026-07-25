"""
Field schema shared across the data loader, training script, and inference
wrapper. Kept dependency-free (no torch/transformers) so data-prep scripts can
run without installing the full training stack.
"""

FIELD_SCHEMA = ["full_name", "date_of_birth", "document_number", "expiry_date",
                "issuing_country", "address"]


def build_prompt(fields=None):
    schema_hint = ", ".join(fields or FIELD_SCHEMA)
    return (
        "Extract the following fields from this identity document image and return "
        f"ONLY a JSON object with these keys: {schema_hint}. "
        "If a field is not visible, use null. Do not include any other text."
    )
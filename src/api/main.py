"""
FastAPI service: single /verify endpoint that runs field extraction + both tamper
signals, fuses them into a fraud_score, and logs the result to Postgres for audit.

Run: uvicorn src.api.main:app --reload
"""
import os
import shutil
import uuid
from datetime import datetime

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel
from sqlalchemy import Column, DateTime, Float, String, create_engine, JSON
from sqlalchemy.orm import declarative_base, sessionmaker

from src.tamper.copy_move import copy_move_score
from src.tamper.ela import ela_anomaly_score

# --- lazy import: only load the (heavy) VLM if an adapter path is configured, so
# the tamper-only endpoints work without a GPU during local dev ---
ADAPTER_PATH = os.environ.get("DOCGUARD_ADAPTER_PATH")
_extractor = None


def get_extractor():
    global _extractor
    if _extractor is None:
        from src.model.infer import DocFieldExtractor
        _extractor = DocFieldExtractor(ADAPTER_PATH)
    return _extractor


DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///./docguard.db")
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()


class VerificationLog(Base):
    __tablename__ = "verification_logs"
    id = Column(String, primary_key=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    extracted_fields = Column(JSON)
    field_confidence = Column(Float)
    ela_score = Column(Float)
    copy_move_score = Column(Float)
    fraud_score = Column(Float)


Base.metadata.create_all(engine)

app = FastAPI(title="DocGuard-VLM", version="0.1.0")

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


class VerifyResponse(BaseModel):
    verification_id: str
    extracted_fields: dict
    field_confidence: float
    ela_score: float
    copy_move_score: float
    fraud_score: float
    flagged: bool


def fuse_scores(field_confidence: float, ela: float, copy_move: float) -> float:
    """Weighted fusion. Weights are a starting point -- in a real system these get
    calibrated against labeled fraud data (e.g. logistic regression over the three
    signals rather than hand-picked weights)."""
    tamper_signal = max(ela, copy_move)  # either forensic check firing is enough
    low_confidence_signal = 1.0 - field_confidence
    return round(0.6 * tamper_signal + 0.4 * low_confidence_signal, 3)


@app.post("/verify", response_model=VerifyResponse)
async def verify_document(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(400, "File must be an image")

    verification_id = str(uuid.uuid4())
    save_path = os.path.join(UPLOAD_DIR, f"{verification_id}_{file.filename}")
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        ela_result = ela_anomaly_score(save_path)
        cm_result = copy_move_score(save_path)

        if ADAPTER_PATH:
            extraction = get_extractor().extract(save_path)
        else:
            # placeholder so the API is fully testable without a trained adapter
            extraction = {"fields": {}, "confidence": 0.0}

        fraud_score = fuse_scores(
            extraction["confidence"], ela_result["score"], cm_result["score"]
        )

        session = SessionLocal()
        session.add(VerificationLog(
            id=verification_id,
            extracted_fields=extraction["fields"],
            field_confidence=extraction["confidence"],
            ela_score=ela_result["score"],
            copy_move_score=cm_result["score"],
            fraud_score=fraud_score,
        ))
        session.commit()
        session.close()

        return VerifyResponse(
            verification_id=verification_id,
            extracted_fields=extraction["fields"],
            field_confidence=extraction["confidence"],
            ela_score=ela_result["score"],
            copy_move_score=cm_result["score"],
            fraud_score=fraud_score,
            flagged=fraud_score > 0.5,
        )
    finally:
        os.remove(save_path)


@app.get("/health")
async def health():
    return {"status": "ok"}

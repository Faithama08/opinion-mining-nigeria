"""
Sentiment router — /api/v1/sentiment

Endpoints:
    GET  /summary      — overall sentiment distribution
    GET  /trend        — weekly sentiment over time
    GET  /by-bank      — sentiment breakdown per bank
    POST /predict      — classify a single review (live demo)
"""
from __future__ import annotations

from datetime import date
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from src.database.session import get_db
from src.database import crud
from src.preprocessing.cleaner import clean_text
from api.schemas import (
    SentimentSummary,
    SentimentTrend,
    SentimentTrendPoint,
    SentimentByBank,
    BankSentiment,
    PredictRequest,
    PredictResponse,
)

router = APIRouter(prefix="/sentiment", tags=["Sentiment"])


# ── GET /summary ──────────────────────────────────────────────────────────────
@router.get("/summary", response_model=SentimentSummary)
def get_summary(
    bank: Optional[str] = Query(None, description="Filter by bank name"),
    date_from: Optional[date] = Query(None, description="Start date YYYY-MM-DD"),
    date_to: Optional[date] = Query(None, description="End date YYYY-MM-DD"),
    db: Session = Depends(get_db),
):
    """
    Returns overall sentiment distribution counts and percentages.
    Optionally filtered by bank and/or date range.
    """
    data = crud.get_sentiment_summary(db, bank_name=bank, date_from=date_from, date_to=date_to)

    if data["total"] == 0:
        raise HTTPException(
            status_code=404,
            detail=f"No predictions found{' for bank: ' + bank if bank else ''}. Run inference.py first."
        )

    return SentimentSummary(
        **data,
        bank_name=bank,
        date_from=date_from,
        date_to=date_to,
    )


# ── GET /trend ────────────────────────────────────────────────────────────────
@router.get("/trend", response_model=SentimentTrend)
def get_trend(
    bank: Optional[str] = Query(None),
    date_from: Optional[date] = Query(None),
    date_to: Optional[date] = Query(None),
    db: Session = Depends(get_db),
):
    """
    Returns weekly sentiment counts over time.
    Each data point = one ISO week.
    """
    rows = crud.get_sentiment_trend(db, bank_name=bank, date_from=date_from, date_to=date_to)

    if not rows:
        raise HTTPException(
            status_code=404,
            detail="No trend data found. Reviews may not have date information."
        )

    return SentimentTrend(
        data=[SentimentTrendPoint(**row) for row in rows],
        bank_name=bank,
        date_from=date_from,
        date_to=date_to,
    )


# ── GET /by-bank ──────────────────────────────────────────────────────────────
@router.get("/by-bank", response_model=SentimentByBank)
def get_by_bank(db: Session = Depends(get_db)):
    """
    Returns sentiment breakdown for every bank side by side.
    Useful for the bank comparison dashboard page.
    """
    rows = crud.get_sentiment_by_bank(db)

    if not rows:
        raise HTTPException(
            status_code=404,
            detail="No bank sentiment data found. Run inference.py first."
        )

    return SentimentByBank(data=[BankSentiment(**row) for row in rows])


# ── POST /predict ─────────────────────────────────────────────────────────────
@router.post("/predict", response_model=PredictResponse)
def predict_single(body: PredictRequest):
    """
    Classify a single review text in real time.
    Used for the live demo input box on the dashboard.

    Note: loads the model on each request — fine for demo, not for production.
    For production, use a model registry with a persistent loaded model.
    """
    import torch
    from pathlib import Path
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from src.config import settings

    model_path = Path(settings.MODEL_PATH)
    if not model_path.exists() or not (model_path / "config.json").exists():
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Ensure models/best_model/ exists after training."
        )

    # Preprocess
    cleaned = clean_text(body.text)
    if cleaned is None:
        raise HTTPException(status_code=400, detail="Text too short after cleaning (< 10 characters).")

    # Predict
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_path))
    model.to(device)
    model.eval()

    ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}

    with torch.no_grad():
        encoded = tokenizer(cleaned, return_tensors="pt", truncation=True, max_length=128)
        encoded = {k: v.to(device) for k, v in encoded.items()}
        logits = model(**encoded).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
        pred_idx = int(probs.argmax())

    return PredictResponse(
        label=ID2LABEL[pred_idx],
        confidence=float(probs[pred_idx]),
        clean_text=cleaned,
    )

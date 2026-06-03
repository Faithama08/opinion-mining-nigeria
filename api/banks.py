"""
Banks router — /api/v1/banks

Endpoints:
    GET /                      — list all banks with review counts
    GET /{bank_name}/summary   — full sentiment + top clusters for one bank
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from src.database.session import get_db
from src.database import crud
from api.schemas import (
    BankList,
    BankListItem,
    BankDetailResponse,
    SentimentSummary,
    ClusterSummary,
)

router = APIRouter(prefix="/banks", tags=["Banks"])


# ── GET / ─────────────────────────────────────────────────────────────────────
@router.get("/", response_model=BankList)
def list_banks(db: Session = Depends(get_db)):
    """
    Returns all banks in the corpus with their total review counts,
    sorted alphabetically.
    """
    bank_names = crud.get_all_bank_names(db)

    if not bank_names:
        raise HTTPException(
            status_code=404,
            detail="No banks found. Run inference.py to populate the database."
        )

    items = [
        BankListItem(
            bank_name=name,
            review_count=crud.get_review_count(db, bank_name=name),
        )
        for name in bank_names
    ]

    return BankList(data=items)


# ── GET /{bank_name}/summary ──────────────────────────────────────────────────
@router.get("/{bank_name}/summary", response_model=BankDetailResponse)
def get_bank_summary(bank_name: str, db: Session = Depends(get_db)):
    """
    Returns full sentiment summary and top 5 issue clusters for a specific bank.
    bank_name is case-sensitive — use the exact name from GET /banks/.
    """
    # Validate bank exists
    all_banks = crud.get_all_bank_names(db)
    if bank_name not in all_banks:
        raise HTTPException(
            status_code=404,
            detail=f"Bank '{bank_name}' not found. "
                   f"Available banks: {all_banks}"
        )

    # Sentiment summary for this bank
    sentiment_data = crud.get_sentiment_summary(db, bank_name=bank_name)
    if sentiment_data["total"] == 0:
        raise HTTPException(
            status_code=404,
            detail=f"No predictions found for bank: {bank_name}"
        )

    sentiment = SentimentSummary(**sentiment_data, bank_name=bank_name)

    # Top 5 clusters for this bank (by review count)
    all_clusters = crud.get_all_clusters(db, bank_name=bank_name, min_size=0)
    top_clusters = [
        ClusterSummary(
            cluster_id=c["cluster_id"],
            label=c["label"],
            review_count=c["review_count"],
            top_keywords=c["top_keywords"],
        )
        for c in all_clusters[:5]
    ]

    return BankDetailResponse(
        bank_name=bank_name,
        sentiment=sentiment,
        top_clusters=top_clusters,
        review_count=sentiment_data["total"],
    )

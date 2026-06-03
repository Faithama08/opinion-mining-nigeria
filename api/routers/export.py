"""
Export router — /api/v1/export

Endpoints:
    GET /sentiment-summary   — sentiment summary as CSV download
    GET /clusters-summary    — all clusters as CSV download
"""
from __future__ import annotations

import csv
import io
from datetime import date
from typing import Optional

from fastapi import APIRouter, Depends, Query
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from src.database.session import get_db
from src.database import crud

router = APIRouter(prefix="/export", tags=["Export"])


def _csv_response(rows: list[dict], filename: str) -> StreamingResponse:
    """Helper — converts a list of dicts to a streaming CSV download response."""
    if not rows:
        output = io.StringIO()
        output.write("no data\n")
        output.seek(0)
        return StreamingResponse(
            iter([output.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename={filename}"},
        )

    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    output.seek(0)

    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


# ── GET /sentiment-summary ────────────────────────────────────────────────────
@router.get("/sentiment-summary")
def export_sentiment_summary(
    bank: Optional[str] = Query(None),
    date_from: Optional[date] = Query(None),
    date_to: Optional[date] = Query(None),
    db: Session = Depends(get_db),
):
    """
    Downloads sentiment summary as a CSV file.
    One row per bank with positive/negative/neutral counts and percentages.
    """
    rows = crud.get_sentiment_by_bank(db)

    # Apply bank filter if provided
    if bank:
        rows = [r for r in rows if r["bank"] == bank]

    # Flatten for CSV
    csv_rows = [
        {
            "bank": r["bank"],
            "total_reviews": r["total"],
            "positive": r["positive"],
            "negative": r["negative"],
            "neutral": r["neutral"],
            "pct_negative": r["pct_negative"],
        }
        for r in rows
    ]

    return _csv_response(csv_rows, "sentiment_summary.csv")


# ── GET /clusters-summary ─────────────────────────────────────────────────────
@router.get("/clusters-summary")
def export_clusters_summary(db: Session = Depends(get_db)):
    """
    Downloads all cluster summaries as a CSV file.
    One row per cluster with label, review count, and top keywords.
    """
    clusters = crud.get_all_clusters(db)

    csv_rows = [
        {
            "cluster_id": c["cluster_id"],
            "label": c["label"],
            "review_count": c["review_count"],
            "top_keywords": ", ".join(c["top_keywords"]),
        }
        for c in clusters
    ]

    return _csv_response(csv_rows, "clusters_summary.csv")

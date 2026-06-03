"""
CRUD helpers — all database reads and writes go through these functions.
No raw SQL anywhere else in the codebase. Use these in the API routers and scripts.
"""
from __future__ import annotations

import json
from datetime import date, datetime
from typing import Optional
from sqlalchemy.orm import Session
from sqlalchemy import func, and_, case

from src.database.models import Review, Prediction, Cluster, ClusterReview, ModelRun


# ═══════════════════════════════════════════════════════════════════════════════
# REVIEWS
# ═══════════════════════════════════════════════════════════════════════════════

def upsert_review(db: Session, review_data: dict) -> Review:
    """
    Insert a new review or skip if review_id already exists.
    review_data keys: review_id, bank_name, raw_text, clean_text,
                      star_rating (optional), review_date (optional date obj)
    """
    existing = db.query(Review).filter(Review.review_id == review_data["review_id"]).first()
    if existing:
        return existing
    review = Review(**review_data)
    db.add(review)
    db.commit()
    db.refresh(review)
    return review


def bulk_insert_reviews(db: Session, reviews: list[dict]) -> int:
    """
    Insert many reviews at once, skipping duplicates.
    Returns count of newly inserted rows.
    """
    existing_ids = {
        r[0] for r in db.query(Review.review_id).all()
    }
    new_reviews = [
        Review(**r) for r in reviews if r["review_id"] not in existing_ids
    ]
    if new_reviews:
        db.bulk_save_objects(new_reviews)
        db.commit()
    return len(new_reviews)


def get_all_bank_names(db: Session) -> list[str]:
    """Return sorted list of all unique bank names in the corpus."""
    rows = db.query(Review.bank_name).distinct().order_by(Review.bank_name).all()
    return [r[0] for r in rows]


def get_review_count(db: Session, bank_name: Optional[str] = None) -> int:
    q = db.query(func.count(Review.id))
    if bank_name:
        q = q.filter(Review.bank_name == bank_name)
    return q.scalar()


# ═══════════════════════════════════════════════════════════════════════════════
# PREDICTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def bulk_insert_predictions(db: Session, predictions: list[dict]) -> int:
    """
    Insert many predictions at once, skipping duplicates.
    predictions keys: review_id, sentiment_label, confidence, model_version
    """
    existing_ids = {
        r[0] for r in db.query(Prediction.review_id).all()
    }
    new_preds = [
        Prediction(**p) for p in predictions if p["review_id"] not in existing_ids
    ]
    if new_preds:
        db.bulk_save_objects(new_preds)
        db.commit()
    return len(new_preds)


def get_sentiment_summary(
    db: Session,
    bank_name: Optional[str] = None,
    date_from: Optional[date] = None,
    date_to: Optional[date] = None,
) -> dict:
    """
    Returns overall sentiment distribution counts and percentages.
    Filters by bank and/or date range if provided.
    """
    q = (
        db.query(Prediction.sentiment_label, func.count(Prediction.id))
        .join(Review, Review.review_id == Prediction.review_id)
    )
    if bank_name:
        q = q.filter(Review.bank_name == bank_name)
    if date_from:
        q = q.filter(Review.review_date >= date_from)
    if date_to:
        q = q.filter(Review.review_date <= date_to)

    rows = q.group_by(Prediction.sentiment_label).all()
    counts = {label: count for label, count in rows}

    total = sum(counts.values())
    positive = counts.get("positive", 0)
    negative = counts.get("negative", 0)
    neutral = counts.get("neutral", 0)

    return {
        "total": total,
        "positive": positive,
        "negative": negative,
        "neutral": neutral,
        "pct_positive": round(positive / total * 100, 1) if total else 0,
        "pct_negative": round(negative / total * 100, 1) if total else 0,
        "pct_neutral": round(neutral / total * 100, 1) if total else 0,
    }


def get_sentiment_trend(
    db: Session,
    bank_name: Optional[str] = None,
    date_from: Optional[date] = None,
    date_to: Optional[date] = None,
) -> list[dict]:
    """
    Weekly sentiment counts over time.
    Returns list of {week, positive, negative, neutral}.
    """
    # SQLite week: strftime('%Y-%W', date)  |  PostgreSQL: date_trunc('week', date)
    from sqlalchemy import text

    is_sqlite = "sqlite" in str(db.bind.url)
    week_expr = (
        func.strftime("%Y-%W", Review.review_date)
        if is_sqlite
        else func.to_char(func.date_trunc("week", Review.review_date), "YYYY-WW")
    )

    q = (
        db.query(
            week_expr.label("week"),
            func.sum(case((Prediction.sentiment_label == "positive", 1), else_=0)).label("positive"),
            func.sum(case((Prediction.sentiment_label == "negative", 1), else_=0)).label("negative"),
            func.sum(case((Prediction.sentiment_label == "neutral", 1), else_=0)).label("neutral"),
        )
        .join(Review, Review.review_id == Prediction.review_id)
        .filter(Review.review_date.isnot(None))
    )
    if bank_name:
        q = q.filter(Review.bank_name == bank_name)
    if date_from:
        q = q.filter(Review.review_date >= date_from)
    if date_to:
        q = q.filter(Review.review_date <= date_to)

    rows = q.group_by("week").order_by("week").all()
    return [
        {"week": r.week, "positive": r.positive, "negative": r.negative, "neutral": r.neutral}
        for r in rows
    ]


def get_sentiment_by_bank(db: Session) -> list[dict]:
    """Sentiment breakdown for every bank side by side."""
    q = (
        db.query(
            Review.bank_name,
            func.sum(case((Prediction.sentiment_label == "positive", 1), else_=0)).label("positive"),
            func.sum(case((Prediction.sentiment_label == "negative", 1), else_=0)).label("negative"),
            func.sum(case((Prediction.sentiment_label == "neutral", 1), else_=0)).label("neutral"),
            func.count(Prediction.id).label("total"),
        )
        .join(Review, Review.review_id == Prediction.review_id)
        .group_by(Review.bank_name)
        .order_by(Review.bank_name)
    )
    rows = q.all()
    return [
        {
            "bank": r.bank_name,
            "positive": r.positive,
            "negative": r.negative,
            "neutral": r.neutral,
            "total": r.total,
            "pct_negative": round(r.negative / r.total * 100, 1) if r.total else 0,
        }
        for r in rows
    ]


# ═══════════════════════════════════════════════════════════════════════════════
# CLUSTERS
# ═══════════════════════════════════════════════════════════════════════════════

def upsert_cluster(db: Session, cluster_data: dict) -> Cluster:
    """Insert or update a cluster row."""
    existing = (
        db.query(Cluster)
        .filter(
            Cluster.cluster_id == cluster_data["cluster_id"],
            Cluster.model_run_id == cluster_data["model_run_id"],
        )
        .first()
    )
    if existing:
        for k, v in cluster_data.items():
            setattr(existing, k, v)
        db.commit()
        return existing
    cluster = Cluster(**cluster_data)
    db.add(cluster)
    db.commit()
    db.refresh(cluster)
    return cluster


def bulk_insert_cluster_reviews(db: Session, memberships: list[dict]) -> int:
    """
    Insert cluster-review mappings.
    memberships keys: review_id, cluster_id, is_representative
    """
    existing = {
        (r.review_id, r.cluster_id)
        for r in db.query(ClusterReview.review_id, ClusterReview.cluster_id).all()
    }
    new = [
        ClusterReview(**m)
        for m in memberships
        if (m["review_id"], m["cluster_id"]) not in existing
    ]
    if new:
        db.bulk_save_objects(new)
        db.commit()
    return len(new)


def get_all_clusters(
    db: Session,
    bank_name: Optional[str] = None,
    min_size: int = 0,
) -> list[dict]:
    """
    All clusters (excluding noise cluster -1), sorted by review_count desc.
    """
    q = (
        db.query(Cluster)
        .filter(Cluster.cluster_id != -1)
        .filter(Cluster.review_count >= min_size)
        .order_by(Cluster.review_count.desc())
    )
    clusters = q.all()
    result = []
    for c in clusters:
        keywords = json.loads(c.top_keywords) if c.top_keywords else []
        result.append({
            "cluster_id": c.cluster_id,
            "label": c.label,
            "review_count": c.review_count,
            "top_keywords": keywords,
            "model_run_id": c.model_run_id,
        })
    return result


def get_cluster_reviews(
    db: Session,
    cluster_id: int,
    limit: int = 20,
) -> list[dict]:
    """Reviews belonging to a cluster. Representatives first."""
    rows = (
        db.query(Review, Prediction, ClusterReview)
        .join(ClusterReview, ClusterReview.review_id == Review.review_id)
        .join(Prediction, Prediction.review_id == Review.review_id)
        .filter(ClusterReview.cluster_id == cluster_id)
        .order_by(ClusterReview.is_representative.desc())
        .limit(limit)
        .all()
    )
    return [
        {
            "review_id": r.review_id,
            "bank_name": r.bank_name,
            "raw_text": r.raw_text,
            "sentiment_label": p.sentiment_label,
            "confidence": p.confidence,
            "star_rating": r.star_rating,
            "review_date": r.review_date.isoformat() if r.review_date else None,
            "is_representative": cr.is_representative,
        }
        for r, p, cr in rows
    ]


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL RUNS
# ═══════════════════════════════════════════════════════════════════════════════

def log_model_run(db: Session, run_data: dict) -> ModelRun:
    """Record a training/inference/clustering run."""
    run = ModelRun(**run_data)
    db.add(run)
    db.commit()
    db.refresh(run)
    return run

"""
Clusters router — /api/v1/clusters

Endpoints:
    GET /             — all clusters sorted by size
    GET /trend        — weekly volume for a specific cluster
    GET /{cluster_id}/reviews  — reviews inside a cluster (with drill-down)
"""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from sqlalchemy import text

from src.database.session import get_db
from src.database import crud
from api.schemas import (
    ClusterList,
    ClusterSummary,
    ClusterDetail,
    ClusterReview,
    ClusterTrend,
    ClusterTrendPoint,
)

router = APIRouter(prefix="/clusters", tags=["Clusters"])


# ── GET / ─────────────────────────────────────────────────────────────────────
@router.get("/", response_model=ClusterList)
def list_clusters(
    bank: Optional[str] = Query(None, description="Filter clusters by bank name"),
    min_size: int = Query(0, ge=0, description="Minimum number of reviews in cluster"),
    db: Session = Depends(get_db),
):
    """
    Returns all issue clusters (noise cluster -1 excluded),
    sorted by review count descending.
    """
    clusters = crud.get_all_clusters(db, bank_name=bank, min_size=min_size)

    return ClusterList(
        data=[
            ClusterSummary(
                cluster_id=c["cluster_id"],
                label=c["label"],
                review_count=c["review_count"],
                top_keywords=c["top_keywords"],
            )
            for c in clusters
        ],
        total=len(clusters),
    )


# ── GET /trend ────────────────────────────────────────────────────────────────
@router.get("/trend", response_model=ClusterTrend)
def get_cluster_trend(
    cluster_id: int = Query(..., description="The cluster_id to get trend for"),
    db: Session = Depends(get_db),
):
    """
    Returns weekly review count for a specific cluster over time.
    Uses review_date from the reviews table.
    """
    is_sqlite = "sqlite" in str(db.bind.url)
    week_expr = (
        "strftime('%Y-%W', r.review_date)"
        if is_sqlite
        else "to_char(date_trunc('week', r.review_date), 'YYYY-WW')"
    )

    rows = db.execute(
        text(f"""
            SELECT
                {week_expr} AS week,
                :cluster_id AS cluster_id,
                COUNT(*) AS cnt
            FROM cluster_reviews cr
            JOIN reviews r ON r.review_id = cr.review_id
            WHERE cr.cluster_id = :cluster_id
              AND r.review_date IS NOT NULL
            GROUP BY week
            ORDER BY week
        """),
        {"cluster_id": cluster_id},
    ).fetchall()

    if not rows:
        raise HTTPException(
            status_code=404,
            detail=f"No trend data found for cluster_id={cluster_id}. "
                   "Reviews may not have date information."
        )

    return ClusterTrend(
        cluster_id=cluster_id,
        data=[
            ClusterTrendPoint(week=row[0], cluster_id=row[1], count=row[2])
            for row in rows
        ],
    )


# ── GET /{cluster_id}/reviews ─────────────────────────────────────────────────
@router.get("/{cluster_id}/reviews", response_model=ClusterDetail)
def get_cluster_reviews(
    cluster_id: int,
    limit: int = Query(20, ge=1, le=100, description="Max reviews to return"),
    db: Session = Depends(get_db),
):
    """
    Returns representative and sample reviews for a cluster,
    plus cluster metadata (label, keywords, count).
    """
    # Fetch cluster metadata
    from src.database.models import Cluster
    cluster = (
        db.query(Cluster)
        .filter(Cluster.cluster_id == cluster_id, Cluster.cluster_id != -1)
        .first()
    )
    if not cluster:
        raise HTTPException(
            status_code=404,
            detail=f"Cluster {cluster_id} not found."
        )

    import json
    keywords = json.loads(cluster.top_keywords) if cluster.top_keywords else []
    reviews_raw = crud.get_cluster_reviews(db, cluster_id=cluster_id, limit=limit)

    return ClusterDetail(
        cluster_id=cluster_id,
        label=cluster.label,
        top_keywords=keywords,
        review_count=cluster.review_count,
        reviews=[ClusterReview(**r) for r in reviews_raw],
    )

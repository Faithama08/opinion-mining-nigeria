"""
Pydantic schemas — defines the exact shape of every API request and response.
Import these in routers and use as FastAPI response_model= parameter.
"""
from __future__ import annotations

from datetime import date
from typing import Optional
from pydantic import BaseModel, Field


# ══════════════════════════════════════════════════════════════════════════════
# Shared / common
# ══════════════════════════════════════════════════════════════════════════════

class HealthResponse(BaseModel):
    status: str = "ok"
    version: str
    db_connected: bool


# ══════════════════════════════════════════════════════════════════════════════
# Sentiment schemas
# ══════════════════════════════════════════════════════════════════════════════

class SentimentSummary(BaseModel):
    """Overall sentiment distribution — /api/v1/sentiment/summary"""
    total: int
    positive: int
    negative: int
    neutral: int
    pct_positive: float = Field(..., description="Percentage positive, 0–100")
    pct_negative: float = Field(..., description="Percentage negative, 0–100")
    pct_neutral: float = Field(..., description="Percentage neutral, 0–100")
    bank_name: Optional[str] = None
    date_from: Optional[date] = None
    date_to: Optional[date] = None


class SentimentTrendPoint(BaseModel):
    """One data point in a weekly sentiment trend series."""
    week: str = Field(..., description="ISO week string e.g. '2024-03'")
    positive: int
    negative: int
    neutral: int


class SentimentTrend(BaseModel):
    """Weekly sentiment time series — /api/v1/sentiment/trend"""
    data: list[SentimentTrendPoint]
    bank_name: Optional[str] = None
    date_from: Optional[date] = None
    date_to: Optional[date] = None


class BankSentiment(BaseModel):
    """Sentiment breakdown for a single bank."""
    bank: str
    positive: int
    negative: int
    neutral: int
    total: int
    pct_negative: float


class SentimentByBank(BaseModel):
    """All banks compared side by side — /api/v1/sentiment/by-bank"""
    data: list[BankSentiment]


class PredictRequest(BaseModel):
    """Request body for single-review prediction — POST /api/v1/sentiment/predict"""
    text: str = Field(..., min_length=5, max_length=2000, description="Review text to classify")


class PredictResponse(BaseModel):
    """Response for single-review prediction."""
    label: str = Field(..., description="predicted sentiment: positive | negative | neutral")
    confidence: float = Field(..., ge=0.0, le=1.0)
    clean_text: str = Field(..., description="text after preprocessing pipeline")


# ══════════════════════════════════════════════════════════════════════════════
# Cluster schemas
# ══════════════════════════════════════════════════════════════════════════════

class ClusterSummary(BaseModel):
    """One cluster row in the cluster list — /api/v1/clusters/"""
    cluster_id: int
    label: str
    review_count: int
    top_keywords: list[str]


class ClusterList(BaseModel):
    """All clusters — /api/v1/clusters/"""
    data: list[ClusterSummary]
    total: int


class ClusterReview(BaseModel):
    """One review inside a cluster drill-down."""
    review_id: str
    bank_name: str
    raw_text: str
    sentiment_label: str
    confidence: float
    star_rating: Optional[int] = None
    review_date: Optional[str] = None
    is_representative: bool


class ClusterDetail(BaseModel):
    """Cluster drill-down with reviews — /api/v1/clusters/{cluster_id}/reviews"""
    cluster_id: int
    label: str
    top_keywords: list[str]
    review_count: int
    reviews: list[ClusterReview]


class ClusterTrendPoint(BaseModel):
    """One data point for a cluster's weekly volume."""
    week: str
    cluster_id: int
    count: int


class ClusterTrend(BaseModel):
    """Cluster weekly volume — /api/v1/clusters/trend"""
    data: list[ClusterTrendPoint]
    cluster_id: int


# ══════════════════════════════════════════════════════════════════════════════
# Bank schemas
# ══════════════════════════════════════════════════════════════════════════════

class BankListItem(BaseModel):
    """One item in the bank list."""
    bank_name: str
    review_count: int


class BankList(BaseModel):
    """All banks — /api/v1/banks/"""
    data: list[BankListItem]


class BankDetailResponse(BaseModel):
    """Full summary for one bank — /api/v1/banks/{bank_name}/summary"""
    bank_name: str
    sentiment: SentimentSummary
    top_clusters: list[ClusterSummary]
    review_count: int

"""
API integration tests.
Uses FastAPI's TestClient with an in-memory SQLite database —
no real model or data needed.

Run: pytest tests/test_api.py -v
"""
from __future__ import annotations

import json
import sys
from datetime import date, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.database.models import Base, Review, Prediction, Cluster, ClusterReview
from src.database.session import get_db
from api.main import app

# ── In-memory test database ───────────────────────────────────────────────────
TEST_DB_URL = "sqlite:///:memory:"
test_engine = create_engine(TEST_DB_URL, connect_args={"check_same_thread": False})
TestSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)


def override_get_db():
    db = TestSessionLocal()
    try:
        yield db
    finally:
        db.close()


app.dependency_overrides[get_db] = override_get_db


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def client():
    """Create tables and seed test data once for the entire module."""
    Base.metadata.create_all(bind=test_engine)
    _seed_test_data()
    with TestClient(app) as c:
        yield c
    Base.metadata.drop_all(bind=test_engine)


def _seed_test_data():
    """Insert minimal realistic test data into the in-memory DB."""
    db = TestSessionLocal()

    banks = ["GTBank", "Access Bank", "UBA"]
    review_idx = 0

    for bank in banks:
        for sentiment in ["positive", "negative", "neutral"]:
            count = {"positive": 4, "negative": 6, "neutral": 2}[sentiment]
            for i in range(count):
                review_id = f"rev_{bank[:3].lower()}_{sentiment[:3]}_{i:03d}"
                review = Review(
                    review_id=review_id,
                    bank_name=bank,
                    raw_text=f"Sample {sentiment} review {i} for {bank}",
                    clean_text=f"sample {sentiment} review {i} for {bank}",
                    star_rating=5 if sentiment == "positive" else 1 if sentiment == "negative" else 3,
                    review_date=date(2024, (review_idx % 12) + 1, 1),
                    created_at=datetime.utcnow(),
                )
                db.add(review)
                pred = Prediction(
                    review_id=review_id,
                    sentiment_label=sentiment,
                    confidence=0.92,
                    model_version="afroberta-v1",
                )
                db.add(pred)
                review_idx += 1

    # Clusters
    for c_id, label, keywords, count in [
        (0, "OTP failures", json.dumps(["otp", "code", "receive", "failed", "wait"]), 15),
        (1, "App crashes", json.dumps(["app", "crash", "open", "load", "error"]), 10),
        (2, "Transfer delays", json.dumps(["transfer", "delay", "pending", "slow", "stuck"]), 8),
    ]:
        cluster = Cluster(
            cluster_id=c_id,
            label=label,
            top_keywords=keywords,
            review_count=count,
            model_run_id="test-run-001",
        )
        db.add(cluster)

    # Add some cluster_reviews (map negative GTBank reviews to cluster 0)
    gtbank_neg_ids = [f"rev_GTB_neg_{i:03d}" for i in range(6)]
    for i, rid in enumerate(gtbank_neg_ids):
        db.add(ClusterReview(
            review_id=rid,
            cluster_id=0,
            is_representative=(i < 2),
        ))

    db.commit()
    db.close()


# ══════════════════════════════════════════════════════════════════════════════
# Health
# ══════════════════════════════════════════════════════════════════════════════

class TestHealth:
    def test_health_returns_200(self, client):
        r = client.get("/health")
        assert r.status_code == 200

    def test_health_response_shape(self, client):
        r = client.get("/health")
        data = r.json()
        assert "status" in data
        assert "db_connected" in data
        assert data["status"] == "ok"
        assert data["db_connected"] is True


# ══════════════════════════════════════════════════════════════════════════════
# Sentiment — /api/v1/sentiment
# ══════════════════════════════════════════════════════════════════════════════

class TestSentimentSummary:
    def test_summary_returns_200(self, client):
        r = client.get("/api/v1/sentiment/summary")
        assert r.status_code == 200

    def test_summary_has_required_fields(self, client):
        r = client.get("/api/v1/sentiment/summary")
        data = r.json()
        for key in ["total", "positive", "negative", "neutral", "pct_positive", "pct_negative", "pct_neutral"]:
            assert key in data, f"Missing key: {key}"

    def test_summary_counts_are_positive(self, client):
        r = client.get("/api/v1/sentiment/summary")
        data = r.json()
        assert data["total"] > 0
        assert data["negative"] > 0
        assert data["positive"] > 0

    def test_summary_counts_add_up(self, client):
        r = client.get("/api/v1/sentiment/summary")
        data = r.json()
        assert data["positive"] + data["negative"] + data["neutral"] == data["total"]

    def test_summary_percentages_sum_to_100(self, client):
        r = client.get("/api/v1/sentiment/summary")
        data = r.json()
        total_pct = data["pct_positive"] + data["pct_negative"] + data["pct_neutral"]
        assert abs(total_pct - 100.0) < 0.2   # allow small float rounding

    def test_summary_filter_by_bank(self, client):
        r = client.get("/api/v1/sentiment/summary?bank=GTBank")
        assert r.status_code == 200
        data = r.json()
        assert data["bank_name"] == "GTBank"
        assert data["total"] > 0

    def test_summary_unknown_bank_returns_404(self, client):
        r = client.get("/api/v1/sentiment/summary?bank=FakeBank99")
        assert r.status_code == 404


class TestSentimentByBank:
    def test_by_bank_returns_200(self, client):
        r = client.get("/api/v1/sentiment/by-bank")
        assert r.status_code == 200

    def test_by_bank_has_data_array(self, client):
        r = client.get("/api/v1/sentiment/by-bank")
        data = r.json()
        assert "data" in data
        assert isinstance(data["data"], list)
        assert len(data["data"]) == 3   # GTBank, Access Bank, UBA

    def test_by_bank_each_item_has_required_fields(self, client):
        r = client.get("/api/v1/sentiment/by-bank")
        item = r.json()["data"][0]
        for key in ["bank", "positive", "negative", "neutral", "total", "pct_negative"]:
            assert key in item

    def test_by_bank_pct_negative_is_float(self, client):
        r = client.get("/api/v1/sentiment/by-bank")
        for item in r.json()["data"]:
            assert isinstance(item["pct_negative"], float)
            assert 0.0 <= item["pct_negative"] <= 100.0


# ══════════════════════════════════════════════════════════════════════════════
# Clusters — /api/v1/clusters
# ══════════════════════════════════════════════════════════════════════════════

class TestClusterList:
    def test_clusters_returns_200(self, client):
        r = client.get("/api/v1/clusters/")
        assert r.status_code == 200

    def test_clusters_has_data_and_total(self, client):
        r = client.get("/api/v1/clusters/")
        data = r.json()
        assert "data" in data
        assert "total" in data
        assert data["total"] == len(data["data"])

    def test_clusters_each_has_required_fields(self, client):
        r = client.get("/api/v1/clusters/")
        for item in r.json()["data"]:
            for key in ["cluster_id", "label", "review_count", "top_keywords"]:
                assert key in item

    def test_clusters_keywords_is_list(self, client):
        r = client.get("/api/v1/clusters/")
        for item in r.json()["data"]:
            assert isinstance(item["top_keywords"], list)

    def test_clusters_min_size_filter(self, client):
        r_all = client.get("/api/v1/clusters/")
        r_filtered = client.get("/api/v1/clusters/?min_size=12")
        assert len(r_filtered.json()["data"]) <= len(r_all.json()["data"])

    def test_clusters_noise_not_in_list(self, client):
        r = client.get("/api/v1/clusters/")
        ids = [item["cluster_id"] for item in r.json()["data"]]
        assert -1 not in ids


class TestClusterDetail:
    def test_cluster_reviews_returns_200(self, client):
        r = client.get("/api/v1/clusters/0/reviews")
        assert r.status_code == 200

    def test_cluster_reviews_has_reviews_list(self, client):
        r = client.get("/api/v1/clusters/0/reviews")
        data = r.json()
        assert "reviews" in data
        assert isinstance(data["reviews"], list)
        assert len(data["reviews"]) > 0

    def test_cluster_reviews_has_metadata(self, client):
        r = client.get("/api/v1/clusters/0/reviews")
        data = r.json()
        assert "cluster_id" in data
        assert "label" in data
        assert "top_keywords" in data
        assert "review_count" in data

    def test_cluster_reviews_each_has_required_fields(self, client):
        r = client.get("/api/v1/clusters/0/reviews")
        for review in r.json()["reviews"]:
            for key in ["review_id", "bank_name", "raw_text", "sentiment_label", "is_representative"]:
                assert key in review

    def test_cluster_unknown_id_returns_404(self, client):
        r = client.get("/api/v1/clusters/9999/reviews")
        assert r.status_code == 404

    def test_cluster_limit_param(self, client):
        r = client.get("/api/v1/clusters/0/reviews?limit=2")
        assert r.status_code == 200
        assert len(r.json()["reviews"]) <= 2


# ══════════════════════════════════════════════════════════════════════════════
# Banks — /api/v1/banks
# ══════════════════════════════════════════════════════════════════════════════

class TestBankList:
    def test_banks_returns_200(self, client):
        r = client.get("/api/v1/banks/")
        assert r.status_code == 200

    def test_banks_has_3_banks(self, client):
        r = client.get("/api/v1/banks/")
        assert len(r.json()["data"]) == 3

    def test_banks_each_has_required_fields(self, client):
        r = client.get("/api/v1/banks/")
        for item in r.json()["data"]:
            assert "bank_name" in item
            assert "review_count" in item
            assert item["review_count"] > 0


class TestBankSummary:
    def test_bank_summary_returns_200(self, client):
        r = client.get("/api/v1/banks/GTBank/summary")
        assert r.status_code == 200

    def test_bank_summary_has_sentiment(self, client):
        r = client.get("/api/v1/banks/GTBank/summary")
        data = r.json()
        assert "sentiment" in data
        assert data["sentiment"]["total"] > 0

    def test_bank_summary_has_top_clusters(self, client):
        r = client.get("/api/v1/banks/GTBank/summary")
        data = r.json()
        assert "top_clusters" in data
        assert isinstance(data["top_clusters"], list)

    def test_bank_summary_unknown_bank_404(self, client):
        r = client.get("/api/v1/banks/FakeBank/summary")
        assert r.status_code == 404

    def test_bank_summary_bank_name_matches(self, client):
        r = client.get("/api/v1/banks/UBA/summary")
        assert r.json()["bank_name"] == "UBA"


# ══════════════════════════════════════════════════════════════════════════════
# Export — /api/v1/export
# ══════════════════════════════════════════════════════════════════════════════

class TestExport:
    def test_sentiment_export_returns_csv(self, client):
        r = client.get("/api/v1/export/sentiment-summary")
        assert r.status_code == 200
        assert "text/csv" in r.headers["content-type"]

    def test_sentiment_export_has_header_row(self, client):
        r = client.get("/api/v1/export/sentiment-summary")
        lines = r.text.strip().split("\n")
        assert "bank" in lines[0]
        assert "total_reviews" in lines[0]

    def test_clusters_export_returns_csv(self, client):
        r = client.get("/api/v1/export/clusters-summary")
        assert r.status_code == 200
        assert "text/csv" in r.headers["content-type"]

    def test_clusters_export_has_content(self, client):
        r = client.get("/api/v1/export/clusters-summary")
        lines = r.text.strip().split("\n")
        # Header + at least one data row
        assert len(lines) >= 2
        assert "cluster_id" in lines[0]
        assert "label" in lines[0]

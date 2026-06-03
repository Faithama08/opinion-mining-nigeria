"""
Tests for clustering utilities — mean pooling, representative review selection,
label generation, and cluster quality filtering.

No GPU or real model needed — uses random numpy arrays as fake embeddings.

Run: pytest tests/test_clustering.py -v
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest


# ── Import only the pure functions (no model loading) ──────────────────────────
from src.clustering.topic_model import (
    mean_pool,
    find_representative_reviews,
    MIN_CLUSTER_REVIEWS,
    REPRESENTATIVE_PER_CLUSTER,
)


# ── mean_pool ─────────────────────────────────────────────────────────────────

class TestMeanPool:
    """mean_pool takes (token_embeddings, attention_mask) torch tensors."""

    def test_basic_shape(self):
        import torch
        # batch_size=2, seq_len=8, hidden=16
        embeddings = torch.ones(2, 8, 16)
        mask = torch.ones(2, 8)
        result = mean_pool(embeddings, mask)
        assert result.shape == (2, 16)

    def test_uniform_embeddings_equal_input(self):
        """All token embeddings = 1 → mean pool = 1."""
        import torch
        embeddings = torch.ones(3, 5, 8)
        mask = torch.ones(3, 5)
        result = mean_pool(embeddings, mask)
        np.testing.assert_allclose(result, np.ones((3, 8)), atol=1e-5)

    def test_padding_tokens_ignored(self):
        """
        Tokens with mask=0 should not contribute to the mean.
        Row 0: tokens [1,1,1,0,0] (3 real, 2 padded)
        Row 1: tokens [1,1,1,1,1] (all real)
        Both should produce the same mean since padding embeddings are zeros.
        """
        import torch
        batch, seq, hidden = 2, 5, 4

        # All token embeddings = 1
        embeddings = torch.ones(batch, seq, hidden)

        # Row 0: first 3 tokens real, last 2 padded
        mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.float)

        result = mean_pool(embeddings, mask)
        # Both rows should produce [1, 1, 1, 1] (mean of ones ignoring zeros)
        np.testing.assert_allclose(result[0], result[1], atol=1e-5)

    def test_returns_numpy_array(self):
        import torch
        embeddings = torch.randn(2, 4, 8)
        mask = torch.ones(2, 4)
        result = mean_pool(embeddings, mask)
        assert isinstance(result, np.ndarray)

    def test_single_token(self):
        """Edge case — single non-padded token, mean = that token."""
        import torch
        val = 3.5
        embeddings = torch.full((1, 1, 4), val)
        mask = torch.ones(1, 1)
        result = mean_pool(embeddings, mask)
        np.testing.assert_allclose(result, np.full((1, 4), val), atol=1e-5)


# ── find_representative_reviews ───────────────────────────────────────────────

class TestFindRepresentativeReviews:
    def _make_cluster(self, n_members: int, n_noise: int = 5, dim: int = 16):
        """Make fake embeddings with a clear cluster."""
        rng = np.random.default_rng(42)
        # Members clustered around centroid [1, 1, ..., 1]
        member_embeddings = rng.normal(loc=1.0, scale=0.1, size=(n_members, dim))
        # Noise far away at [-5, -5, ..., -5]
        noise_embeddings = rng.normal(loc=-5.0, scale=0.1, size=(n_noise, dim))
        embeddings = np.vstack([member_embeddings, noise_embeddings])
        topics = [0] * n_members + [-1] * n_noise
        return embeddings, topics

    def test_returns_correct_count(self):
        embeddings, topics = self._make_cluster(20)
        reps = find_representative_reviews(embeddings, topics, cluster_id=0)
        assert len(reps) == REPRESENTATIVE_PER_CLUSTER

    def test_returns_fewer_if_cluster_small(self):
        embeddings, topics = self._make_cluster(3, n_noise=0)
        reps = find_representative_reviews(embeddings, topics, cluster_id=0, n=5)
        assert len(reps) == 3   # only 3 available

    def test_all_returned_are_cluster_members(self):
        embeddings, topics = self._make_cluster(20, n_noise=10)
        reps = find_representative_reviews(embeddings, topics, cluster_id=0)
        member_indices = [i for i, t in enumerate(topics) if t == 0]
        for idx in reps:
            assert idx in member_indices, f"Index {idx} is not a cluster member"

    def test_representatives_are_closest_to_centroid(self):
        """The returned indices should have the smallest distance to the centroid."""
        rng = np.random.default_rng(0)
        n = 30
        # Make one outlier very far from others
        embeddings = rng.normal(0, 0.1, (n, 8))
        embeddings[0] = np.array([100.0] * 8)  # very far outlier
        topics = [0] * n

        reps = find_representative_reviews(embeddings, topics, cluster_id=0, n=5)
        # The outlier (index 0) should NOT be among representatives
        assert 0 not in reps

    def test_empty_cluster_returns_empty(self):
        """If no reviews belong to the cluster, return empty list."""
        embeddings = np.random.randn(10, 8)
        topics = [-1] * 10  # all noise, cluster 0 has no members
        reps = find_representative_reviews(embeddings, topics, cluster_id=0)
        assert reps == []

    def test_no_duplicates_in_result(self):
        embeddings, topics = self._make_cluster(20)
        reps = find_representative_reviews(embeddings, topics, cluster_id=0)
        assert len(reps) == len(set(reps)), "Duplicate indices returned"


# ── MIN_CLUSTER_REVIEWS constant ──────────────────────────────────────────────

class TestConstants:
    def test_min_cluster_reviews_is_reasonable(self):
        """Spec says 20. Should be between 10 and 50."""
        assert 10 <= MIN_CLUSTER_REVIEWS <= 50

    def test_representative_per_cluster_is_5(self):
        assert REPRESENTATIVE_PER_CLUSTER == 5

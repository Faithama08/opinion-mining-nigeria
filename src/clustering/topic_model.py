"""
Issue cluster discovery pipeline (Step 8 of the data flow).

Loads all negative reviews from the database, generates sentence embeddings
using the saved transformer model, runs UMAP + HDBSCAN + BERTopic to find
recurring complaint themes, then writes cluster results back to the database.

Spec (Section 9):
  - Input:      predictions table WHERE sentiment_label = 'negative'
  - Embeddings: mean-pool last hidden state from best_model
  - UMAP:       n_components=5, n_neighbors=15, min_dist=0.0, metric='cosine'
  - HDBSCAN:    min_cluster_size=30, min_samples=10
  - BERTopic:   class-based TF-IDF, top 10 keywords per cluster
  - Noise:      cluster_id = -1 stored but excluded from dashboard counts
  - Quality:    drop clusters with review_count < 20
  - Output:     clusters + cluster_reviews tables in SQLite

Run:
    python src/clustering/topic_model.py
"""
from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
from loguru import logger
from sqlalchemy.orm import Session
from transformers import AutoModel, AutoTokenizer

from src.config import settings
from src.database.session import SessionLocal, init_db
from src.database import crud

# ── Kaggle path override ──────────────────────────────────────────────────────
IS_KAGGLE = Path("/kaggle/working").exists()
MODEL_PATH = Path("/kaggle/working/best_model") if IS_KAGGLE else Path(settings.MODEL_PATH)

# ── Clustering parameters (Section 9 of spec) ─────────────────────────────────
UMAP_PARAMS = dict(
    n_components=5,
    n_neighbors=15,
    min_dist=0.0,
    metric="cosine",
    random_state=42,
    low_memory=False,
)
HDBSCAN_PARAMS = dict(
    min_cluster_size=30,
    min_samples=10,
    metric="euclidean",
    cluster_selection_method="eom",
    prediction_data=True,
)
MIN_CLUSTER_REVIEWS = 20          # discard clusters smaller than this
TOP_N_KEYWORDS = 10               # keywords per cluster
REPRESENTATIVE_PER_CLUSTER = 5   # reviews closest to centroid to mark as representative
EMBEDDING_BATCH_SIZE = 64        # reduce if OOM


# ══════════════════════════════════════════════════════════════════════════════
# Embedding generation
# ══════════════════════════════════════════════════════════════════════════════

def mean_pool(token_embeddings: torch.Tensor, attention_mask: torch.Tensor) -> np.ndarray:
    """
    Mean-pool the last hidden state, respecting the attention mask.
    Ignores padding tokens in the average.
    """
    mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = torch.sum(token_embeddings * mask_expanded, dim=1)
    sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
    return (sum_embeddings / sum_mask).cpu().numpy()


@torch.no_grad()
def generate_embeddings(
    texts: list[str],
    model_path: Path,
    batch_size: int = EMBEDDING_BATCH_SIZE,
    max_length: int = 128,
) -> np.ndarray:
    """
    Generate sentence embeddings for a list of texts using the saved model.
    Returns numpy array of shape (n_texts, hidden_size).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Generating embeddings on: {}", device)

    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    # Load base model (no classification head) for embeddings
    model = AutoModel.from_pretrained(str(model_path))
    model.to(device)
    model.eval()

    all_embeddings = []
    n_batches = (len(texts) + batch_size - 1) // batch_size

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i: i + batch_size]
        encoded = tokenizer(
            batch_texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        embeddings = mean_pool(outputs.last_hidden_state, attention_mask)
        all_embeddings.append(embeddings)

        batch_num = i // batch_size + 1
        if batch_num % 10 == 0 or batch_num == n_batches:
            logger.info("  Embeddings: {}/{} batches", batch_num, n_batches)

    return np.vstack(all_embeddings)


# ══════════════════════════════════════════════════════════════════════════════
# Clustering
# ══════════════════════════════════════════════════════════════════════════════

def run_bertopic(
    texts: list[str],
    embeddings: np.ndarray,
) -> tuple:
    """
    Run full BERTopic pipeline: UMAP → HDBSCAN → c-TF-IDF topic labelling.

    Returns:
        topic_model:  fitted BERTopic instance
        topics:       list of topic IDs per document (-1 = noise)
        topic_info:   DataFrame with cluster metadata
    """
    from umap import UMAP
    from hdbscan import HDBSCAN
    from bertopic import BERTopic
    from bertopic.vectorizers import ClassTfidfTransformer
    from sklearn.feature_extraction.text import CountVectorizer

    logger.info("Running UMAP dimensionality reduction (params: {})", UMAP_PARAMS)
    umap_model = UMAP(**UMAP_PARAMS)

    logger.info("Configuring HDBSCAN (params: {})", HDBSCAN_PARAMS)
    hdbscan_model = HDBSCAN(**HDBSCAN_PARAMS)

    # CountVectorizer — handles Nigerian Pidgin tokens
    vectorizer = CountVectorizer(
        ngram_range=(1, 2),
        min_df=5,
        stop_words=None,   # keep Pidgin words — they are signal
    )

    ctfidf = ClassTfidfTransformer(reduce_frequent_words=True)

    logger.info("Fitting BERTopic...")
    topic_model = BERTopic(
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer,
        ctfidf_model=ctfidf,
        top_n_words=TOP_N_KEYWORDS,
        verbose=True,
        calculate_probabilities=False,
    )

    topics, _ = topic_model.fit_transform(texts, embeddings)
    topic_info = topic_model.get_topic_info()
    logger.success("BERTopic complete. Discovered {} clusters (excl. noise)", len(topic_info) - 1)
    return topic_model, topics, topic_info


def _auto_label(topic_model, cluster_id: int) -> str:
    """
    Generate a human-readable label from the top keywords of a cluster.
    Produces a label like: 'otp · failed · receive · code' from the top 4 words.
    """
    if cluster_id == -1:
        return "Noise / Outliers"
    topic_words = topic_model.get_topic(cluster_id)
    if not topic_words:
        return f"Cluster {cluster_id}"
    top_words = [word for word, _ in topic_words[:4]]
    return " · ".join(top_words)


def find_representative_reviews(
    embeddings: np.ndarray,
    topics: list[int],
    cluster_id: int,
    n: int = REPRESENTATIVE_PER_CLUSTER,
) -> list[int]:
    """
    Find the n review indices closest to the centroid of a cluster.
    These are the most 'central' / representative examples.
    """
    member_indices = [i for i, t in enumerate(topics) if t == cluster_id]
    if len(member_indices) <= n:
        return member_indices

    cluster_embeddings = embeddings[member_indices]
    centroid = cluster_embeddings.mean(axis=0)
    distances = np.linalg.norm(cluster_embeddings - centroid, axis=1)
    closest_positions = np.argsort(distances)[:n]
    return [member_indices[pos] for pos in closest_positions]


# ══════════════════════════════════════════════════════════════════════════════
# Database writes
# ══════════════════════════════════════════════════════════════════════════════

def write_clusters_to_db(
    db: Session,
    topic_model,
    topics: list[int],
    topic_info: pd.DataFrame,
    review_ids: list[str],
    embeddings: np.ndarray,
    model_run_id: str,
) -> dict:
    """
    Write all clusters and cluster-review memberships to the database.
    Returns summary stats dict.
    """
    n_written = 0
    n_skipped_small = 0
    n_memberships = 0
    n_representative = 0

    unique_topic_ids = sorted(set(topics))

    for cluster_id in unique_topic_ids:
        member_indices = [i for i, t in enumerate(topics) if t == cluster_id]
        review_count = len(member_indices)

        # Always store noise cluster (-1) but skip tiny clusters
        if cluster_id != -1 and review_count < MIN_CLUSTER_REVIEWS:
            n_skipped_small += 1
            logger.debug(
                "Skipping cluster {} — only {} reviews (min: {})",
                cluster_id, review_count, MIN_CLUSTER_REVIEWS
            )
            continue

        # Get keywords
        topic_words = topic_model.get_topic(cluster_id) if cluster_id != -1 else []
        keywords = [word for word, _ in topic_words[:TOP_N_KEYWORDS]]
        label = _auto_label(topic_model, cluster_id)

        # Write cluster row
        crud.upsert_cluster(db, {
            "cluster_id": cluster_id,
            "label": label,
            "top_keywords": json.dumps(keywords),
            "review_count": review_count,
            "model_run_id": model_run_id,
        })
        n_written += 1

        # Find representative reviews
        rep_indices = (
            find_representative_reviews(embeddings, topics, cluster_id)
            if cluster_id != -1
            else []
        )
        rep_index_set = set(rep_indices)

        # Write membership rows
        memberships = [
            {
                "review_id": review_ids[idx],
                "cluster_id": cluster_id,
                "is_representative": idx in rep_index_set,
            }
            for idx in member_indices
        ]
        inserted = crud.bulk_insert_cluster_reviews(db, memberships)
        n_memberships += inserted
        n_representative += len(rep_indices)

    return {
        "clusters_written": n_written,
        "clusters_skipped_small": n_skipped_small,
        "memberships_written": n_memberships,
        "representative_written": n_representative,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    logger.info("=" * 60)
    logger.info("CLUSTERING PIPELINE")
    logger.info("Model path: {}", MODEL_PATH)
    logger.info("=" * 60)

    # ── Validate model ────────────────────────────────────────────────────────
    if not MODEL_PATH.exists() or not (MODEL_PATH / "config.json").exists():
        logger.error("Model not found at: {}. Run inference.py first.", MODEL_PATH)
        sys.exit(1)

    # ── Load negative reviews from DB ─────────────────────────────────────────
    init_db()
    db = SessionLocal()

    from sqlalchemy import text
    rows = db.execute(
        text("""
            SELECT r.review_id, r.clean_text, r.bank_name
            FROM reviews r
            JOIN predictions p ON p.review_id = r.review_id
            WHERE p.sentiment_label = 'negative'
        """)
    ).fetchall()

    if not rows:
        logger.error("No negative reviews found in DB. Run inference.py first.")
        db.close()
        sys.exit(1)

    review_ids = [row[0] for row in rows]
    texts = [row[1] for row in rows]
    logger.info("Loaded {} negative reviews for clustering", len(texts))

    # ── Generate embeddings ────────────────────────────────────────────────────
    embeddings = generate_embeddings(texts, MODEL_PATH)
    logger.success("Embeddings generated: shape={}", embeddings.shape)

    # ── Run BERTopic ──────────────────────────────────────────────────────────
    topic_model, topics, topic_info = run_bertopic(texts, embeddings)

    # ── Write to DB ───────────────────────────────────────────────────────────
    model_run_id = str(uuid.uuid4())
    logger.info("Writing clusters to DB (run_id: {})...", model_run_id)

    stats = write_clusters_to_db(
        db, topic_model, topics, topic_info,
        review_ids, embeddings, model_run_id,
    )

    # ── Log run ───────────────────────────────────────────────────────────────
    crud.log_model_run(db, {
        "id": model_run_id,
        "run_type": "clustering",
        "model_name": "BERTopic",
        "macro_f1": None,
        "params": json.dumps({**UMAP_PARAMS, **HDBSCAN_PARAMS}),
        "notes": f"Clustered {len(texts)} negative reviews. Found {stats['clusters_written']} clusters.",
    })

    db.close()

    # ── Summary ───────────────────────────────────────────────────────────────
    noise_count = sum(1 for t in topics if t == -1)
    noise_pct = noise_count / len(topics) * 100 if topics else 0

    logger.success("=" * 60)
    logger.success("CLUSTERING COMPLETE")
    logger.success("Total negative reviews:    {}", len(texts))
    logger.success("Clusters written to DB:    {}", stats["clusters_written"])
    logger.success("Clusters skipped (small):  {}", stats["clusters_skipped_small"])
    logger.success("Noise reviews (-1):        {} ({:.1f}%)", noise_count, noise_pct)
    logger.success("Review memberships:        {}", stats["memberships_written"])
    logger.success("Representative reviews:    {}", stats["representative_written"])
    logger.success("=" * 60)
    logger.info("Next step: run uvicorn api.main:app --reload")

    # Print top 10 clusters
    logger.info("\nTop clusters by size:")
    clusters = crud.get_all_clusters(SessionLocal(), min_size=MIN_CLUSTER_REVIEWS)
    for i, c in enumerate(clusters[:10], 1):
        kws = ", ".join(c["top_keywords"][:5])
        logger.info("  {:>2}. [{:>4} reviews] {} — keywords: {}", i, c["review_count"], c["label"], kws)


if __name__ == "__main__":
    main()

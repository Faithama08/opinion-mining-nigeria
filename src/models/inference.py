"""
Batch inference script (Step 7 of the data flow).

Loads the saved best model, runs prediction on every review in
data/processed/bank_reviews_clean.csv, and writes results to the
SQLite database (reviews + predictions tables).

Run:
    python src/models/inference.py

On Kaggle (after training):
    !python src/models/inference.py
"""
from __future__ import annotations

import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
from loguru import logger
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import settings
from src.database.session import SessionLocal, init_db
from src.database import crud

# ── Kaggle path override ──────────────────────────────────────────────────────
IS_KAGGLE = Path("/kaggle/working").exists()
if IS_KAGGLE:
    BANK_REVIEWS_PATH = Path("/kaggle/working/data/processed/bank_reviews_clean.csv")
    MODEL_PATH = Path("/kaggle/working/best_model")
else:
    BANK_REVIEWS_PATH = settings.DATA_PROCESSED / "bank_reviews_clean.csv"
    MODEL_PATH = Path(settings.MODEL_PATH)

BATCH_SIZE = settings.INFERENCE_BATCH_SIZE
DEVICE = torch.device(settings.DEVICE if torch.cuda.is_available() or settings.DEVICE == "cpu" else "cpu")

# Label index → string
ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}


# ══════════════════════════════════════════════════════════════════════════════
# Dataset
# ══════════════════════════════════════════════════════════════════════════════

class InferenceDataset(Dataset):
    """Tokenised dataset for inference — no labels."""

    def __init__(self, texts: list[str], tokenizer, max_length: int = 128):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )

    def __len__(self) -> int:
        return self.encodings["input_ids"].shape[0]

    def __getitem__(self, idx: int) -> dict:
        return {k: v[idx] for k, v in self.encodings.items()}


# ══════════════════════════════════════════════════════════════════════════════
# Inference
# ══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def run_inference(
    texts: list[str],
    model,
    tokenizer,
    batch_size: int,
    device: torch.device,
) -> list[tuple[str, float]]:
    """
    Run model on a list of texts.
    Returns list of (sentiment_label, confidence) tuples.
    """
    model.eval()
    dataset = InferenceDataset(texts, tokenizer)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    all_labels = []
    all_confidences = []

    for batch_idx, batch in enumerate(loader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )

        probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()
        pred_indices = np.argmax(probs, axis=1)

        for idx, pred_idx in enumerate(pred_indices):
            all_labels.append(ID2LABEL[int(pred_idx)])
            all_confidences.append(float(probs[idx][pred_idx]))

        if (batch_idx + 1) % 10 == 0:
            n_done = min((batch_idx + 1) * batch_size, len(texts))
            logger.info("  Inference: {}/{} reviews processed", n_done, len(texts))

    return list(zip(all_labels, all_confidences))


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    logger.info("=" * 60)
    logger.info("BATCH INFERENCE")
    logger.info("Device: {}", DEVICE)
    logger.info("Model path: {}", MODEL_PATH)
    logger.info("=" * 60)

    # ── Validate model exists ─────────────────────────────────────────────────
    if not MODEL_PATH.exists() or not (MODEL_PATH / "config.json").exists():
        logger.error(
            "Model not found at: {}\n"
            "Run transformer training first, then copy the model folder here.",
            MODEL_PATH,
        )
        sys.exit(1)

    # ── Load bank reviews ─────────────────────────────────────────────────────
    if not BANK_REVIEWS_PATH.exists():
        logger.error("Missing: {}. Run clean_bank_reviews.py first.", BANK_REVIEWS_PATH)
        sys.exit(1)

    df = pd.read_csv(BANK_REVIEWS_PATH)
    df = df.dropna(subset=["clean_text", "review_id", "bank_name"])
    logger.info("Loaded {} bank reviews from {}", len(df), BANK_REVIEWS_PATH)

    # ── Initialise database ───────────────────────────────────────────────────
    init_db()
    db = SessionLocal()

    # ── Write reviews to DB ───────────────────────────────────────────────────
    logger.info("Writing reviews to database...")
    review_records = []
    for _, row in df.iterrows():
        review_records.append({
            "review_id": str(row["review_id"]),
            "bank_name": str(row["bank_name"]),
            "raw_text": str(row["raw_text"]),
            "clean_text": str(row["clean_text"]),
            "star_rating": int(row["star_rating"]) if pd.notna(row.get("star_rating")) else None,
            "review_date": row["review_date"] if pd.notna(row.get("review_date")) else None,
        })

    n_inserted = crud.bulk_insert_reviews(db, review_records)
    logger.success("Inserted {} new reviews (skipped duplicates)", n_inserted)

    # ── Load model ────────────────────────────────────────────────────────────
    logger.info("Loading model and tokeniser from: {}", MODEL_PATH)
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_PATH))
    model.to(DEVICE)

    # Get model version from metadata if available
    meta_path = MODEL_PATH / "training_metadata.json"
    model_version = "unknown"
    if meta_path.exists():
        import json
        with open(meta_path) as f:
            meta = json.load(f)
        model_version = meta.get("model_name", "unknown").lower().replace(" ", "-")

    logger.success("Model loaded. Version: {}", model_version)

    # ── Run inference ─────────────────────────────────────────────────────────
    texts = df["clean_text"].tolist()
    review_ids = df["review_id"].tolist()

    logger.info("Running inference on {} reviews...", len(texts))
    predictions = run_inference(texts, model, tokenizer, BATCH_SIZE, DEVICE)

    # ── Write predictions to DB ───────────────────────────────────────────────
    logger.info("Writing predictions to database...")
    pred_records = [
        {
            "review_id": str(review_ids[i]),
            "sentiment_label": label,
            "confidence": conf,
            "model_version": model_version,
        }
        for i, (label, conf) in enumerate(predictions)
    ]

    n_pred_inserted = crud.bulk_insert_predictions(db, pred_records)
    logger.success("Inserted {} new predictions", n_pred_inserted)

    # ── Summary ───────────────────────────────────────────────────────────────
    label_counts = {}
    for label, _ in predictions:
        label_counts[label] = label_counts.get(label, 0) + 1

    total = len(predictions)
    logger.success("=" * 60)
    logger.success("INFERENCE COMPLETE")
    logger.success("Total predictions: {}", total)
    for label in ["positive", "negative", "neutral"]:
        count = label_counts.get(label, 0)
        pct = count / total * 100 if total else 0
        logger.success("  {:<12} {:>5} ({:.1f}%)", label, count, pct)
    logger.success("=" * 60)
    logger.info("Next step: run src/clustering/topic_model.py")

    db.close()


if __name__ == "__main__":
    main()

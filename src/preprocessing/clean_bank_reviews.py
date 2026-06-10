"""
Bank reviews preprocessing script (Step 4 of the data flow).

Loads the raw JuheAPI Nigerian Bank Reviews corpus,
runs the clean_text() pipeline, and saves to:
    data/processed/bank_reviews_clean.csv

Columns in output:
    review_id, bank_name, raw_text, clean_text, star_rating, review_date

Run:
    python src/preprocessing/clean_bank_reviews.py
"""
from __future__ import annotations

import sys
import hashlib
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
from datasets import load_dataset
from loguru import logger

from src.config import settings
from src.preprocessing.cleaner import clean_batch

BANK_REVIEWS_REPO = "Federal-University-Lokoja/Bank-Review"
OUTPUT_PATH = settings.DATA_PROCESSED / "bank_reviews_clean.csv"


def _patch_dill_batch_setitems() -> None:
    """
    Compatibility shim for Python 3.14 + older dill/HF datasets builds.
    """
    try:
        import inspect
        import dill

        old_method = dill.Pickler._batch_setitems
        params = inspect.signature(old_method).parameters
        if len(params) != 2:
            return

        def _batch_setitems(self, items, obj=None):
            return old_method(self, items)

        dill.Pickler._batch_setitems = _batch_setitems
        logger.info("Applied dill Pickler compatibility shim for this run")
    except Exception as e:
        logger.debug("Could not apply dill compatibility shim: {}", e)


def _load_dataset_safe(repo: str, **kwargs):
    """Load a HuggingFace dataset and retry once after applying the dill shim."""
    try:
        return load_dataset(repo, **kwargs)
    except TypeError as e:
        if "Pickler._batch_setitems" not in str(e):
            raise
        _patch_dill_batch_setitems()
        return load_dataset(repo, **kwargs)


def _make_review_id(bank_name: str, raw_text: str, idx: int) -> str:
    """Generate a stable unique ID for each review."""
    content = f"{bank_name}|{raw_text}|{idx}"
    return "rev_" + hashlib.md5(content.encode()).hexdigest()[:12]


def _parse_date(val) -> str | None:
    """Try to parse various date formats to ISO YYYY-MM-DD. Returns None on failure."""
    if pd.isna(val) or val is None:
        return None
    val = str(val).strip()
    for fmt in ["%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%B %d, %Y", "%b %d, %Y"]:
        try:
            return datetime.strptime(val, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def _parse_star_rating(val) -> int | None:
    """Parse star rating to integer 1–5. Returns None if not parseable."""
    try:
        rating = int(float(str(val)))
        return rating if 1 <= rating <= 5 else None
    except (ValueError, TypeError):
        return None


def main() -> None:
    settings.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    _patch_dill_batch_setitems()

    logger.info("Loading Nigerian Bank Reviews from HuggingFace: {}", BANK_REVIEWS_REPO)
    try:
        ds = _load_dataset_safe(BANK_REVIEWS_REPO, trust_remote_code=True)
    except Exception as e:
        logger.error("Failed to load dataset: {}", e)
        logger.info("Hint: Check your internet connection. If behind a firewall, set HF_TOKEN in .env")
        sys.exit(1)

    # Use whichever split is available (some datasets only have 'train')
    split_name = "train" if "train" in ds else list(ds.keys())[0]
    df = ds[split_name].to_pandas()
    logger.info("Raw dataset: {} rows, columns: {}", len(df), list(df.columns))

    # ── Map columns ───────────────────────────────────────────────────────────
    # Column names vary across versions of the dataset — detect them flexibly
    col_map = {}
    for col in df.columns:
        col_lower = col.lower()
        if "review" in col_lower or "text" in col_lower or "content" in col_lower:
            col_map.setdefault("raw_text", col)
        elif "bank" in col_lower or "app" in col_lower:
            col_map.setdefault("bank_name", col)
        elif "rating" in col_lower or "star" in col_lower or "score" in col_lower:
            col_map.setdefault("star_rating", col)
        elif "date" in col_lower or "time" in col_lower:
            col_map.setdefault("review_date", col)

    logger.info("Column mapping detected: {}", col_map)

    if "raw_text" not in col_map:
        logger.error("Could not find a text column. Available columns: {}", list(df.columns))
        sys.exit(1)

    # ── Build records ─────────────────────────────────────────────────────────
    records = []
    for idx, row in df.iterrows():
        raw_text = str(row.get(col_map.get("raw_text", ""), "") or "").strip()
        bank_name = str(row.get(col_map.get("bank_name", ""), "Unknown") or "Unknown").strip()
        star_rating = _parse_star_rating(row.get(col_map.get("star_rating"), None))
        review_date = _parse_date(row.get(col_map.get("review_date"), None))
        review_id = _make_review_id(bank_name, raw_text, idx)

        records.append({
            "review_id": review_id,
            "bank_name": bank_name,
            "raw_text": raw_text,
            "star_rating": star_rating,
            "review_date": review_date,
        })

    logger.info("Built {} raw records", len(records))

    # ── Run cleaner ───────────────────────────────────────────────────────────
    cleaned_records, n_short, n_dup = clean_batch(records, text_field="raw_text")
    logger.info("Dropped {} short reviews, {} duplicates", n_short, n_dup)
    logger.success("Kept {} clean reviews", len(cleaned_records))

    # ── Save ──────────────────────────────────────────────────────────────────
    out_df = pd.DataFrame(cleaned_records)[
        ["review_id", "bank_name", "raw_text", "clean_text", "star_rating", "review_date"]
    ]
    out_df.to_csv(OUTPUT_PATH, index=False)
    logger.success("Saved to: {}", OUTPUT_PATH)

    # ── Summary ───────────────────────────────────────────────────────────────
    logger.success("=" * 60)
    logger.success("Bank reviews preprocessing complete.")
    logger.success("Total clean reviews: {}", len(out_df))
    logger.success("Banks found: {}", sorted(out_df["bank_name"].unique().tolist()))
    logger.success("Reviews with star rating: {}", out_df["star_rating"].notna().sum())
    logger.success("Reviews with date: {}", out_df["review_date"].notna().sum())
    logger.success("=" * 60)
    logger.info("Next step: run src/models/train_baseline.py")


if __name__ == "__main__":
    main()

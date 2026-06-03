"""
Dataset preparation script (Step 3 of the data flow).

Downloads NaijaSenti and AfriSenti-SemEval from HuggingFace,
merges them into a single unified train/val/test split,
and saves to data/processed/train.csv, val.csv, test.csv.

Label mapping (Section 8.1 of spec):
    negative → 0
    neutral  → 1
    positive → 2

Run:
    python src/preprocessing/prepare_datasets.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# Allow running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
from datasets import load_dataset, concatenate_datasets, Dataset
from loguru import logger

from src.config import settings

# ── Config ────────────────────────────────────────────────────────────────────
NAIJASENTI_REPO = "HausaLandAI/naijasenti"
AFRISENTI_REPO = "shmuhammad/AfriSenti-twitter-sentiment"

# Nigerian language subsets to use from each dataset
NAIJASENTI_LANGS = ["hausa", "igbo", "yoruba", "pidgin"]
AFRISENTI_LANGS = ["pcm", "hau", "ibo", "yor"]   # pcm = Nigerian Pidgin

LABEL_MAP = {
    # NaijaSenti label names
    "negative": 0, "neg": 0,
    "neutral": 1, "neu": 1,
    "positive": 2, "pos": 2,
    # Numeric strings just in case
    "0": 0, "1": 1, "2": 2,
}

OUTPUT_DIR = settings.DATA_PROCESSED


def _normalise_label(label) -> int | None:
    """Convert any label representation to 0/1/2 integer."""
    if isinstance(label, int) and label in (0, 1, 2):
        return label
    key = str(label).strip().lower()
    return LABEL_MAP.get(key)


def _load_naijasenti() -> pd.DataFrame:
    """Load all Nigerian language subsets from NaijaSenti."""
    logger.info("Loading NaijaSenti from HuggingFace...")
    dfs = []
    for lang in NAIJASENTI_LANGS:
        try:
            ds = load_dataset(NAIJASENTI_REPO, lang, trust_remote_code=True)
            for split_name in ["train", "validation", "test"]:
                if split_name not in ds:
                    continue
                split = ds[split_name]
                df = split.to_pandas()

                # NaijaSenti columns vary — find the text and label columns
                text_col = next((c for c in df.columns if "text" in c.lower()), None)
                label_col = next((c for c in df.columns if "label" in c.lower() or "sentiment" in c.lower()), None)

                if not text_col or not label_col:
                    logger.warning("  Skipping {} {} — could not find text/label cols: {}", lang, split_name, list(df.columns))
                    continue

                df = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "raw_label"})
                df["split"] = split_name.replace("validation", "val")
                df["source"] = f"naijasenti_{lang}"
                dfs.append(df)
                logger.info("  Loaded NaijaSenti {} {} — {} rows", lang, split_name, len(df))
        except Exception as e:
            logger.warning("  Failed to load NaijaSenti {}: {}", lang, e)

    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def _load_afrisenti() -> pd.DataFrame:
    """Load Nigerian language subsets from AfriSenti-SemEval."""
    logger.info("Loading AfriSenti-SemEval from HuggingFace...")
    dfs = []
    for lang in AFRISENTI_LANGS:
        try:
            ds = load_dataset(AFRISENTI_REPO, lang, trust_remote_code=True)
            for split_name in ["train", "validation", "test"]:
                if split_name not in ds:
                    continue
                split = ds[split_name]
                df = split.to_pandas()

                text_col = next((c for c in df.columns if "tweet" in c.lower() or "text" in c.lower()), None)
                label_col = next((c for c in df.columns if "label" in c.lower() or "sentiment" in c.lower()), None)

                if not text_col or not label_col:
                    logger.warning("  Skipping AfriSenti {} {} — cols: {}", lang, split_name, list(df.columns))
                    continue

                df = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "raw_label"})
                df["split"] = split_name.replace("validation", "val")
                df["source"] = f"afrisenti_{lang}"
                dfs.append(df)
                logger.info("  Loaded AfriSenti {} {} — {} rows", lang, split_name, len(df))
        except Exception as e:
            logger.warning("  Failed to load AfriSenti {}: {}", lang, e)

    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def _process_combined(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise labels, drop bad rows, deduplicate."""
    df = df.copy()

    # Normalise labels
    df["label"] = df["raw_label"].apply(_normalise_label)
    n_before = len(df)
    df = df.dropna(subset=["label", "text"])
    df["label"] = df["label"].astype(int)
    df["text"] = df["text"].astype(str).str.strip()

    # Drop empty or very short texts
    df = df[df["text"].str.len() >= 10]

    # Drop duplicates within each split (keep first)
    df = df.drop_duplicates(subset=["text", "split"], keep="first")

    n_after = len(df)
    logger.info("Dropped {} rows during processing (bad labels, short text, duplicates)", n_before - n_after)
    return df[["text", "label", "split", "source"]]


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    naija_df = _load_naijasenti()
    afri_df = _load_afrisenti()

    if naija_df.empty and afri_df.empty:
        logger.error("Both datasets failed to load. Check your internet connection and HuggingFace access.")
        sys.exit(1)

    combined = pd.concat([naija_df, afri_df], ignore_index=True)
    combined = _process_combined(combined)

    # ── Save splits ───────────────────────────────────────────────────────────
    for split_name in ["train", "val", "test"]:
        split_df = combined[combined["split"] == split_name][["text", "label", "source"]]
        out_path = OUTPUT_DIR / f"{split_name}.csv"
        split_df.to_csv(out_path, index=False)
        logger.success(
            "Saved {} — {} rows | label dist: {}",
            out_path,
            len(split_df),
            split_df["label"].value_counts().to_dict(),
        )

    # ── Summary ───────────────────────────────────────────────────────────────
    logger.success("=" * 60)
    logger.success("Dataset preparation complete.")
    logger.success("Total rows: {}", len(combined))
    logger.success("Label distribution (all splits):")
    label_names = {0: "negative", 1: "neutral", 2: "positive"}
    for label_int, count in combined["label"].value_counts().sort_index().items():
        logger.success("  {} ({}): {}", label_int, label_names[label_int], count)
    logger.success("=" * 60)
    logger.info("Next step: run src/preprocessing/clean_bank_reviews.py")


if __name__ == "__main__":
    main()

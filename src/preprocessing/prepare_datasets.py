"""
Dataset preparation script (Step 3 of the data flow).

Downloads and merges all training datasets into unified
train / val / test CSV splits saved to data/processed/.

Datasets loaded:
    1. NaijaSenti          — mteb/NaijaSenti
    2. AfriSenti-SemEval   — shmuhammad/AfriSenti-twitter-sentiment
    3. NollySenti          — Davlan/nollysenti
    4. FinancialPhraseBank — takala/financial_phrasebank
    5. NaijaHate           — worldbank/NaijaHate  ← GATED (needs HF token + terms)

Label mapping (Section 8.1 of spec):
    negative → 0
    neutral  → 1
    positive → 2

Run:
    python src/preprocessing/prepare_datasets.py

If NaijaHate fails (gated dataset):
    1. Accept terms at https://huggingface.co/datasets/worldbank/NaijaHate
    2. Set HF_TOKEN in your .env file
    The script continues without NaijaHate if access is denied.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
from datasets import load_dataset
from loguru import logger
from sklearn.model_selection import train_test_split

from src.config import settings

# ── Dataset registry ──────────────────────────────────────────────────────────
NAIJASENTI_REPO  = "mteb/NaijaSenti"
AFRISENTI_REPO   = "shmuhammad/AfriSenti-twitter-sentiment"
NOLLYSENTI_REPO  = "Davlan/nollysenti"
FPB_REPO         = "takala/financial_phrasebank"
NAIJAHATE_REPO   = "worldbank/NaijaHate"

NAIJASENTI_LANGS  = ["hau", "ibo", "yor", "pcm"]
AFRISENTI_LANGS = ["pcm", "hau", "ibo", "yor"]
NOLLYSENTI_LANGS  = ["en", "pcm", "yo", "ig", "ha"]   # all 5 subsets
FPB_CONFIG        = "sentences_75agree"                # 75% annotator agreement

# ── Label normalisation ───────────────────────────────────────────────────────
LABEL_MAP = {
    # String labels
    "negative": 0, "neg": 0,
    "neutral":  1, "neu": 1,
    "positive": 2, "pos": 2,
    # Integer strings
    "0": 0, "1": 1, "2": 2,
}

OUTPUT_DIR = settings.DATA_PROCESSED


# ═══════════════════════════════════════════════════════════════════════════════
# Helper
# ═══════════════════════════════════════════════════════════════════════════════

def _normalise_label(label) -> int | None:
    """Convert any label representation to 0/1/2 integer. Returns None if unmappable."""
    if isinstance(label, int) and label in (0, 1, 2):
        return label
    return LABEL_MAP.get(str(label).strip().lower())


def _find_columns(df: pd.DataFrame) -> tuple[str | None, str | None]:
    """Auto-detect the text and label columns from a DataFrame."""
    text_col = next(
        (c for c in df.columns
         if any(k in c.lower() for k in ["text", "tweet", "review", "sentence", "content"])),
        None,
    )
    label_col = next(
        (c for c in df.columns
         if any(k in c.lower() for k in ["label", "sentiment", "class"])),
        None,
    )
    return text_col, label_col


def _to_df(
    ds_split,
    split_name: str,
    source: str,
    text_col: str,
    label_col: str,
) -> pd.DataFrame | None:
    """Convert a HuggingFace dataset split to a clean DataFrame."""
    df = ds_split.to_pandas()
    if text_col not in df.columns or label_col not in df.columns:
        logger.warning("  Columns {} / {} not in {}. Available: {}", text_col, label_col, source, list(df.columns))
        return None
    df = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "raw_label"})
    df["split"]  = split_name
    df["source"] = source
    return df


def _patch_dill_batch_setitems() -> None:
    """
    Compatibility shim for Python 3.14 + older dill/HF datasets builds.
    Python 3.14 passes an extra obj arg into Pickler._batch_setitems(); older
    dill releases reject that extra arg and crash inside datasets.load_dataset().
    """
    try:
        import inspect
        import dill

        old_method = dill.Pickler._batch_setitems
        params = inspect.signature(old_method).parameters
        if len(params) != 2:  # self, items — already compatible if more than this
            return

        def _batch_setitems(self, items, obj=None):
            return old_method(self, items)

        dill.Pickler._batch_setitems = _batch_setitems
        logger.info("Applied dill Pickler compatibility shim for this run")
    except Exception as e:
        logger.debug("Could not apply dill compatibility shim: {}", e)


def _load_dataset_safe(repo: str, config: str | None = None, **kwargs):
    """Load a HuggingFace dataset and retry once after applying the dill shim."""
    def _load():
        if config is None:
            return load_dataset(repo, **kwargs)
        return load_dataset(repo, config, **kwargs)

    try:
        return _load()
    except TypeError as e:
        if "Pickler._batch_setitems" not in str(e):
            raise
        _patch_dill_batch_setitems()
        return _load()


def _append_chunk(dfs: list[pd.DataFrame], ds, hf_split: str, split_name: str, source: str) -> None:
    """Detect columns for one split and append it to dfs if valid."""
    if hf_split not in ds:
        return
    df = ds[hf_split].to_pandas()
    text_col, label_col = _find_columns(df)
    if not text_col or not label_col:
        logger.warning("  {} {} — cannot detect columns: {}", source, split_name, list(df.columns))
        return
    chunk = _to_df(ds[hf_split], split_name, source, text_col, label_col)
    if chunk is not None:
        dfs.append(chunk)
        logger.info("  {} {} — {} rows", source, split_name, len(chunk))


# ═══════════════════════════════════════════════════════════════════════════════
# Dataset 1 — NaijaSenti
# ═══════════════════════════════════════════════════════════════════════════════

def _load_naijasenti() -> pd.DataFrame:
    logger.info("Loading NaijaSenti ({})...", NAIJASENTI_REPO)
    dfs = []

    # mteb/NaijaSenti exposes train/test only. Create val from train per language.
    for lang in NAIJASENTI_LANGS:
        try:
            ds = _load_dataset_safe(NAIJASENTI_REPO, lang, trust_remote_code=True)

            if "train" in ds:
                train_df = ds["train"].to_pandas()
                text_col, label_col = _find_columns(train_df)
                if not text_col or not label_col:
                    logger.warning("  NaijaSenti {} train — cannot detect columns: {}", lang, list(train_df.columns))
                else:
                    train_df = train_df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "raw_label"})
                    train_df = train_df.dropna(subset=["text", "raw_label"])

                    stratify_col = train_df["raw_label"] if train_df["raw_label"].nunique() > 1 else None
                    train_part, val_part = train_test_split(
                        train_df,
                        test_size=0.10,
                        random_state=42,
                        stratify=stratify_col,
                    )
                    for split_name, part in [("train", train_part), ("val", val_part)]:
                        chunk = part.copy()
                        chunk["split"] = split_name
                        chunk["source"] = f"naijasenti_{lang}"
                        dfs.append(chunk[["text", "raw_label", "split", "source"]])
                        logger.info("  NaijaSenti {} {} — {} rows", lang, split_name, len(chunk))

            _append_chunk(dfs, ds, "test", "test", f"naijasenti_{lang}")
        except Exception as e:
            logger.warning("  NaijaSenti {} failed: {}", lang, e)
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

# ═══════════════════════════════════════════════════════════════════════════════
# Dataset 2 — AfriSenti-SemEval
# ═══════════════════════════════════════════════════════════════════════════════

def _load_afrisenti() -> pd.DataFrame:
    logger.info("Loading AfriSenti-SemEval ({})...", AFRISENTI_REPO)
    dfs = []
    for lang in AFRISENTI_LANGS:
        try:
            ds = _load_dataset_safe(AFRISENTI_REPO, lang, trust_remote_code=True)
            for split_name, hf_split in [("train", "train"), ("val", "validation"), ("test", "test")]:
                if hf_split not in ds:
                    continue
                df = ds[hf_split].to_pandas()
                text_col, label_col = _find_columns(df)
                if not text_col or not label_col:
                    continue
                chunk = _to_df(ds[hf_split], split_name, f"afrisenti_{lang}", text_col, label_col)
                if chunk is not None:
                    dfs.append(chunk)
                    logger.info("  AfriSenti {} {} — {} rows", lang, split_name, len(chunk))
        except Exception as e:
            logger.warning("  AfriSenti {} failed: {}", lang, e)
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


# ═══════════════════════════════════════════════════════════════════════════════
# Dataset 3 — NollySenti
# ═══════════════════════════════════════════════════════════════════════════════

def _load_nollysenti() -> pd.DataFrame:
    """
    NollySenti — Nollywood movie reviews in 5 Nigerian languages.
    Binary labels only (positive / negative) — no neutral class.
    Source: Shode et al., ACL 2023.
    HuggingFace: Davlan/nollysenti
    License: CC-BY-SA 4.0
    """
    logger.info("Loading NollySenti ({})...", NOLLYSENTI_REPO)
    dfs = []

    # Each subset has a different text column name (e.g. en_review, pcm_review)
    # We detect it automatically using _find_columns
    for lang in NOLLYSENTI_LANGS:
        try:
            ds = _load_dataset_safe(NOLLYSENTI_REPO, lang, trust_remote_code=True)
            for split_name, hf_split in [("train", "train"), ("val", "validation"), ("test", "test")]:
                if hf_split not in ds:
                    continue
                df = ds[hf_split].to_pandas()
                text_col, label_col = _find_columns(df)

                # Fallback: NollySenti uses {lang}_review as column name
                if not text_col:
                    text_col = next((c for c in df.columns if "review" in c.lower()), None)
                if not label_col:
                    label_col = next((c for c in df.columns if "sentiment" in c.lower()), None)

                if not text_col or not label_col:
                    logger.warning("  NollySenti {} {} — cannot detect columns: {}", lang, split_name, list(df.columns))
                    continue

                chunk = _to_df(ds[hf_split], split_name, f"nollysenti_{lang}", text_col, label_col)
                if chunk is not None:
                    dfs.append(chunk)
                    logger.info("  NollySenti {} {} — {} rows", lang, split_name, len(chunk))
        except Exception as e:
            logger.warning("  NollySenti {} failed: {}", lang, e)

    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


# ═══════════════════════════════════════════════════════════════════════════════
# Dataset 4 — Financial PhraseBank
# ═══════════════════════════════════════════════════════════════════════════════

def _load_financial_phrasebank() -> pd.DataFrame:
    """
    FinancialPhraseBank — 4,846 financial news sentences, 3-class sentiment.
    Annotated by 16 domain experts at Aalto University School of Business.
    Uses sentences_75agree config (3,453 rows with ≥75% annotator agreement).
    Labels already match our mapping: 0=negative, 1=neutral, 2=positive.
    Has TRAIN split only — we split manually 80/10/10.
    Source: Malo et al., JASIST 2014.
    HuggingFace: takala/financial_phrasebank
    License: CC-BY-NC-SA 3.0
    """
    logger.info("Loading FinancialPhraseBank ({}, config={})...", FPB_REPO, FPB_CONFIG)
    try:
        ds = _load_dataset_safe(FPB_REPO, FPB_CONFIG, trust_remote_code=True)

        # Only 'train' split exists — split manually
        df = ds["train"].to_pandas()

        # Column names: 'sentence' and 'label' (ClassLabel 0/1/2)
        if "sentence" not in df.columns or "label" not in df.columns:
            # Try auto-detect
            text_col, label_col = _find_columns(df)
            if not text_col or not label_col:
                logger.warning("  FPB: could not find columns. Available: {}", list(df.columns))
                return pd.DataFrame()
            df = df.rename(columns={text_col: "sentence", label_col: "label"})

        # FinancialPhraseBank labels are already 0/1/2 as ClassLabel integers
        # Convert ClassLabel to plain int if needed
        df["label"] = df["label"].apply(lambda x: int(x) if isinstance(x, (int, float)) else _normalise_label(x))
        df = df.dropna(subset=["sentence", "label"])
        df["label"] = df["label"].astype(int)

        # Manual 80/10/10 stratified split
        train_df, temp_df = train_test_split(
            df, test_size=0.20, random_state=42, stratify=df["label"]
        )
        val_df, test_df = train_test_split(
            temp_df, test_size=0.50, random_state=42, stratify=temp_df["label"]
        )

        chunks = []
        for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
            chunk = split_df.rename(columns={"sentence": "text"}).copy()
            chunk["split"]  = split_name
            chunk["source"] = "financial_phrasebank"
            chunk["raw_label"] = chunk["label"].astype(str)
            chunks.append(chunk[["text", "raw_label", "split", "source"]])
            logger.info("  FPB {} — {} rows", split_name, len(chunk))

        return pd.concat(chunks, ignore_index=True)

    except Exception as e:
        logger.warning("  FinancialPhraseBank failed: {}", e)
        return pd.DataFrame()


# ═══════════════════════════════════════════════════════════════════════════════
# Dataset 5 — NaijaHate
# ═══════════════════════════════════════════════════════════════════════════════

def _load_naijahate() -> pd.DataFrame:
    """
    NaijaHate — 35,973 annotated Nigerian tweets for hate speech detection.
    GATED DATASET: requires accepting terms at HuggingFace + HF_TOKEN in .env
    Source: Tonneau et al., World Bank 2024.
    HuggingFace: worldbank/NaijaHate
    License: Requires agreement (see dataset page).

    Label mapping rationale:
        class == 0 (neutral / not hateful) → sentiment neutral (1)
        class != 0 (hateful)               → sentiment negative (0)
    This is an approximation. Hate speech ≠ negative sentiment directly, but
    hateful tweets strongly correlate with negative affect and frustration —
    the same emotional register as angry bank app reviews. Document this
    in the report as a known limitation.

    Only the 'random' component is used (29,999 representative Nigerian tweets)
    to avoid sampling bias from the stratified hate-speech-focused components.
    """
    logger.info("Loading NaijaHate ({})...", NAIJAHATE_REPO)

    token = settings.HF_TOKEN or None
    if not token:
        logger.warning(
            "  NaijaHate is gated. Skipping until HF_TOKEN is set in .env and "
            "access is accepted at https://huggingface.co/datasets/worldbank/NaijaHate"
        )
        return pd.DataFrame()

    try:
        ds = _load_dataset_safe(
            NAIJAHATE_REPO,
            trust_remote_code=True,
            token=token,
        )

        # Use the 'random' component — most representative of Nigerian Twitter
        split_key = "random" if "random" in ds else list(ds.keys())[0]
        df = ds[split_key].to_pandas()

        logger.info("  NaijaHate loaded: {} rows, columns: {}", len(df), list(df.columns))

        # Auto-detect text and class columns
        text_col = next(
            (c for c in df.columns if any(k in c.lower() for k in ["text", "tweet", "content"])),
            None,
        )
        class_col = next(
            (c for c in df.columns if "class" in c.lower() or "label" in c.lower()),
            None,
        )

        if not text_col or not class_col:
            logger.warning("  NaijaHate: cannot find text/class columns. Skipping. Cols: {}", list(df.columns))
            return pd.DataFrame()

        # Map hate speech class to sentiment label
        # class == 0 → neutral, class != 0 → negative
        df["raw_label"] = df[class_col].apply(
            lambda x: "neutral" if (str(x).strip() in ("0", "neutral")) else "negative"
        )
        df = df.rename(columns={text_col: "text"})
        df = df[["text", "raw_label"]].dropna()
        df["text"] = df["text"].astype(str).str.strip()
        df = df[df["text"].str.len() >= 10]

        # Stratified 80/10/10 split (no pre-defined splits in this dataset)
        train_df, temp_df = train_test_split(
            df, test_size=0.20, random_state=42, stratify=df["raw_label"]
        )
        val_df, test_df = train_test_split(
            temp_df, test_size=0.50, random_state=42, stratify=temp_df["raw_label"]
        )

        chunks = []
        for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
            chunk = split_df.copy()
            chunk["split"]  = split_name
            chunk["source"] = "naijahate"
            chunks.append(chunk)
            logger.info("  NaijaHate {} — {} rows | {}", split_name, len(chunk), chunk["raw_label"].value_counts().to_dict())

        return pd.concat(chunks, ignore_index=True)

    except Exception as e:
        logger.warning("  NaijaHate failed ({}). Continuing without it.", e)
        logger.info("  To enable: accept terms at https://huggingface.co/datasets/worldbank/NaijaHate and set HF_TOKEN in .env")
        return pd.DataFrame()


# ═══════════════════════════════════════════════════════════════════════════════
# Merge + clean
# ═══════════════════════════════════════════════════════════════════════════════

def _process_combined(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise labels, drop bad rows, deduplicate."""
    df = df.copy()
    df["label"] = df["raw_label"].apply(_normalise_label)
    n_before = len(df)
    df = df.dropna(subset=["label", "text"])
    df["label"] = df["label"].astype(int)
    df["text"]  = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() >= 10]
    df = df.drop_duplicates(subset=["text", "split"], keep="first")
    n_after = len(df)
    logger.info("Dropped {} rows (bad labels / short / duplicates)", n_before - n_after)
    return df[["text", "label", "split", "source"]]


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 65)
    logger.info("DATASET PREPARATION — loading all 5 training datasets")
    logger.info("=" * 65)
    _patch_dill_batch_setitems()

    # Load all datasets — failures are non-fatal (script continues)
    naija_df   = _load_naijasenti()
    afri_df    = _load_afrisenti()
    nolly_df   = _load_nollysenti()
    fpb_df     = _load_financial_phrasebank()
    hate_df    = _load_naijahate()

    all_dfs = [df for df in [naija_df, afri_df, nolly_df, fpb_df, hate_df] if not df.empty]

    if not all_dfs:
        logger.error("All datasets failed to load. Check internet connection and HuggingFace access.")
        sys.exit(1)

    combined = pd.concat(all_dfs, ignore_index=True)
    combined = _process_combined(combined)

    # ── Save splits ───────────────────────────────────────────────────────────
    LABEL_NAMES = {0: "negative", 1: "neutral", 2: "positive"}
    for split_name in ["train", "val", "test"]:
        split_df = combined[combined["split"] == split_name][["text", "label", "source"]]
        out_path = OUTPUT_DIR / f"{split_name}.csv"
        split_df.to_csv(out_path, index=False)
        dist = {LABEL_NAMES[k]: v for k, v in split_df["label"].value_counts().sort_index().items()}
        logger.success("Saved {} — {} rows | {}", out_path.name, len(split_df), dist)

    # ── Source breakdown ──────────────────────────────────────────────────────
    logger.success("=" * 65)
    logger.success("DATASET PREPARATION COMPLETE")
    logger.success("Total rows (all splits combined): {}", len(combined))
    logger.success("")
    logger.success("Rows by source dataset:")
    for source, count in combined["source"].value_counts().items():
        logger.success("  {:<30} {:>6}", source, count)
    logger.success("")
    logger.success("Overall label distribution:")
    for label_int, count in combined["label"].value_counts().sort_index().items():
        pct = count / len(combined) * 100
        logger.success("  {} ({:<8}) {:>6}  ({:.1f}%)", label_int, LABEL_NAMES[label_int], count, pct)
    logger.success("=" * 65)
    logger.info("Next step: run src/preprocessing/clean_bank_reviews.py")


if __name__ == "__main__":
    main()

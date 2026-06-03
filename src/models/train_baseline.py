"""
Baseline model training (Step 5 of the data flow).
Trains three TF-IDF based classifiers on the prepared training data.
No GPU required — runs fine on a laptop.

Models trained:
    1. TF-IDF + Logistic Regression
    2. TF-IDF + Linear SVM
    3. TF-IDF + Multinomial Naive Bayes

Outputs:
    models/baselines/tfidf_lr.joblib
    models/baselines/tfidf_svm.joblib
    models/baselines/tfidf_nb.joblib
    models/results/baseline_*.json  (one per model)

Run:
    python src/models/train_baseline.py
"""
from __future__ import annotations

import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import joblib
import pandas as pd
import numpy as np
from loguru import logger
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_class_weight

from src.config import settings
from src.models.evaluate import evaluate_predictions, save_results, print_report, compare_models


# ── Hyperparameters (Section 8.2 of spec) ────────────────────────────────────
TFIDF_PARAMS = dict(
    max_features=50_000,
    ngram_range=(1, 2),
    sublinear_tf=True,        # log-scaling TF improves performance on short texts
    min_df=2,                  # ignore tokens appearing in < 2 docs (noise reduction)
    strip_accents="unicode",
    analyzer="word",
)

LR_PARAMS = dict(C=1.0, max_iter=1000, class_weight="balanced", solver="lbfgs", multi_class="multinomial")
SVM_PARAMS = dict(C=1.0, class_weight="balanced", max_iter=2000)
NB_PARAMS = dict(alpha=1.0)   # NB does not support class_weight — handle via sample weights

MODELS = {
    "tfidf_lr": ("TF-IDF + Logistic Regression", LogisticRegression(**LR_PARAMS)),
    "tfidf_svm": ("TF-IDF + Linear SVM", LinearSVC(**SVM_PARAMS)),
    "tfidf_nb": ("TF-IDF + Naive Bayes", MultinomialNB(**NB_PARAMS)),
}


def load_split(split: str) -> tuple[list[str], list[int]]:
    """Load text and label arrays from a processed CSV split."""
    path = settings.DATA_PROCESSED / f"{split}.csv"
    if not path.exists():
        logger.error("Missing file: {}. Run prepare_datasets.py first.", path)
        sys.exit(1)
    df = pd.read_csv(path)
    df = df.dropna(subset=["text", "label"])
    df["label"] = df["label"].astype(int)
    logger.info("Loaded {} — {} rows | labels: {}", split, len(df), df["label"].value_counts().to_dict())
    return df["text"].tolist(), df["label"].tolist()


def get_sample_weights(y_train: list[int]) -> np.ndarray:
    """
    Compute per-sample weights to balance class distribution.
    Used for NB (which doesn't support class_weight parameter directly).
    """
    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    weight_map = dict(zip(classes, weights))
    return np.array([weight_map[label] for label in y_train])


def train_and_evaluate(
    model_key: str,
    model_name: str,
    classifier,
    X_train, y_train,
    X_val, y_val,
    X_test, y_test,
) -> dict:
    """Train a single pipeline, evaluate on val + test, save model and results."""
    logger.info("─" * 50)
    logger.info("Training: {}", model_name)

    vectoriser = TfidfVectorizer(**TFIDF_PARAMS)
    pipeline = Pipeline([("tfidf", vectoriser), ("clf", classifier)])

    # Fit — NB gets sample weights, others use class_weight='balanced' built-in
    if model_key == "tfidf_nb":
        sample_weights = get_sample_weights(y_train)
        pipeline.fit(X_train, y_train, clf__sample_weight=sample_weights)
    else:
        pipeline.fit(X_train, y_train)

    logger.success("Training complete.")

    # ── Evaluate on val ───────────────────────────────────────────────────────
    y_val_pred = pipeline.predict(X_val)
    val_results = evaluate_predictions(y_val, y_val_pred, model_name, dataset_split="val")
    logger.info("Val macro-F1: {:.4f}", val_results["macro_f1"])

    # ── Evaluate on test ──────────────────────────────────────────────────────
    y_test_pred = pipeline.predict(X_test)
    test_results = evaluate_predictions(y_test, y_test_pred, model_name, dataset_split="test")
    print_report(test_results)

    # ── Save model ────────────────────────────────────────────────────────────
    baseline_dir = Path(settings.BASELINE_PATH)
    baseline_dir.mkdir(parents=True, exist_ok=True)
    model_path = baseline_dir / f"{model_key}.joblib"
    joblib.dump(pipeline, model_path)
    logger.success("Saved model → {}", model_path)

    # ── Save results ──────────────────────────────────────────────────────────
    test_results["val_macro_f1"] = val_results["macro_f1"]
    results_path = save_results(test_results, settings.MODELS_RESULTS)
    logger.success("Saved results → {}", results_path)

    return test_results


def main() -> None:
    logger.info("=" * 60)
    logger.info("BASELINE MODEL TRAINING")
    logger.info("=" * 60)

    # ── Load data ─────────────────────────────────────────────────────────────
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")
    X_test, y_test = load_split("test")

    all_results = []

    for model_key, (model_name, classifier) in MODELS.items():
        results = train_and_evaluate(
            model_key, model_name, classifier,
            X_train, y_train,
            X_val, y_val,
            X_test, y_test,
        )
        all_results.append(results)

    # ── Comparison table ──────────────────────────────────────────────────────
    logger.success("=" * 60)
    logger.success("ALL BASELINES COMPLETE")
    compare_models(settings.MODELS_RESULTS)

    best = max(all_results, key=lambda r: r["macro_f1"])
    logger.success("Best baseline: {} | Macro-F1: {:.4f}", best["model_name"], best["macro_f1"])
    logger.info("Next step: fine-tune transformer on Kaggle → notebooks/04_transformer_training.ipynb")


if __name__ == "__main__":
    main()

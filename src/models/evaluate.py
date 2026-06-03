"""
Evaluation utilities shared by baseline and transformer training scripts.
All model evaluation goes through these functions — never compute metrics inline.

Public functions:
    evaluate_predictions()  — compute all metrics from y_true / y_pred arrays
    save_results()          — persist results JSON to models/results/
    print_report()          — pretty-print to console
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score,
)

LABEL_NAMES = {0: "negative", 1: "neutral", 2: "positive"}
INT_LABELS = [0, 1, 2]


def evaluate_predictions(
    y_true: list[int] | np.ndarray,
    y_pred: list[int] | np.ndarray,
    model_name: str,
    dataset_split: str = "test",
) -> dict[str, Any]:
    """
    Compute full evaluation metrics.

    Returns a dict with:
        model_name, dataset_split, macro_f1, weighted_f1, accuracy,
        per_class_f1, confusion_matrix, classification_report, evaluated_at
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    accuracy = float(accuracy_score(y_true, y_pred))

    # Per-class F1
    per_class = f1_score(y_true, y_pred, average=None, labels=INT_LABELS, zero_division=0)
    per_class_f1 = {LABEL_NAMES[i]: float(per_class[i]) for i in INT_LABELS}

    # Confusion matrix as nested list (JSON-serialisable)
    cm = confusion_matrix(y_true, y_pred, labels=INT_LABELS).tolist()

    # Full sklearn classification report as string
    report = classification_report(
        y_true, y_pred,
        labels=INT_LABELS,
        target_names=[LABEL_NAMES[i] for i in INT_LABELS],
        zero_division=0,
    )

    return {
        "model_name": model_name,
        "dataset_split": dataset_split,
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "accuracy": round(accuracy, 4),
        "per_class_f1": per_class_f1,
        "confusion_matrix": cm,
        "confusion_matrix_labels": [LABEL_NAMES[i] for i in INT_LABELS],
        "classification_report": report,
        "n_samples": int(len(y_true)),
        "evaluated_at": datetime.utcnow().isoformat(),
    }


def save_results(results: dict, output_dir: Path, filename: str | None = None) -> Path:
    """
    Save evaluation results dict to a JSON file in output_dir.
    filename defaults to {model_name}_{timestamp}.json
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    if filename is None:
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        safe_name = results["model_name"].replace("/", "_").replace(" ", "_")
        filename = f"{safe_name}_{ts}.json"

    out_path = output_dir / filename

    # Remove non-serialisable numpy types just in case
    def _serialise(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f"Not serialisable: {type(obj)}")

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=_serialise)

    return out_path


def print_report(results: dict) -> None:
    """Pretty-print evaluation results to stdout."""
    print("\n" + "=" * 60)
    print(f"  Model:    {results['model_name']}")
    print(f"  Split:    {results['dataset_split']}")
    print(f"  Samples:  {results['n_samples']}")
    print("=" * 60)
    print(f"  Macro-F1:    {results['macro_f1']:.4f}  ← primary metric")
    print(f"  Weighted-F1: {results['weighted_f1']:.4f}")
    print(f"  Accuracy:    {results['accuracy']:.4f}")
    print("-" * 60)
    print("  Per-class F1:")
    for label, score in results["per_class_f1"].items():
        bar = "█" * int(score * 20)
        print(f"    {label:<12} {score:.4f}  {bar}")
    print("-" * 60)
    print("  Confusion matrix (rows=true, cols=pred):")
    col_labels = results["confusion_matrix_labels"]
    header = "              " + "  ".join(f"{l[:7]:>7}" for l in col_labels)
    print(header)
    for i, row in enumerate(results["confusion_matrix"]):
        row_str = "  ".join(f"{v:>7}" for v in row)
        print(f"    {col_labels[i]:<10}  {row_str}")
    print("-" * 60)
    print(results["classification_report"])
    print("=" * 60 + "\n")


def load_results(results_dir: Path) -> list[dict]:
    """Load all saved result JSON files from a directory, sorted by macro_f1 desc."""
    results = []
    for path in results_dir.glob("*.json"):
        try:
            with open(path) as f:
                results.append(json.load(f))
        except Exception:
            continue
    return sorted(results, key=lambda r: r.get("macro_f1", 0), reverse=True)


def compare_models(results_dir: Path) -> None:
    """Print a comparison table of all saved model results."""
    all_results = load_results(results_dir)
    if not all_results:
        print("No results found in", results_dir)
        return

    print("\n" + "=" * 70)
    print(f"  {'Model':<30} {'Macro-F1':>10} {'Weighted-F1':>12} {'Accuracy':>10}")
    print("=" * 70)
    for r in all_results:
        marker = "  ← BEST" if r == all_results[0] else ""
        print(
            f"  {r['model_name']:<30} "
            f"{r['macro_f1']:>10.4f} "
            f"{r['weighted_f1']:>12.4f} "
            f"{r['accuracy']:>10.4f}"
            f"{marker}"
        )
    print("=" * 70 + "\n")

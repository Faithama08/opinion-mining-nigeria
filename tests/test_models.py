"""
Tests for model evaluation utilities and baseline training logic.
No GPU or internet required — all tests use synthetic data.

Run: pytest tests/test_models.py -v
"""
import sys
import json
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from src.models.evaluate import (
    evaluate_predictions,
    save_results,
    print_report,
    load_results,
    compare_models,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def perfect_predictions():
    """All predictions match true labels — max scores."""
    y_true = [0, 0, 1, 1, 2, 2, 0, 1, 2]
    y_pred = [0, 0, 1, 1, 2, 2, 0, 1, 2]
    return y_true, y_pred


@pytest.fixture
def mixed_predictions():
    """Realistic predictions with some errors."""
    y_true = [0, 0, 0, 1, 1, 1, 2, 2, 2, 0, 1, 2]
    y_pred = [0, 0, 1, 1, 1, 2, 2, 2, 0, 1, 0, 2]
    return y_true, y_pred


@pytest.fixture
def imbalanced_predictions():
    """Heavy class imbalance — tests macro vs weighted F1 difference."""
    # 80 negatives, 10 neutral, 10 positive
    y_true = [0] * 80 + [1] * 10 + [2] * 10
    y_pred = [0] * 80 + [1] * 5 + [0] * 5 + [2] * 8 + [0] * 2
    return y_true, y_pred


# ── evaluate_predictions ──────────────────────────────────────────────────────

class TestEvaluatePredictions:
    def test_perfect_scores(self, perfect_predictions):
        y_true, y_pred = perfect_predictions
        results = evaluate_predictions(y_true, y_pred, "test_model")
        assert results["macro_f1"] == 1.0
        assert results["accuracy"] == 1.0
        assert results["weighted_f1"] == 1.0

    def test_result_keys_present(self, mixed_predictions):
        y_true, y_pred = mixed_predictions
        results = evaluate_predictions(y_true, y_pred, "test_model")
        required_keys = [
            "model_name", "dataset_split", "macro_f1", "weighted_f1",
            "accuracy", "per_class_f1", "confusion_matrix",
            "confusion_matrix_labels", "classification_report",
            "n_samples", "evaluated_at",
        ]
        for key in required_keys:
            assert key in results, f"Missing key: {key}"

    def test_model_name_stored(self, mixed_predictions):
        y_true, y_pred = mixed_predictions
        results = evaluate_predictions(y_true, y_pred, "AfriBERTa-large", "test")
        assert results["model_name"] == "AfriBERTa-large"
        assert results["dataset_split"] == "test"

    def test_n_samples_correct(self, mixed_predictions):
        y_true, y_pred = mixed_predictions
        results = evaluate_predictions(y_true, y_pred, "m")
        assert results["n_samples"] == len(y_true)

    def test_per_class_f1_has_all_labels(self, mixed_predictions):
        y_true, y_pred = mixed_predictions
        results = evaluate_predictions(y_true, y_pred, "m")
        assert set(results["per_class_f1"].keys()) == {"negative", "neutral", "positive"}

    def test_confusion_matrix_shape(self, mixed_predictions):
        y_true, y_pred = mixed_predictions
        results = evaluate_predictions(y_true, y_pred, "m")
        cm = results["confusion_matrix"]
        assert len(cm) == 3
        assert all(len(row) == 3 for row in cm)

    def test_confusion_matrix_sums_to_n(self, mixed_predictions):
        y_true, y_pred = mixed_predictions
        results = evaluate_predictions(y_true, y_pred, "m")
        total = sum(sum(row) for row in results["confusion_matrix"])
        assert total == len(y_true)

    def test_macro_f1_range(self, mixed_predictions):
        y_true, y_pred = mixed_predictions
        results = evaluate_predictions(y_true, y_pred, "m")
        assert 0.0 <= results["macro_f1"] <= 1.0

    def test_imbalanced_macro_lower_than_weighted(self, imbalanced_predictions):
        """
        With heavy class imbalance, macro-F1 should be lower than weighted-F1
        because macro averages equally across classes (penalising poor minority performance).
        """
        y_true, y_pred = imbalanced_predictions
        results = evaluate_predictions(y_true, y_pred, "m")
        assert results["macro_f1"] <= results["weighted_f1"]

    def test_accepts_numpy_arrays(self, mixed_predictions):
        y_true, y_pred = mixed_predictions
        results = evaluate_predictions(np.array(y_true), np.array(y_pred), "m")
        assert results["macro_f1"] >= 0.0

    def test_scores_are_rounded_to_4dp(self, mixed_predictions):
        y_true, y_pred = mixed_predictions
        results = evaluate_predictions(y_true, y_pred, "m")
        for key in ["macro_f1", "weighted_f1", "accuracy"]:
            val = results[key]
            assert val == round(val, 4)

    def test_classification_report_is_string(self, mixed_predictions):
        y_true, y_pred = mixed_predictions
        results = evaluate_predictions(y_true, y_pred, "m")
        assert isinstance(results["classification_report"], str)
        assert "negative" in results["classification_report"]


# ── save_results ──────────────────────────────────────────────────────────────

class TestSaveResults:
    def test_saves_json_file(self, mixed_predictions):
        y_true, y_pred = mixed_predictions
        results = evaluate_predictions(y_true, y_pred, "save_test_model")
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = save_results(results, Path(tmpdir))
            assert out_path.exists()
            assert out_path.suffix == ".json"

    def test_saved_file_is_valid_json(self, mixed_predictions):
        y_true, y_pred = mixed_predictions
        results = evaluate_predictions(y_true, y_pred, "json_test_model")
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = save_results(results, Path(tmpdir))
            with open(out_path) as f:
                loaded = json.load(f)
            assert loaded["model_name"] == "json_test_model"
            assert loaded["macro_f1"] == results["macro_f1"]

    def test_custom_filename(self, mixed_predictions):
        y_true, y_pred = mixed_predictions
        results = evaluate_predictions(y_true, y_pred, "m")
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = save_results(results, Path(tmpdir), filename="custom_name.json")
            assert out_path.name == "custom_name.json"

    def test_creates_output_dir_if_missing(self, mixed_predictions):
        y_true, y_pred = mixed_predictions
        results = evaluate_predictions(y_true, y_pred, "m")
        with tempfile.TemporaryDirectory() as tmpdir:
            new_dir = Path(tmpdir) / "nested" / "results"
            assert not new_dir.exists()
            out_path = save_results(results, new_dir)
            assert new_dir.exists()
            assert out_path.exists()


# ── load_results + compare_models ────────────────────────────────────────────

class TestLoadAndCompare:
    def _save_fake_results(self, tmpdir, model_name, macro_f1):
        results = {
            "model_name": model_name,
            "dataset_split": "test",
            "macro_f1": macro_f1,
            "weighted_f1": macro_f1,
            "accuracy": macro_f1,
            "per_class_f1": {"negative": macro_f1, "neutral": macro_f1, "positive": macro_f1},
            "confusion_matrix": [[10, 0, 0], [0, 10, 0], [0, 0, 10]],
            "confusion_matrix_labels": ["negative", "neutral", "positive"],
            "classification_report": "fake",
            "n_samples": 30,
            "evaluated_at": "2026-01-01T00:00:00",
        }
        path = Path(tmpdir) / f"{model_name}.json"
        with open(path, "w") as f:
            json.dump(results, f)

    def test_load_results_sorted_by_f1_desc(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            self._save_fake_results(tmpdir, "model_a", 0.75)
            self._save_fake_results(tmpdir, "model_b", 0.90)
            self._save_fake_results(tmpdir, "model_c", 0.82)
            loaded = load_results(Path(tmpdir))
            f1s = [r["macro_f1"] for r in loaded]
            assert f1s == sorted(f1s, reverse=True)

    def test_load_results_empty_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            loaded = load_results(Path(tmpdir))
            assert loaded == []

    def test_compare_models_runs_without_error(self, capsys):
        with tempfile.TemporaryDirectory() as tmpdir:
            self._save_fake_results(tmpdir, "model_a", 0.75)
            self._save_fake_results(tmpdir, "model_b", 0.90)
            compare_models(Path(tmpdir))
            captured = capsys.readouterr()
            assert "model_b" in captured.out
            assert "BEST" in captured.out


# ── print_report ──────────────────────────────────────────────────────────────

class TestPrintReport:
    def test_print_report_runs(self, mixed_predictions, capsys):
        y_true, y_pred = mixed_predictions
        results = evaluate_predictions(y_true, y_pred, "PrintTestModel")
        print_report(results)
        captured = capsys.readouterr()
        assert "PrintTestModel" in captured.out
        assert "Macro-F1" in captured.out
        assert "negative" in captured.out
        assert "neutral" in captured.out
        assert "positive" in captured.out

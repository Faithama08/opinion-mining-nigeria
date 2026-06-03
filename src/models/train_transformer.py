"""
Transformer fine-tuning script (Step 6 of the data flow).
Designed to run on Kaggle (T4/P100 GPU, internet ON).

Trains and evaluates:
    - AfriBERTa    (castorini/afriberta_large)      ← primary
    - AfroXLM-R    (Davlan/afro-xlmr-large)         ← secondary
    - XLM-R base   (xlm-roberta-base)               ← multilingual reference

Best model (by val macro-F1) is saved and everything else is discarded.

Kaggle output path: /kaggle/working/best_model/
Local path (after downloading): models/best_model/

Run on Kaggle:
    !python src/models/train_transformer.py --model afroberta
    !python src/models/train_transformer.py --model afro-xlmr
    !python src/models/train_transformer.py --model xlm-r

Run locally (CPU, for smoke-testing only — will be slow):
    python src/models/train_transformer.py --model afroberta --epochs 1 --batch_size 4 --max_samples 200
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
from loguru import logger
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)
from torch.optim import AdamW
from sklearn.utils.class_weight import compute_class_weight

from src.models.evaluate import evaluate_predictions, save_results, print_report

# ── Model registry ────────────────────────────────────────────────────────────
MODEL_REGISTRY = {
    "afroberta": {
        "hf_name": "castorini/afriberta_large",
        "display_name": "AfriBERTa-large",
    },
    "afro-xlmr": {
        "hf_name": "Davlan/afro-xlmr-large",
        "display_name": "AfroXLM-R-large",
    },
    "xlm-r": {
        "hf_name": "xlm-roberta-base",
        "display_name": "XLM-RoBERTa-base",
    },
}

NUM_LABELS = 3
LABEL_NAMES = ["negative", "neutral", "positive"]  # indices 0, 1, 2

# ── Detect Kaggle environment ─────────────────────────────────────────────────
IS_KAGGLE = Path("/kaggle/working").exists()

if IS_KAGGLE:
    DATA_PROCESSED = Path("/kaggle/working/data/processed")
    MODEL_OUTPUT_DIR = Path("/kaggle/working/best_model")
    RESULTS_DIR = Path("/kaggle/working/models/results")
else:
    # Running locally
    ROOT = Path(__file__).resolve().parents[2]
    try:
        from src.config import settings
        DATA_PROCESSED = settings.DATA_PROCESSED
        MODEL_OUTPUT_DIR = Path(settings.MODEL_PATH)
        RESULTS_DIR = settings.MODELS_RESULTS
    except Exception:
        DATA_PROCESSED = ROOT / "data" / "processed"
        MODEL_OUTPUT_DIR = ROOT / "models" / "best_model"
        RESULTS_DIR = ROOT / "models" / "results"


# ══════════════════════════════════════════════════════════════════════════════
# Dataset
# ══════════════════════════════════════════════════════════════════════════════

class SentimentDataset(Dataset):
    """PyTorch Dataset wrapping tokenised review texts and integer labels."""

    def __init__(
        self,
        texts: list[str],
        labels: list[int],
        tokenizer,
        max_length: int = 128,
    ):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


# ══════════════════════════════════════════════════════════════════════════════
# Data loading
# ══════════════════════════════════════════════════════════════════════════════

def load_split(split: str, max_samples: int | None = None) -> tuple[list[str], list[int]]:
    path = DATA_PROCESSED / f"{split}.csv"
    if not path.exists():
        logger.error("Missing: {}. Run prepare_datasets.py first.", path)
        sys.exit(1)
    df = pd.read_csv(path).dropna(subset=["text", "label"])
    df["label"] = df["label"].astype(int)
    if max_samples:
        # Stratified sample to preserve class balance during smoke tests
        df = df.groupby("label", group_keys=False).apply(
            lambda x: x.sample(min(len(x), max_samples // NUM_LABELS), random_state=42)
        )
    logger.info("{} split: {} rows | {}", split, len(df), df["label"].value_counts().to_dict())
    return df["text"].tolist(), df["label"].tolist()


# ══════════════════════════════════════════════════════════════════════════════
# Training loop
# ══════════════════════════════════════════════════════════════════════════════

def compute_class_weights_tensor(y_train: list[int], device: torch.device) -> torch.Tensor:
    """Compute balanced class weights for CrossEntropyLoss."""
    classes = np.array([0, 1, 2])
    weights = compute_class_weight("balanced", classes=classes, y=np.array(y_train))
    return torch.tensor(weights, dtype=torch.float).to(device)


def train_one_epoch(
    model,
    loader: DataLoader,
    optimizer,
    scheduler,
    loss_fn,
    device: torch.device,
    epoch: int,
) -> float:
    """Run one full training epoch. Returns mean loss."""
    model.train()
    total_loss = 0.0
    n_batches = len(loader)

    for batch_idx, batch in enumerate(loader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        # Some models have token_type_ids, some don't
        token_type_ids = batch.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(device)

        optimizer.zero_grad()

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        logits = outputs.logits
        loss = loss_fn(logits, labels)
        loss.backward()

        # Gradient clipping — prevents exploding gradients with transformers
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        scheduler.step()
        total_loss += loss.item()

        if (batch_idx + 1) % 50 == 0 or (batch_idx + 1) == n_batches:
            logger.info(
                "  Epoch {} | Batch {}/{} | Loss: {:.4f}",
                epoch, batch_idx + 1, n_batches, loss.item()
            )

    return total_loss / n_batches


@torch.no_grad()
def evaluate_epoch(
    model,
    loader: DataLoader,
    loss_fn,
    device: torch.device,
) -> tuple[float, list[int], list[int]]:
    """Evaluate on a dataloader. Returns (mean_loss, y_true, y_pred)."""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        token_type_ids = batch.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        logits = outputs.logits
        loss = loss_fn(logits, labels)
        total_loss += loss.item()

        preds = torch.argmax(logits, dim=-1).cpu().numpy().tolist()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy().tolist())

    return total_loss / len(loader), all_labels, all_preds


# ══════════════════════════════════════════════════════════════════════════════
# Main training function
# ══════════════════════════════════════════════════════════════════════════════

def train_model(
    model_key: str,
    epochs: int = 5,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
    max_length: int = 128,
    warmup_ratio: float = 0.1,
    weight_decay: float = 0.01,
    patience: int = 2,
    max_samples: int | None = None,
) -> dict:
    """
    Full training loop for one transformer model.
    Returns the best evaluation results dict.
    """
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model key '{model_key}'. Choose from: {list(MODEL_REGISTRY)}")

    model_info = MODEL_REGISTRY[model_key]
    hf_name = model_info["hf_name"]
    display_name = model_info["display_name"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("=" * 60)
    logger.info("Training: {}", display_name)
    logger.info("HuggingFace: {}", hf_name)
    logger.info("Device: {}", device)
    logger.info("Epochs: {} | Batch size: {} | LR: {}", epochs, batch_size, learning_rate)
    logger.info("=" * 60)

    # ── Load data ─────────────────────────────────────────────────────────────
    X_train, y_train = load_split("train", max_samples)
    X_val, y_val = load_split("val", max_samples)
    X_test, y_test = load_split("test", max_samples)

    # ── Tokeniser + model ─────────────────────────────────────────────────────
    logger.info("Loading tokeniser and model from HuggingFace: {}", hf_name)
    tokenizer = AutoTokenizer.from_pretrained(hf_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        hf_name,
        num_labels=NUM_LABELS,
        id2label={i: l for i, l in enumerate(LABEL_NAMES)},
        label2id={l: i for i, l in enumerate(LABEL_NAMES)},
        ignore_mismatched_sizes=True,
    )
    model.to(device)

    # ── Datasets + loaders ────────────────────────────────────────────────────
    train_dataset = SentimentDataset(X_train, y_train, tokenizer, max_length)
    val_dataset = SentimentDataset(X_val, y_val, tokenizer, max_length)
    test_dataset = SentimentDataset(X_test, y_test, tokenizer, max_length)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size * 2, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size * 2, shuffle=False, num_workers=2)

    # ── Loss, optimiser, scheduler ────────────────────────────────────────────
    class_weights = compute_class_weights_tensor(y_train, device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)

    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    # ── Training with early stopping ──────────────────────────────────────────
    best_val_f1 = 0.0
    best_epoch = 0
    patience_counter = 0
    best_model_state = None
    epoch_log = []

    for epoch in range(1, epochs + 1):
        logger.info("\nEpoch {}/{}", epoch, epochs)

        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, loss_fn, device, epoch)
        val_loss, y_val_true, y_val_pred = evaluate_epoch(model, val_loader, loss_fn, device)
        val_results = evaluate_predictions(y_val_true, y_val_pred, display_name, "val")
        val_f1 = val_results["macro_f1"]

        logger.info(
            "  Train loss: {:.4f} | Val loss: {:.4f} | Val macro-F1: {:.4f}",
            train_loss, val_loss, val_f1
        )

        epoch_log.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_macro_f1": round(val_f1, 4),
        })

        # Early stopping check
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            patience_counter = 0
            # Save best model state in memory
            import copy
            best_model_state = copy.deepcopy(model.state_dict())
            logger.success("  ✓ New best val macro-F1: {:.4f} (epoch {})", best_val_f1, best_epoch)
        else:
            patience_counter += 1
            logger.info("  No improvement. Patience: {}/{}", patience_counter, patience)
            if patience_counter >= patience:
                logger.info("  Early stopping triggered at epoch {}.", epoch)
                break

    # ── Restore best model + final test evaluation ────────────────────────────
    logger.info("\nRestoring best model from epoch {}...", best_epoch)
    model.load_state_dict(best_model_state)

    _, y_test_true, y_test_pred = evaluate_epoch(model, test_loader, loss_fn, device)
    test_results = evaluate_predictions(y_test_true, y_test_pred, display_name, "test")
    test_results["best_epoch"] = best_epoch
    test_results["best_val_macro_f1"] = best_val_f1
    test_results["epoch_log"] = epoch_log
    test_results["hyperparams"] = {
        "hf_model": hf_name,
        "epochs_run": epoch,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "max_length": max_length,
        "warmup_ratio": warmup_ratio,
        "weight_decay": weight_decay,
    }

    print_report(test_results)

    # ── Save model ────────────────────────────────────────────────────────────
    MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(MODEL_OUTPUT_DIR))
    tokenizer.save_pretrained(str(MODEL_OUTPUT_DIR))

    # Save a metadata file alongside the model
    meta_path = MODEL_OUTPUT_DIR / "training_metadata.json"
    with open(meta_path, "w") as f:
        # Remove non-serialisable epoch_log numpy types
        json.dump(test_results, f, indent=2, default=str)

    logger.success("Model saved → {}", MODEL_OUTPUT_DIR)
    logger.success("Metadata saved → {}", meta_path)

    # ── Save results JSON ─────────────────────────────────────────────────────
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_path = save_results(test_results, RESULTS_DIR)
    logger.success("Results saved → {}", results_path)

    if IS_KAGGLE:
        logger.success("=" * 60)
        logger.success("KAGGLE: Download your model from:")
        logger.success("  /kaggle/working/best_model/")
        logger.success("Place it in your local: models/best_model/")
        logger.success("=" * 60)

    return test_results


# ══════════════════════════════════════════════════════════════════════════════
# CLI entry point
# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune a transformer for sentiment classification.")
    parser.add_argument(
        "--model", type=str, default="afroberta",
        choices=list(MODEL_REGISTRY.keys()),
        help="Which model to train. Default: afroberta",
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument(
        "--max_samples", type=int, default=None,
        help="Limit samples per split (for smoke testing only). Omit for full training."
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_model(
        model_key=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_length=args.max_length,
        patience=args.patience,
        max_samples=args.max_samples,
    )

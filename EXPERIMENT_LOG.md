# Experiment Log

Track every model run here. One row per experiment. This feeds directly into your final report's results section.

---

## Baseline Models

| Date | Model | Dataset | Train macro-F1 | Val macro-F1 | Test macro-F1 | Notes |
|------|-------|---------|---------------|-------------|--------------|-------|
| | TF-IDF + LR | NaijaSenti+AfriSenti | | | | |
| | TF-IDF + SVM | NaijaSenti+AfriSenti | | | | |
| | TF-IDF + NB | NaijaSenti+AfriSenti | | | | |

---

## Transformer Models

| Date | Model | Dataset | Epochs | LR | Val macro-F1 | Test macro-F1 | Selected? | Notes |
|------|-------|---------|--------|-----|-------------|--------------|-----------|-------|
| | AfriBERTa | NaijaSenti+AfriSenti | | 2e-5 | | | | |
| | AfroXLM-R | NaijaSenti+AfriSenti | | 2e-5 | | | | |
| | XLM-R | NaijaSenti+AfriSenti | | 2e-5 | | | | |

---

## Clustering Runs

| Date | Embedding model | min_cluster_size | min_samples | Num clusters | Noise % | Notes |
|------|----------------|-----------------|------------|-------------|---------|-------|
| | | | | | | |

---

## Observations

Add any interesting findings, surprises, or errors here during development:

- 

---

## Final selected model

**Model name:**
**Test macro-F1:**
**Reason for selection:**

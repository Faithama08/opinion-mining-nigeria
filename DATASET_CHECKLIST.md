# Dataset Download Checklist

Complete this before running any code. Check each box when done.

---

## 1. NaijaSenti
- [ ] HuggingFace account created at https://huggingface.co
- [ ] Downloaded with: `from datasets import load_dataset; ds = load_dataset("HausaLandAI/naijasenti")`
- [ ] Verified: contains train/validation/test splits
- [ ] Verified: languages present — hausa, igbo, yoruba, pidgin
- [ ] Verified: label column contains pos/neg/neu values
- [ ] Saved to: `data/raw/naijasenti/`

## 2. AfriSenti-SemEval
- [ ] Downloaded with: `load_dataset("shmuhammad/AfriSenti-twitter-sentiment")`
- [ ] Verified: pcm (Nigerian Pidgin), hau, ibo, yor subsets present
- [ ] Verified: 3-class labels (positive, negative, neutral)
- [ ] Saved to: `data/raw/afrisenti/`

## 3. Nigerian Bank Reviews (Primary deployment corpus)
- [ ] Downloaded with: `load_dataset("Federal-University-Lokoja/Bank-Review")`
- [ ] Verified: contains review text, bank name, star rating, date columns
- [ ] Noted: NO gold sentiment labels — this corpus is for inference ONLY
- [ ] Saved to: `data/raw/bank_reviews/`
- [ ] Checked license: Apache-2.0 ✓

## 4. (Optional) CFPB Consumer Complaint Database
- [ ] Downloaded from: https://www.consumerfinance.gov/data-research/consumer-complaints/
- [ ] Saved to: `data/raw/cfpb/`
- [ ] Noted: English only, US domain — evaluate domain mismatch carefully

---

## Combined training data check (after prepare_datasets.py)
- [ ] `data/processed/train.csv` exists
- [ ] `data/processed/val.csv` exists
- [ ] `data/processed/test.csv` exists
- [ ] All three files have columns: `text`, `label` (0/1/2)
- [ ] Class distribution is roughly known (document in EXPERIMENT_LOG.md)
- [ ] `data/processed/bank_reviews_clean.csv` exists with columns: `review_id`, `bank_name`, `raw_text`, `clean_text`, `star_rating`, `review_date`

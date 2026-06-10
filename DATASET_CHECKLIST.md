# Dataset Download Checklist

Complete this before running any code.
Check each box when done. Run `python src/preprocessing/prepare_datasets.py` only after ALL boxes are ticked.

---

## Dataset 1 — NaijaSenti (Primary training)
**Source:** Muhammad et al. (2022) — NaijaSenti: A Nigerian Twitter Sentiment Corpus  
**HuggingFace:** `HausaLandAI/naijasenti`  
**License:** Open (CC)  
**Size:** ~30,000 tweets per language  

- [ ] HuggingFace account created at https://huggingface.co
- [ ] Loaded with: `load_dataset("HausaLandAI/naijasenti", "pidgin")`
- [ ] Verified: languages present — hausa, igbo, yoruba, pidgin
- [ ] Verified: label column contains positive / negative / neutral values
- [ ] Verified: train / validation / test splits present

---

## Dataset 2 — AfriSenti-SemEval (Primary training)
**Source:** Muhammad et al. (2023) — AfriSenti-SemEval Shared Task 12  
**HuggingFace:** `shmuhammad/AfriSenti-twitter-sentiment`  
**License:** Open  
**Size:** ~14,000 across Nigerian language subsets  

- [ ] Loaded with: `load_dataset("shmuhammad/AfriSenti-twitter-sentiment", "pcm")`
- [ ] Verified: subsets pcm, hau, ibo, yor are present
- [ ] Verified: 3-class labels (positive, negative, neutral)
- [ ] Verified: train / validation / test splits present

---

## Dataset 3 — Nigerian Bank Reviews (Inference corpus — NO training)
**Source:** Federal University Lokoja — Google Play Store corpus  
**HuggingFace:** `Federal-University-Lokoja/Bank-Review`  
**License:** Apache-2.0  
**Important:** This corpus has NO gold sentiment labels. Use ONLY for inference and dashboard.  

- [ ] Loaded with: `load_dataset("Federal-University-Lokoja/Bank-Review")`
- [ ] Verified: contains review text, bank name, star rating, date columns
- [ ] Confirmed: NOT used for model training
- [ ] Saved to: `data/raw/bank_reviews/`
- [ ] Confirmed license: Apache-2.0 ✓

---

## Dataset 4 — NollySenti (Cross-domain training) ← NEW
**Source:** Shode, Adelani, Peng & Feldman (ACL 2023) — NollySenti: Leveraging Transfer Learning  
and Machine Translation for Nigerian Movie Sentiment Classification  
**HuggingFace:** `Davlan/nollysenti`  
**License:** CC-BY-SA 4.0  
**Size:** 6,432 rows across 5 language subsets (en, ha, ig, pcm, yo)  
**Why it's included:** Provides cross-domain coverage (movie reviews vs Twitter) — important  
because the bank reviews corpus is also review-style, not Twitter-style.  
**Note:** Binary labels only (positive / negative) — no neutral class in this dataset.  

- [ ] Loaded with: `load_dataset("Davlan/nollysenti", "pcm")`
- [ ] Verified: subsets en, ha, ig, pcm, yo are available
- [ ] Verified: labels are "positive" / "negative" (binary)
- [ ] Verified: train / validation / test splits present
- [ ] Confirmed label mapping: positive→2, negative→0 (no neutral rows produced)
- [ ] Cite in report: Shode et al. (2023), ACL 2023, pp. 986–998

---

## Dataset 5 — FinancialPhraseBank (Financial domain training) ← NEW
**Source:** Malo, Sinha, Korhonen, Wallenius & Takala (2014) — Good debt or bad debt:  
Detecting semantic orientations in economic texts. JASIST 65(4), 782–796.  
**HuggingFace:** `takala/financial_phrasebank`  
**License:** CC-BY-NC-SA 3.0 (non-commercial research use)  
**Config used:** `sentences_75agree` (3,453 sentences with ≥75% annotator agreement)  
**Why it's included:** Teaches the model financial vocabulary and domain-specific  
sentiment — directly relevant to bank app complaint language (OTP, transfer, debit, etc.)  
**Note:** Has TRAIN split only — the script creates val/test via stratified 80/10/10 split.  

- [ ] No extra terms required — publicly accessible
- [ ] Loaded with: `load_dataset("takala/financial_phrasebank", "sentences_75agree")`
- [ ] Verified: columns are `sentence` and `label` (ClassLabel: 0=neg, 1=neu, 2=pos)
- [ ] Verified: train split only — script handles the split automatically
- [ ] Confirmed labels already match our 0/1/2 mapping — no remapping needed
- [ ] Cite in report: Malo et al. (2014), JASIST 65(4), 782–796

---

## Dataset 6 — NaijaHate (Nigerian Twitter language coverage) ← NEW
**Source:** Tonneau et al. (2024) — NaijaHate: Evaluating Hate Speech Detection  
on Nigerian Twitter Using Representative Data. World Bank.  
**HuggingFace:** `worldbank/NaijaHate`  
**License:** Gated — requires accepting terms (contact information required)  
**Size:** 35,973 annotated Nigerian tweets  
**Why it's included:** Provides broad exposure to authentic Nigerian Twitter language  
(Pidgin, code-mixing, strong affect) — improves negative class robustness.  

### ⚠ GATED DATASET — Complete these steps BEFORE running the script:
- [ ] Visit: https://huggingface.co/datasets/worldbank/NaijaHate
- [ ] Click "Agree and access repository" — fill in your contact info and use case
- [ ] Wait for access approval (usually instant or within hours)
- [ ] Copy your HuggingFace token from: https://huggingface.co/settings/tokens
- [ ] Add it to your `.env` file: `HF_TOKEN=hf_your_token_here`

### Then verify:
- [ ] Loaded with: `load_dataset("worldbank/NaijaHate", token="hf_your_token")`
- [ ] Verified: tweet text and `class` column present
- [ ] Confirmed label mapping: class==0 → neutral (1), class!=0 → negative (0)
- [ ] Noted in report: this mapping is an approximation — hate speech ≠ negative  
      sentiment directly, but strong correlation with negative affect
- [ ] Cite in report: Tonneau et al. (2024), World Bank / arXiv:2403.19260

**If NaijaHate access is denied or delayed:** The prepare_datasets.py script will  
skip it gracefully and continue with the other 4 datasets. The system works without it.

---

## Final check — after running prepare_datasets.py

- [ ] `data/processed/train.csv` exists
- [ ] `data/processed/val.csv` exists
- [ ] `data/processed/test.csv` exists
- [ ] All three files have columns: `text`, `label` (0/1/2), `source`
- [ ] Class distribution is noted in EXPERIMENT_LOG.md
- [ ] Source breakdown is noted (which dataset contributed how many rows)
- [ ] `data/processed/bank_reviews_clean.csv` exists (from clean_bank_reviews.py)

---

## Citation references (for your report)

```
Muhammad, S.H. et al. (2022). NaijaSenti: A Nigerian Twitter Sentiment Corpus
  for Multilingual Sentiment Analysis. arXiv:2201.08277.

Muhammad, S.H. et al. (2023). AfriSenti: A Twitter Sentiment Analysis Benchmark
  for African Languages. SemEval-2023 Task 12. ACL Anthology.

Shode, I., Adelani, D.I., Peng, J., & Feldman, A. (2023). NollySenti: Leveraging
  Transfer Learning and Machine Translation for Nigerian Movie Sentiment
  Classification. Proceedings of ACL 2023, pp. 986–998.

Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). Good debt
  or bad debt: Detecting semantic orientations in economic texts. Journal of the
  Association for Information Science and Technology, 65(4), 782–796.

Tonneau, M. et al. (2024). NaijaHate: Evaluating Hate Speech Detection on Nigerian
  Twitter Using Representative Data. World Bank. arXiv:2403.19260.
```

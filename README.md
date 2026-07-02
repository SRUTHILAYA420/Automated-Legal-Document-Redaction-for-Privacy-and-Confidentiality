# Automated Legal Document Redaction for Privacy and Confidentiality

A synthetic-data project that generates realistic Indian legal documents,
detects sensitive entities inside them (Regex + ML), and redacts them for
privacy and confidentiality compliance.

Status: **Day 1, Day 2 and Day 3 complete.**

---

## 1. Project Structure

```
Project/
│
├── api/                        # Reserved for a future REST API layer
├── src/                        # All Python source code
│   ├── config.py               # Centralized pathlib-based paths & settings
│   ├── generate_dataset.py     # Day 1 - Faker-based dataset generator
│   ├── etl.py                  # Day 1 - ETL / cleaning pipeline
│   ├── eda_charts.py           # Day 1 - EDA charts
│   ├── run_day1.py             # Day 1 - orchestrator (runs the 3 above)
│   ├── redaction_engine.py     # Day 2 - Regex-based redaction engine
│   ├── redaction_charts.py     # Day 2 - redaction statistics charts
│   ├── run_day2.py             # Day 2 - orchestrator
│   ├── train_models.py         # Day 3 - ML training & evaluation
│   └── run_day3.py             # Day 3 - orchestrator
├── models/                     # Saved .pkl model artifacts (Day 3)
├── outputs/                    # Generated CSV / TXT outputs (Day 2, 3)
├── charts/                     # Generated PNG charts (Day 1, 2, 3)
├── audit_logs/                 # Redaction audit trail (Day 2)
├── data/                       # Generated & cleaned CSV datasets (Day 1)
├── README.md
├── requirements.txt
└── .gitignore
```

All paths are built with `pathlib` in `src/config.py` — nothing is
hardcoded, and every folder is created automatically the first time you run
a script (`ensure_directories()`).

---

## 2. Setup (Windows + VS Code)

Open the `Project` folder in VS Code, then in the integrated terminal
(PowerShell or cmd):

```powershell
# 1. Create a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

> All scripts are designed to be run from inside the `src/` folder (they
> import sibling modules like `config.py` directly), or via the `run_dayX.py`
> orchestrators shown below.

---

## 3. Day 1 — Dataset Generation, ETL & EDA

### What it does
- Generates **2,000 synthetic legal documents** using `Faker` (locale
  `en_IN`) plus custom generators for India-specific identifiers that Faker
  doesn't provide out of the box (Aadhaar, PAN, Passport, IFSC, Bank
  Account, Case Number, FIR Number, confidential keywords).
- Each document contains: Person Name, Phone Number, Email, Aadhaar, PAN,
  Passport, Court Name, Judge Name, Lawyer Name, Case Number, FIR Number,
  Address, PIN Code, IFSC, Bank Account, Organization, Date, a Legal
  Paragraph, and a Confidential Keyword — combined into one
  `Full_Document_Text` field per row.
- Builds a second flat dataset, `entity_dataset.csv`, with one row per
  `(Text, Entity, Label)` example — used later for ML training in Day 3.
- Runs a full ETL pass: duplicate removal, null handling, whitespace
  trimming/normalization, and lowercase helper columns.
- Produces 3 EDA charts.

### Run

```powershell
cd src
python run_day1.py
```

Or step-by-step:

```powershell
cd src
python generate_dataset.py
python etl.py
python eda_charts.py
```

### Expected output

| File | Description |
|---|---|
| `data/legal_documents.csv` | ~2,000 rows (a few intentional duplicates/nulls are injected then cleaned in the ETL step), 21 columns |
| `data/entity_dataset.csv` | ~34,000 rows, columns: `Text, Entity, Label` |
| `data/legal_documents_cleaned.csv` | Cleaned dataset, duplicates & nulls removed, 24 columns (adds `*_normalized` helper columns) |
| `charts/missing_values.png` | Missing values per column (raw data) |
| `charts/entity_distribution.png` | Count of each entity type |
| `charts/document_length.png` | Histogram of document character length |

---

## 4. Day 2 — Rule-Based Redaction Engine

### What it does
- A Regex + keyword rule library (`REGEX_RULES` + `KEYWORD_RULES` in
  `redaction_engine.py`) detects and masks, per document:
  Email, Phone, PAN, Aadhaar, Passport, PIN Code, Date, Bank Account, IFSC,
  Credit Card, Case Number, FIR Number, Organization, Court, Judge, Lawyer.
- Every match is replaced with `[REDACTED]`.
- Every match also produces one row in a full **audit log**.

### Run

```powershell
cd src
python run_day2.py
```

Or step-by-step:

```powershell
cd src
python redaction_engine.py
python redaction_charts.py
```

### Expected output

| File | Description |
|---|---|
| `outputs/redacted_output.csv` | `Document_ID, Original_Text, Redacted_Text` |
| `audit_logs/audit_log.csv` | `Document_ID, Original_Text, Detected_Entity, Masked_Value, Timestamp, Rule_Used` (~30,000+ rows) |
| `charts/regex_matches.png` | Matches per regex rule |
| `charts/sensitive_entity_frequency.png` | Matches per entity type |
| `charts/top_redacted_entities.png` | Top 10 most-redacted entity types |

---

## 5. Day 3 — Machine Learning Baseline

### What it does
- Loads `data/entity_dataset.csv`, lowercases/trims text.
- Vectorizes with **TF-IDF** (character n-grams, 2-4, 5000 features — well
  suited to short, identifier-like text such as PAN numbers or phone
  numbers).
- Stratified 80/20 train/test split.
- Trains and compares **5 models**: Logistic Regression, Decision Tree,
  Random Forest, Naive Bayes (Multinomial), Linear SVM.
- Evaluates each with Accuracy, Precision, Recall, F1 (macro), ROC-AUC
  (macro, one-vs-rest), Confusion Matrix, and a full Classification Report.
- Selects the best model by macro F1 and saves it.

### Run

```powershell
cd src
python run_day3.py
```

Or directly:

```powershell
cd src
python train_models.py
```

### Expected output

| File | Description |
|---|---|
| `models/redaction_classifier.pkl` | Best-performing trained model |
| `models/tfidf_vectorizer.pkl` | Fitted TF-IDF vectorizer (needed to transform new text) |
| `models/label_encoder.pkl` | Fitted `LabelEncoder` for the 9 entity-group labels |
| `outputs/evaluation_report.txt` | Full text report — metrics, classification report & confusion matrix for every model |
| `outputs/model_comparison.csv` | One row per model with all 5 metrics |
| `charts/accuracy_comparison.png` | Accuracy/Precision/Recall/F1 bar chart, all models |
| `charts/roc_curve.png` | Per-class ROC curves for the best model |
| `charts/confusion_matrix.png` | Confusion matrix for the best model |
| `charts/precision_recall.png` | Precision vs Recall scatter, all models |
| `charts/feature_importance.png` | Top 20 most important TF-IDF features for the best model |

### Sample results from a reference run (your numbers may vary slightly by seed)

| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |
|---|---|---|---|---|---|
| Linear SVM | 0.9996 | 0.9996 | 0.9997 | 0.9997 | 1.0000 |
| Logistic Regression | 0.9694 | 0.9809 | 0.9721 | 0.9749 | 0.9993 |
| Random Forest | 0.9690 | 0.9822 | 0.9714 | 0.9744 | 0.9996 |
| Decision Tree | 0.9515 | 0.9662 | 0.9581 | 0.9605 | 0.9928 |
| Naive Bayes | 0.8804 | 0.9516 | 0.8877 | 0.8968 | 0.9894 |

**Best model: Linear SVM** — entity text spans (Aadhaar numbers, emails,
phone numbers, PIN codes, etc.) are highly pattern-distinct at the
character n-gram level, so a linear decision boundary separates the 9
classes almost perfectly.

---

## 6. Run everything end-to-end

```powershell
cd src
python run_day1.py
python run_day2.py
python run_day3.py
```

---

## 7. Notes & Design Decisions

- **100% synthetic data.** All names, numbers, and addresses are generated
  with `Faker` or custom random generators — no real personal or case data
  is used anywhere in this project.
- **`pathlib` everywhere.** No hardcoded Windows/Unix paths; every script
  resolves paths relative to the project root and creates missing folders
  automatically, so the project runs unmodified on Windows, macOS, or
  Linux.
- **Independent scripts.** Every `src/*.py` file can be run on its own as
  long as its input files already exist (each script prints exactly which
  file it is reading/writing).
- **Newline-aware regex.** The ETL step intentionally preserves newline
  characters inside `Full_Document_Text` (only collapsing repeated
  spaces/tabs) because several Day 2 rules — Court, Judge, Lawyer,
  Organization — rely on the newline as a field boundary; collapsing all
  whitespace into single spaces would cause those rules to over-match.

---

## 8. Roadmap (not part of Day 1-3)

- `api/` — FastAPI/Flask service exposing `/redact` and `/classify`
  endpoints backed by `redaction_engine.py` and `redaction_classifier.pkl`.
- Named Entity Recognition (spaCy / transformer-based) as a Day 4+
  upgrade over the current TF-IDF baseline.
- PDF/DOCX ingestion so real legal documents (not just CSV text) can be
  redacted directly.

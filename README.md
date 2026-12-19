# Churn Prediction API

A lean, production-ready REST API for **telecom customer churn prediction**, built with modular separation between data ingestion/cleaning, leakage-free `Pipeline` preprocessing, stratified cross-validation, and real-time inference using **FastAPI** and **Pydantic v2**.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.1%2B-189FDD)
![Ruff](https://img.shields.io/badge/Linter-Ruff-D7FF64)
![Pytest](https://img.shields.io/badge/Tests-Pytest-0A9EDC?logo=pytest&logoColor=white)

---

## 1. Architecture

```mermaid
flowchart LR
    A["data/raw/telco_churn.csv"] --> B["src/data/loader.py\nCleaning & Validation"]
    B --> C["Stratified Split\n80% Train / 20% Holdout"]
    C --> D["StratifiedKFold (5 folds)\nColumnTransformer + Estimator"]
    D --> E["Model Comparison\nLogReg | RandomForest | XGBoost"]
    E --> F["Holdout Evaluation + Final Refit"]
    F --> G["models/model.joblib\n(Full Pipeline)"]
    F --> H["models/metrics.json\n(Auditable Metrics)"]
    G --> I["src/api/main.py\nFastAPI + Pydantic v2"]
    H --> I
    I --> J["GET /health\nPOST /predict"]
```

### Project Structure

```text
churn-prediction-api/
├── data/
│   └── raw/
│       └── telco_churn.csv         # Raw dataset (gitignored)
├── models/
│   ├── .gitkeep
│   ├── model.joblib                # Serialized full Pipeline (gitignored)
│   └── metrics.json                # Real CV & holdout metrics (tracked)
├── src/
│   ├── config.py                   # Paths, schema, thresholds, and logging
│   ├── data/
│   │   └── loader.py               # CSV loading, cleaning, and target encoding
│   ├── features/
│   │   └── preprocessing.py        # scikit-learn ColumnTransformer + Pipeline
│   ├── models/
│   │   └── train.py                # StratifiedKFold, comparison, holdout & export
│   └── api/
│       ├── schemas.py              # Pydantic v2 input/output contracts
│       └── main.py                 # FastAPI app with lifespan & error handling
├── tests/
│   ├── conftest.py                 # Synthetic fixtures independent of raw CSV
│   ├── test_pipeline.py            # Unit tests for data, pipeline & training
│   └── test_api.py                 # Integration tests with FastAPI TestClient
├── .gitignore
├── Makefile                        # Shortcut commands (install, train, start, test, lint)
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## 2. Dataset

This project uses the public **[Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)** dataset (`7,043` customers, `21` original columns, `26.54%` churn rate).

### How to download and place the dataset
1. Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from the Kaggle dataset page.
2. Create `data/raw/` at the repository root (if it does not exist yet) and save the file as:

```text
data/raw/telco_churn.csv
```

> `/data/` is listed in `.gitignore` so raw datasets are never committed to Git.

---

## 3. Getting Started

### Quickstart with `make`
If you have GNU `make` installed (Linux, macOS, or Windows MSYS2/UCRT64), you can run every step with short commands:

```bash
make install   # Create .venv and install dependencies
make train     # Train models and generate models/model.joblib + models/metrics.json
make start     # Start FastAPI at http://127.0.0.1:8000 (Swagger UI at /docs)
make check     # Run Ruff linter and pytest suite
```

Run `make help` to list all available targets.

### Manual Commands (without `make`)

#### 3.1. Set up the virtual environment

**Git Bash / Linux / macOS:**
```bash
python -m venv .venv
source .venv/Scripts/activate   # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

#### 3.2. Train and evaluate models
Runs data cleaning, stratified 80/20 split, 5-fold stratified cross-validation across all three models, holdout evaluation, and exports the winning `Pipeline` to `models/model.joblib` alongside `models/metrics.json`:

```bash
python -m src.models.train
```

#### 3.3. Run the API locally

```bash
uvicorn src.api.main:app --reload
```

- Interactive Swagger UI: `http://127.0.0.1:8000/docs`
- Alternative ReDoc UI: `http://127.0.0.1:8000/redoc`

#### 3.4. Run tests and linter

```bash
pytest
ruff check .
```

> The test suite uses isolated synthetic fixtures in `tmp_path` and runs with zero dependency on the raw CSV or `models/model.joblib` (CI/CD ready).

---

## 4. API Usage

### `GET /health`
Checks service health and confirms whether the serialized pipeline is loaded in memory during `lifespan`:

```bash
curl http://127.0.0.1:8000/health
```

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_name": "random_forest"
}
```

> If `models/model.joblib` is missing at startup, the API starts in degraded mode (`"status": "degraded"`, `"model_loaded": false`) and returns HTTP `503` on `/predict`.

### `POST /predict`
Accepts raw customer features as JSON, enforces strict types and domain constraints via Pydantic v2 (`extra="forbid"`), and runs inference through the serialized `Pipeline` in `models/model.joblib`:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 3,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 95.5,
    "TotalCharges": 286.5
  }'
```

```json
{
  "churn_prediction": true,
  "churn_probability": 0.8944,
  "risk_level": "high"
}
```

#### Decision Rule and Risk Tiers
- **`churn_prediction`**: `true` when `churn_probability >= 0.50` (`PREDICTION_THRESHOLD` centralized in `src/config.py`).
- **`risk_level`**:
  - `low`: `< 0.35`
  - `medium`: `0.35` to `< 0.65`
  - `high`: `>= 0.65`

---

## 5. Benchmark Results

Reproducible metrics recorded in [`models/metrics.json`](models/metrics.json) with `RANDOM_STATE = 42`, stratified `80/20` split (`5,634` train / `1,409` holdout samples), and `StratifiedKFold(n_splits=5)`.

### Stratified 5-Fold Cross-Validation (Training Split)

| Model | Class Balancing | ROC-AUC (mean ± std) | F1-score (mean ± std) | Precision (mean ± std) | Recall (mean ± std) | Avg Fit Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** *(selected)* | `class_weight="balanced"` | **0.8468 ± 0.0101** | **0.6338 ± 0.0168** | **0.5375 ± 0.0166** | 0.7726 ± 0.0256 | 0.56s |
| XGBoost | per-fold `scale_pos_weight` | 0.8459 ± 0.0123 | 0.6322 ± 0.0189 | 0.5364 ± 0.0158 | 0.7699 ± 0.0288 | 0.36s |
| Logistic Regression *(baseline)* | `class_weight="balanced"` | 0.8459 ± 0.0139 | 0.6281 ± 0.0259 | 0.5167 ± 0.0207 | **0.8013 ± 0.0424** | 0.04s |

### Untouched Holdout Evaluation (20% — 1,409 Customers)

Winning model (`random_forest`, fit on the 80% training split and evaluated once on the holdout set):

| Metric | Score |
| :--- | :---: |
| **ROC-AUC** | `0.8408` |
| **F1-score** | `0.6272` |
| **Precision** | `0.5253` |
| **Recall** | `0.7781` |

**Confusion Matrix (Holdout):**
- True Negatives (`TN`): `772`
- False Positives (`FP`): `263`
- False Negatives (`FN`): `83`
- True Positives (`TP`): `291`

The close alignment between CV (`ROC-AUC 0.8468`, `F1 0.6338`) and holdout (`ROC-AUC 0.8408`, `F1 0.6272`) confirms strong generalization without overfitting. After holdout verification, the winning `Pipeline` is refit on 100% of the data before serialization to `models/model.joblib`.

---

## 6. Key Engineering Decisions & Trade-offs

1. **Model selection by mean ROC-AUC (with F1-score as tie-breaker):**
   Because the API serves continuous probabilities (`churn_probability`) and three operational risk tiers (`low`, `medium`, `high`), prioritizing **ROC-AUC** optimizes probability ranking across all thresholds rather than overfitting to a single cutoff. The regularized **Random Forest** (`max_depth=10`, `min_samples_leaf=4`) ranked #1 on both ROC-AUC and F1-score while achieving the lowest cross-fold variance (`± 0.0101`).
2. **Strong linear baseline vs. tree ensembles:**
   Logistic Regression proved highly competitive (`ROC-AUC 0.8459`), trained ~14× faster, and delivered the highest raw Recall (`0.8013`), at the cost of lower Precision (`0.5167`) and higher fold variance. In environments where strict linear interpretability or minimal training/artifact footprint is paramount, it remains a strong alternative.
3. **Decision threshold (`0.50`) and class-imbalance trade-off:**
   Using `class_weight="balanced"` (and computing XGBoost's `scale_pos_weight` strictly inside each fold) addresses the `26.54%` churn rate and yields ~`77%` Recall at threshold `0.50` — which is also the out-of-fold F1 peak (`0.6337` at `0.50` vs. `0.6283` at `0.60`). Because losing a telecom subscriber (FN) is typically far more costly than a preventive retention touchpoint (FP), keeping `0.50` for `churn_prediction` while gating expensive interventions on `risk_level == "high"` (`>= 0.65`) balances retention impact and campaign cost.
4. **Zero data leakage & zero training-serving skew:**
   - The 11 rows with blank `TotalCharges` (all new customers with `tenure == 0`) are coerced to `NaN` during cleaning and median-imputed **strictly inside the `Pipeline`** per fold — and the API supports `TotalCharges: null` with the exact same imputation behavior.
   - `SeniorCitizen` (already binary `0`/`1`) is preserved as a binary numeric feature, continuous features use `StandardScaler`, and nominal categoricals use `OneHotEncoder(handle_unknown="ignore")`.
   - FastAPI loads the serialized `Pipeline` once in `lifespan` and duplicates zero preprocessing logic.
5. **Clean Git artifact hygiene:**
   `/data/` and `models/*.joblib` (~20.8 MB) are excluded via `.gitignore` to keep Git history lightweight and reproducible; only `models/metrics.json` is tracked as experiment evidence.

---

## 7. Potential Next Steps

- Probability calibration (`CalibratedClassifierCV`) to align predicted scores with empirical churn probabilities after class-weighted training.
- Multi-stage `Dockerfile` and GitHub Actions CI workflow (`ruff check .` + `pytest`).
- Data and prediction drift monitoring with structured inference logging.

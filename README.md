# 🛡️ VigilCore — Self-Monitoring Credit Risk System

A production-grade credit risk monitoring pipeline that detects model drift, automates champion/challenger retraining, and catches LLM hallucinations in loan rejection explanations — all built on the Databricks Lakehouse.

---

## 🏗️ Architecture

```
                        ┌─────────────────────────────────────────┐
                        │          DATA SOURCES                    │
                        │  application_train.csv   german.data     │
                        └──────────────┬──────────────────────────┘
                                       │
                          ┌────────────▼────────────┐
                          │   01. BRONZE INGESTION   │    Raw → Delta
                          └────────────┬────────────┘
                                       │
                        ┌──────────────▼──────────────┐
                        │ 02. SILVER FEATURE ENGINEERING│  Clean + Engineer
                        └──────────────┬──────────────┘
                                       │
                   ┌───────────────────▼───────────────────┐
                   │     03. GOLD CHAMPION MODEL            │  XGBoost + SHAP
                   │     MLflow Registry: @Champion         │
                   └───────────────────┬───────────────────┘
                                       │
                   ┌───────────────────▼───────────────────┐
                   │     04. DRIFT DETECTION                │  PSI + Impact-Weighted
                   │     German Credit = simulated drift     │
                   └───────────────────┬───────────────────┘
                                       │
                   ┌───────────────────▼───────────────────┐
                   │  05. CHAMPION / CHALLENGER RETRAINING   │  Triple-Gate Promotion
                   │  Augmented data → @Challenger → Compare │
                   └───────────────────┬───────────────────┘
                                       │
                   ┌───────────────────▼───────────────────┐
                   │  06. LLM EVALUATION PIPELINE            │  4-Signal Composite
                   │  Hallucination Detection + RBI Corpus    │
                   └───────────────────┬───────────────────┘
                                       │
                   ┌───────────────────▼───────────────────┐
                   │     07. GOVERNANCE & DASHBOARD          │  Unity Catalog + SQL
                   └───────────────────────────────────────┘
```

---

## 🚀 Quick Start

### 1. Upload Data
Upload datasets to your Databricks workspace:
```
/FileStore/tables/application_train.csv   ← Kaggle Home Credit (350K rows)
/FileStore/tables/german.data             ← UCI German Credit (1K rows)
/FileStore/tables/rbi_regulations.json    ← Curated RBI regulation corpus
```

### 2. Run Everything
Open `notebooks/00_run_all.py` and run it — the entire pipeline executes sequentially.

Or run each notebook individually in order: `01` → `02` → `03` → `04` → `05` → `06` → `07`

### 3. Check Results
- **MLflow Experiments:** `/VigilCore/credit_risk_champion`, `/VigilCore/credit_risk_challenger`, `/VigilCore/llm_evaluation`
- **Model Registry:** `VigilCore.credit_risk.VigilCore_credit_risk` with `@Champion` alias
- **SQL Dashboard:** Use views `v_drift_summary`, `v_model_performance`, `v_llm_quality`, `v_system_health`

---

## 📦 Datasets

| Dataset | Source | Records | Role |
|---------|--------|---------|------|
| Home Credit Default Risk | [Kaggle](https://www.kaggle.com/c/home-credit-default-risk) | 307,511 | Training distribution (Champion model) |
| German Credit | [Kaggle (UCI mirror)](https://www.kaggle.com/datasets/uciml/german-credit) | 1,000 | Drift detection batch (shifted population) |
| RBI Regulations | Curated (data/rbi_regulations.json) | 25 entries | Ground truth for LLM hallucination detection |

---

## 💡 Key Innovations

### 1. Impact-Weighted PSI
Standard PSI treats all features equally. We weight each feature's PSI by its SHAP importance, so drift in a top-predictor triggers retraining — but drift in a negligible feature doesn't cause false alarms.

```
Impact-Weighted PSI = PSI_feature × SHAP_importance_feature
```

### 2. Deterministic Regulation Checking
Instead of using an LLM to validate LLM-cited regulations (circular!), we match citations against a curated ground truth corpus of 25 real RBI/SEBI circulars. This is provably correct — no hallucination can survive an exact-match check.

### 3. 4-Signal Composite LLM Scoring
Rather than a binary "hallucinated or not" label, each loan rejection explanation is scored on 4 independent dimensions:

| Signal | Weight | Type | What It Catches |
|--------|--------|------|----------------|
| Factual Grounding | 30% | Deterministic | Does it reference actual applicant data? |
| Regulation Validity | 30% | Ground Truth Match | Do cited RBI circulars actually exist? |
| Logical Coherence | 20% | Pattern-Based | Does reasoning follow from evidence? |
| Completeness | 20% | Checklist | Are all required components present? |

### 4. Triple-Gate Promotion
A Challenger model must pass **all three gates** to be promoted:
- **AUC Gate:** Challenger AUC ≥ Champion AUC
- **Precision Gate:** Challenger Precision ≥ 95% of Champion Precision
- **Recall Gate:** Challenger Recall ≥ Champion Recall

This prevents "accuracy theater" where a model improves AUC but collapses on precision (= more bad loans approved).

---

## 🛠️ Technology Stack

| Technology | Usage |
|-----------|-------|
| **Delta Lake** | Medallion architecture (Bronze → Silver → Gold) for all data assets |
| **MLflow** | Experiment tracking, autologging, model comparison, `mlflow.evaluate()` |
| **MLflow Model Registry** | Champion/Challenger versioning with `@Champion` and `@Challenger` aliases |
| **Unity Catalog** | Table governance, lineage tracking, access control for all 10 tables |
| **XGBoost** | Credit risk classifier (handles class imbalance via `scale_pos_weight`) |
| **SHAP** | Per-prediction explainability and feature importance ranking |
| **Databricks SQL** | Dashboard views for real-time drift and quality monitoring |
| **PySpark** | Distributed feature engineering and Delta table operations |

---

## 📁 Project Structure

```
VigilCore/
├── notebooks/
│   ├── 00_run_all.py                    ← Master runner (single command)
│   ├── 01_bronze_ingestion.py           ← Raw data → Delta tables
│   ├── 02_silver_feature_engineering.py ← Cleaning + 6 engineered features
│   ├── 03_gold_champion_model.py        ← XGBoost + MLflow + SHAP
│   ├── 04_drift_detection.py            ← PSI + Impact-Weighted PSI
│   ├── 05_retraining_challenger.py      ← Challenger + Triple-Gate
│   ├── 06_llm_eval_pipeline.py          ← 4-signal hallucination detection
│   └── 07_governance_dashboard.py       ← Unity Catalog + SQL Dashboard
├── data/
│   └── rbi_regulations.json             ← 25 curated RBI/SEBI regulations
├── docs/
│   ├── 01_problem_analysis.md
│   ├── 02_databricks_platform_strategy.md
│   └── 04_innovations.md
└── README.md
```

---

## 📊 Delta Tables Produced

| Table | Layer | Description |
|-------|-------|-------------|
| `bronze_home_credit` | 🟤 Bronze | Raw Home Credit loan applications (307K × 122) |
| `bronze_german_credit` | 🟤 Bronze | Raw German Credit records (1K × 21) |
| `silver_home_credit` | 🪙 Silver | Cleaned + 6 engineered features |
| `silver_german_credit` | 🪙 Silver | German Credit mapped to Home Credit schema |
| `gold_credit_scores` | 🥇 Gold | Predictions + SHAP explanations per applicant |
| `feature_importance` | 📊 Analytics | SHAP feature importance ranking |
| `drift_metrics` | 📊 Analytics | Per-feature PSI + impact-weighted drift scores |
| `retraining_triggers` | 📊 Analytics | Drift trigger audit log |
| `model_comparison` | 📊 Analytics | Champion vs Challenger per-metric comparison |
| `llm_eval_scores` | 📊 Analytics | 4-signal LLM evaluation results |

---



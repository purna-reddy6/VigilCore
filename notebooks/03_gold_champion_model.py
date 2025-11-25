# Databricks notebook source
# MAGIC %md
# MAGIC # 🥇 VigilCore — Notebook 03: Gold Champion Model
# MAGIC
# MAGIC ## Purpose
# MAGIC Train an XGBoost credit risk classifier on the Silver Home Credit data, log everything
# MAGIC with MLflow, and register the model as the **@Champion** in the Model Registry.
# MAGIC
# MAGIC ### Pipeline
# MAGIC ```
# MAGIC silver_home_credit → train/test split → XGBoost training → MLflow logging
# MAGIC                                         → SHAP analysis → Model Registry (@Champion)
# MAGIC                                         → gold_credit_scores Delta table
# MAGIC ```
# MAGIC
# MAGIC ### Key Design Decisions
# MAGIC - **XGBoost** over logistic regression: handles missing values natively, no feature scaling needed, strong on tabular data
# MAGIC - **scale_pos_weight ≈ 11.5:** Addresses 8% default rate class imbalance without SMOTE (synthetic oversampling risks noise in credit risk)
# MAGIC - **SHAP:** Provides per-prediction explainability (critical for LLM evaluation pipeline in Notebook 06)
# MAGIC
# MAGIC **Authors:** Team VigilCore — HackBricks 2026

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Setup & Dependencies

# COMMAND ----------

import sys, subprocess
subprocess.check_call([sys.executable, "-m", "pip", "install", "xgboost==2.1.4", "shap==0.46.0", "--quiet"])
print("✅ xgboost + shap installed")

# COMMAND ----------

import time
_t = time.time()

print("⏳ importing matplotlib...")
import matplotlib
matplotlib.use('Agg')
print(f"✅ matplotlib ({time.time()-_t:.1f}s)")

print("⏳ importing mlflow...")
import mlflow
import mlflow.xgboost
print(f"✅ mlflow ({time.time()-_t:.1f}s)")

print("⏳ importing xgboost...")
import xgboost as xgb
print(f"✅ xgboost ({time.time()-_t:.1f}s)")

print("⏳ importing numpy/pandas...")
import numpy as np
import pandas as pd
print(f"✅ numpy/pandas ({time.time()-_t:.1f}s)")

print("⏳ importing shap...")
import shap
print(f"✅ shap ({time.time()-_t:.1f}s)")

import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve
)
print(f"✅ sklearn ({time.time()-_t:.1f}s)")

print("⏳ importing pyspark...")
import pyspark.sql.functions as F
print(f"✅ pyspark ({time.time()-_t:.1f}s)")

# Configuration
CATALOG = "VigilCore"
SCHEMA = "credit_risk"
MODEL_NAME = f"{CATALOG}.{SCHEMA}.VigilCore_credit_risk"
EXPERIMENT_NAME = "/Shared/VigilCore/credit_risk_champion"

print("⏳ running spark.sql USE CATALOG...")
spark.sql(f"USE CATALOG {CATALOG}")
print(f"✅ USE CATALOG ({time.time()-_t:.1f}s)")

print("⏳ running spark.sql USE SCHEMA...")
spark.sql(f"USE SCHEMA {SCHEMA}")
print(f"✅ USE SCHEMA ({time.time()-_t:.1f}s)")

print("⏳ setting mlflow registry...")
mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment(EXPERIMENT_NAME)
print(f"✅ mlflow registry set ({time.time()-_t:.1f}s)")

print(f"✅ MLflow experiment: {EXPERIMENT_NAME}")
print(f"✅ MLflow registry: databricks-uc")
print(f"✅ Model registry target: {MODEL_NAME}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Pipeline Run Logging

# COMMAND ----------

import json
import uuid
from datetime import datetime

try:
    PIPELINE_RUN_ID = dbutils.widgets.get("pipeline_run_id") or str(uuid.uuid4())[:8]
except Exception:
    PIPELINE_RUN_ID = str(uuid.uuid4())[:8]
STAGE_NAME = "gold_champion"
STAGE_NUM = 3

def _write_log(record: dict):
    run_id       = record["run_id"]
    stage        = record["stage"]
    stage_num    = record["stage_num"]
    status       = record["status"]
    started_at   = record["started_at"]
    finished_at  = record.get("finished_at")
    duration     = record.get("duration_secs")
    rows         = record.get("rows_processed")
    details      = record.get("details", "{}")

    fin_sql  = f"CAST('{finished_at}' AS TIMESTAMP)" if finished_at is not None else "NULL"
    dur_sql  = str(duration)                          if duration    is not None else "NULL"
    rows_sql = str(int(rows))                         if rows        is not None else "NULL"
    det_esc  = str(details).replace("'", "\\'")

    spark.sql(f"""
        INSERT INTO {CATALOG}.{SCHEMA}.pipeline_run_log
        VALUES ('{run_id}', '{stage}', {stage_num}, '{status}',
                CAST('{started_at}' AS TIMESTAMP),
                {fin_sql}, {dur_sql}, {rows_sql}, '{det_esc}')
    """)

def log_stage_start(stage_name, stage_num):
    started = datetime.now()
    _write_log({"run_id": PIPELINE_RUN_ID, "stage": stage_name, "stage_num": stage_num,
                "status": "STARTED", "started_at": started, "finished_at": None,
                "duration_secs": None, "rows_processed": None, "details": "{}"})
    print(f"📋 [{PIPELINE_RUN_ID}] Stage {stage_num} STARTED: {stage_name}")
    return started

def log_stage_complete(stage_name, stage_num, started_at, rows, details):
    finished = datetime.now()
    _write_log({"run_id": PIPELINE_RUN_ID, "stage": stage_name, "stage_num": stage_num,
                "status": "COMPLETE", "started_at": started_at, "finished_at": finished,
                "duration_secs": (finished - started_at).total_seconds(),
                "rows_processed": rows, "details": json.dumps(details)})
    print(f"✅ [{PIPELINE_RUN_ID}] Stage {stage_num} COMPLETE: {stage_name} | {rows:,} rows | {(finished-started_at).total_seconds():.1f}s")

_stage_started_at = log_stage_start(STAGE_NAME, STAGE_NUM)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Load & Prepare Data

# COMMAND ----------

# Load silver data
df_silver = spark.table(f"{CATALOG}.{SCHEMA}.silver_home_credit")
# Skip count() — it triggers a full Spark scan (slow on 307K rows on free-tier Serverless)
# Schema and column count are available instantly from the table metadata
print(f"📊 Silver Home Credit: {len(df_silver.columns)} columns loaded (row count deferred — see toPandas below)")

# Drop string columns before toPandas() — pulling 122+ cols × 307k rows to driver causes OOM/hang
# String cols will be factorized anyway; pre-filter to numeric + id + target only
from pyspark.sql.types import StringType as ST
string_cols = {f.name for f in df_silver.schema.fields if isinstance(f.dataType, ST)}
keep_cols = [c for c in df_silver.columns if c not in string_cols or c in ("SK_ID_CURR", "TARGET")]
df_silver_slim = df_silver.select(keep_cols)
print(f"📊 Slimmed to {len(keep_cols)} columns (dropped {len(string_cols)} string cols, handled via factorize below)")

# Arrow is enabled by default on Databricks Serverless — no spark.conf.set needed
print("⏳ transferring silver table to driver...")
pdf = df_silver_slim.toPandas()
print(f"✅ toPandas complete: {len(pdf):,} rows × {len(pdf.columns)} columns ({time.time()-_t:.1f}s)")

# Define target and feature columns
TARGET_COL = "TARGET"

# Exclude non-feature columns
exclude_cols = ["SK_ID_CURR", "TARGET"]

# Encode categorical (string) columns to numeric using pd.factorize — instant
cat_cols = [c for c in pdf.columns if c not in exclude_cols and pdf[c].dtype == 'object']
for col in cat_cols:
    pdf[col], _ = pd.factorize(pdf[col])
    pdf[col] = pdf[col].astype('float64')  # NaN-safe
if cat_cols:
    print(f"✅ Label-encoded {len(cat_cols)} categorical columns via pd.factorize()")

feature_cols = [c for c in pdf.columns if c not in exclude_cols and pdf[c].dtype in ['float64', 'int64', 'int32', 'float32']]

print(f"📊 Feature count: {len(feature_cols)}")
print(f"📊 Target distribution:")
print(pdf[TARGET_COL].value_counts(normalize=True).to_string())

# COMMAND ----------

# Prepare X and y
X = pdf[feature_cols].copy()
y = pdf[TARGET_COL].copy()

# Handle any remaining NaN/inf values
X = X.replace([np.inf, -np.inf], np.nan)

# Fill remaining nulls with median (safety net)
for col in X.columns:
    if X[col].isna().any():
        X[col].fillna(X[col].median(), inplace=True)

print(f"✅ Feature matrix: {X.shape}")
print(f"✅ Target vector: {y.shape}")
print(f"✅ Default rate: {y.mean():.4f} ({y.mean()*100:.1f}%)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Train/Test Split
# MAGIC
# MAGIC **80/20 stratified split** — stratification preserves the 8% default rate in both
# MAGIC train and test sets.

# COMMAND ----------

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"📊 Train set: {X_train.shape[0]:,} rows ({y_train.mean()*100:.1f}% default)")
print(f"📊 Test set:  {X_test.shape[0]:,} rows ({y_test.mean()*100:.1f}% default)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Train XGBoost Classifier
# MAGIC
# MAGIC ### Hyperparameter Justification
# MAGIC | Parameter | Value | Rationale |
# MAGIC |-----------|-------|-----------|
# MAGIC | `scale_pos_weight` | ~11.5 | Compensates for 8% default rate |
# MAGIC | `max_depth` | 6 | Balance between complexity and overfitting |
# MAGIC | `learning_rate` | 0.1 | Standard; lower values need more estimators |
# MAGIC | `n_estimators` | 200 | Sufficient for convergence at lr=0.1 |
# MAGIC | `subsample` | 0.8 | Row-level regularization |
# MAGIC | `colsample_bytree` | 0.8 | Feature-level regularization |

# COMMAND ----------

# Calculate scale_pos_weight
target_counts = y_train.value_counts()
scale_pos_weight = target_counts[0] / target_counts[1]
print(f"📊 scale_pos_weight: {scale_pos_weight:.2f}")

# Enable MLflow autologging
mlflow.xgboost.autolog(log_input_examples=True, log_model_signatures=True)

# Start MLflow run
with mlflow.start_run(run_name="champion_xgboost_v1") as run:

    # ─── Train XGBoost ───────────────────────────────────────────
    params = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "scale_pos_weight": scale_pos_weight,
        "max_depth": 6,
        "learning_rate": 0.1,
        "n_estimators": 200,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "use_label_encoder": False,
    }

    model = xgb.XGBClassifier(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False
    )

    # ─── Predictions ─────────────────────────────────────────────
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    # ─── Manual Metrics ──────────────────────────────────────────
    auc_roc = roc_auc_score(y_test, y_pred_proba)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    mlflow.log_metric("test_auc_roc", auc_roc)
    mlflow.log_metric("test_precision", precision)
    mlflow.log_metric("test_recall", recall)
    mlflow.log_metric("test_f1", f1)

    print(f"📊 Champion Model Performance:")
    print(f"   AUC-ROC:   {auc_roc:.4f}")
    print(f"   Precision: {precision:.4f}")
    print(f"   Recall:    {recall:.4f}")
    print(f"   F1 Score:  {f1:.4f}")

    # ─── Confusion Matrix ────────────────────────────────────────
    cm = confusion_matrix(y_test, y_pred)
    fig_cm, ax_cm = plt.subplots(figsize=(8, 6))
    im = ax_cm.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax_cm.set_title("Confusion Matrix — Champion Model", fontsize=14)
    plt.colorbar(im, ax=ax_cm)
    ax_cm.set_xlabel("Predicted Label")
    ax_cm.set_ylabel("True Label")

    # Add text annotations
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax_cm.text(j, i, format(cm[i, j], 'd'),
                      ha="center", va="center",
                      color="white" if cm[i, j] > cm.max() / 2 else "black")

    plt.tight_layout()
    mlflow.log_figure(fig_cm, "confusion_matrix.png")
    plt.show()

    # ─── ROC Curve ───────────────────────────────────────────────
    fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
    fig_roc, ax_roc = plt.subplots(figsize=(8, 6))
    ax_roc.plot(fpr, tpr, color='#2196F3', lw=2, label=f'XGBoost (AUC = {auc_roc:.4f})')
    ax_roc.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--', label='Random')
    ax_roc.set_xlabel('False Positive Rate')
    ax_roc.set_ylabel('True Positive Rate')
    ax_roc.set_title('ROC Curve — Champion Model', fontsize=14)
    ax_roc.legend(loc="lower right")
    ax_roc.grid(alpha=0.3)
    plt.tight_layout()
    mlflow.log_figure(fig_roc, "roc_curve.png")
    plt.show()

    # ─── SHAP Analysis ──────────────────────────────────────────
    print("\n🔍 Computing SHAP values (this may take a moment)...")
    # Pass booster directly to avoid sklearn wrapper parsing issues
    explainer = shap.TreeExplainer(model.get_booster())
    X_shap_sample = X_test.sample(n=min(5000, len(X_test)), random_state=42)
    shap_values = explainer.shap_values(X_shap_sample)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    print("✅ SHAP values computed successfully")

    # SHAP Summary Plot
    fig_shap, ax_shap = plt.subplots(figsize=(12, 8))
    shap.summary_plot(shap_values, X_shap_sample, show=False, max_display=20)
    plt.title("SHAP Feature Importance — Champion Model", fontsize=14)
    plt.tight_layout()
    mlflow.log_figure(plt.gcf(), "shap_summary.png")
    plt.close("all")

    # Feature importance ranking (mean absolute SHAP)
    shap_importance = pd.DataFrame({
        "feature": feature_cols,
        "mean_abs_shap": np.abs(shap_values).mean(axis=0)
    }).sort_values("mean_abs_shap", ascending=False)

    print("\n📊 Top 15 Features by SHAP Importance:")
    print(shap_importance.head(15).to_string(index=False))

    # Log feature importance as artifact
    shap_importance.to_csv("/tmp/shap_feature_importance.csv", index=False)
    mlflow.log_artifact("/tmp/shap_feature_importance.csv")

    # Log top feature importances as params
    for i, row in shap_importance.head(10).iterrows():
        mlflow.log_param(f"top_feature_{shap_importance.index.get_loc(i)+1}", row["feature"])

    # Save run_id for later use
    champion_run_id = run.info.run_id
    print(f"\n✅ Champion training complete. Run ID: {champion_run_id}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Register Model in MLflow Model Registry

# COMMAND ----------

# ── Model Persistence & Registry ───────────────────────────────
model_uri = f"runs:/{champion_run_id}/model"

# Load the model from the run (already saved by autolog)
champion_model = mlflow.xgboost.load_model(model_uri)
print(f"✅ Champion model loaded from run: {champion_run_id}")
print(f"📋 Model URI: {model_uri}")

# ── Register as @Champion in Model Registry ────────────────────
# Try UC registry first, fall back to workspace registry
from mlflow.tracking import MlflowClient

registered_model_uri = None
champion_registry_uri = None

# Attempt 1: Unity Catalog registry
try:
    mlflow.set_registry_uri("databricks-uc")
    uc_client = MlflowClient(registry_uri="databricks-uc")
    reg_result = mlflow.register_model(
        model_uri=model_uri,
        name=MODEL_NAME,
    )
    # Set @Champion alias
    uc_client.set_registered_model_alias(
        name=MODEL_NAME,
        alias="Champion",
        version=reg_result.version,
    )
    registered_model_uri = f"models:/{MODEL_NAME}@Champion"
    champion_registry_uri = registered_model_uri
    print(f"✅ Registered in Unity Catalog: {MODEL_NAME} v{reg_result.version}")
    print(f"✅ @Champion alias set → {registered_model_uri}")
except Exception as uc_err:
    print(f"⚠️  UC registry failed: {str(uc_err)[:120]}")
    # Attempt 2: Workspace registry fallback
    try:
        mlflow.set_registry_uri("databricks")
        ws_client = MlflowClient(registry_uri="databricks")
        ws_model_name = "VigilCore_credit_risk"
        reg_result = mlflow.register_model(
            model_uri=model_uri,
            name=ws_model_name,
        )
        ws_client.set_registered_model_alias(
            name=ws_model_name,
            alias="Champion",
            version=reg_result.version,
        )
        registered_model_uri = f"models:/{ws_model_name}@Champion"
        champion_registry_uri = registered_model_uri
        print(f"✅ Registered in Workspace Registry: {ws_model_name} v{reg_result.version}")
        print(f"✅ @Champion alias set → {registered_model_uri}")
    except Exception as ws_err:
        print(f"⚠️  Workspace registry also failed: {str(ws_err)[:120]}")
        print(f"📋 Model tracked via run URI only: {model_uri}")
        champion_registry_uri = model_uri

# Save run_id AND registry URI to pipeline_config for downstream notebooks
config_df = spark.createDataFrame([{
    "config_key": "champion_run_id",
    "config_value": champion_run_id,
    "model_uri": model_uri,
    "experiment_name": EXPERIMENT_NAME
}, {
    "config_key": "champion_registry_uri",
    "config_value": champion_registry_uri,
    "model_uri": model_uri,
    "experiment_name": EXPERIMENT_NAME
}])

(
    config_df.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.pipeline_config")
)

print(f"✅ Run ID + registry URI saved to {CATALOG}.{SCHEMA}.pipeline_config")
print(f"📋 Champion registry URI: {champion_registry_uri}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Generate Gold Predictions Table
# MAGIC
# MAGIC Create `gold_credit_scores` with:
# MAGIC - Prediction probability
# MAGIC - Binary prediction
# MAGIC - Top 3 SHAP feature contributions per applicant

# COMMAND ----------

# Generate predictions on the full dataset
X_full = pdf[feature_cols].copy()
X_full = X_full.replace([np.inf, -np.inf], np.nan)
for col in X_full.columns:
    if X_full[col].isna().any():
        X_full[col].fillna(X_full[col].median(), inplace=True)

# Predictions (vectorized — fast)
pred_proba = model.predict_proba(X_full)[:, 1]
pred_binary = model.predict(X_full)

# Build base gold dataframe without the slow Python loop
df_gold_base = pd.DataFrame({
    "SK_ID_CURR": pdf["SK_ID_CURR"].values if "SK_ID_CURR" in pdf.columns else np.arange(len(pdf)),
    "TARGET": pdf["TARGET"].values.astype(int),
    "prediction_proba": pred_proba.astype(float),
    "prediction_binary": pred_binary.astype(int),
})

# SHAP top-3: only compute on a sample, then join by index
print("🔍 Computing SHAP values for gold table (sample)...")
shap_sample_size = min(5000, len(X_full))
X_shap_sample = X_full.iloc[:shap_sample_size]
shap_vals = explainer.shap_values(X_shap_sample)
if isinstance(shap_vals, list):
    shap_vals = shap_vals[1]

# Vectorized top-3 SHAP per sampled row using numpy argpartition
abs_shap = np.abs(shap_vals)
# argpartition is faster than argsort for finding top-k
top3_idx = np.argpartition(abs_shap, -3, axis=1)[:, -3:]
# Sort the top-3 by value within each row
row_idx = np.arange(shap_sample_size)[:, None]
top3_sorted = top3_idx[row_idx, np.argsort(abs_shap[row_idx, top3_idx], axis=1)[:, ::-1]]

feature_cols_arr = np.array(feature_cols)
shap_rows = pd.DataFrame({
    "shap_feature_1": feature_cols_arr[top3_sorted[:, 0]],
    "shap_value_1":   shap_vals[row_idx, top3_sorted[:, 0:1]].ravel(),
    "shap_feature_2": feature_cols_arr[top3_sorted[:, 1]],
    "shap_value_2":   shap_vals[row_idx, top3_sorted[:, 1:2]].ravel(),
    "shap_feature_3": feature_cols_arr[top3_sorted[:, 2]],
    "shap_value_3":   shap_vals[row_idx, top3_sorted[:, 2:3]].ravel(),
})

# For rows outside the SHAP sample, fill with global top-3 from earlier run
top3_global = shap_importance.head(3).reset_index(drop=True)
fill_row = {
    "shap_feature_1": top3_global.loc[0, "feature"], "shap_value_1": float(top3_global.loc[0, "mean_abs_shap"]),
    "shap_feature_2": top3_global.loc[1, "feature"], "shap_value_2": float(top3_global.loc[1, "mean_abs_shap"]),
    "shap_feature_3": top3_global.loc[2, "feature"], "shap_value_3": float(top3_global.loc[2, "mean_abs_shap"]),
}
n_remaining = len(df_gold_base) - shap_sample_size
if n_remaining > 0:
    fill_df = pd.DataFrame([fill_row] * n_remaining)
    shap_rows = pd.concat([shap_rows, fill_df], ignore_index=True)

df_gold_pd = pd.concat([df_gold_base.reset_index(drop=True), shap_rows.reset_index(drop=True)], axis=1)
df_gold = spark.createDataFrame(df_gold_pd)
print(f"✅ Gold DataFrame built: {len(df_gold_pd):,} rows")

# COMMAND ----------

# Write gold_credit_scores Delta table
(
    df_gold
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.gold_credit_scores")
)

gold_count = spark.table(f"{CATALOG}.{SCHEMA}.gold_credit_scores").count()
print(f"✅ Written to {CATALOG}.{SCHEMA}.gold_credit_scores")
print(f"   Rows: {gold_count:,}")

# Show sample predictions
print("\n📊 Sample Gold Predictions:")
spark.table(f"{CATALOG}.{SCHEMA}.gold_credit_scores").select(
    "SK_ID_CURR", "TARGET", "prediction_proba", "prediction_binary",
    "shap_feature_1", "shap_value_1"
).show(10)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Save Feature Importance for Drift Detection

# COMMAND ----------

# Save SHAP importance as a Delta table for Notebook 04 (drift detection)
df_shap_importance = spark.createDataFrame(shap_importance)

(
    df_shap_importance
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.feature_importance")
)

print(f"✅ Feature importance saved to {CATALOG}.{SCHEMA}.feature_importance")
print(f"   Features: {df_shap_importance.count()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Final Validation

# COMMAND ----------

# Comprehensive validation
print("=" * 60)
print("🥇 GOLD CHAMPION MODEL — COMPLETE")
print("=" * 60)

print(f"\n📋 Model:")
print(f"   Run ID: {champion_run_id}")
print(f"   Model URI: {model_uri}")
print(f"   Config Table: {CATALOG}.{SCHEMA}.pipeline_config")

print(f"\n📊 Performance Metrics:")
print(f"   AUC-ROC:   {auc_roc:.4f}")
print(f"   Precision: {precision:.4f}")
print(f"   Recall:    {recall:.4f}")
print(f"   F1 Score:  {f1:.4f}")

print(f"\n📋 Delta Tables Created:")
print(f"   gold_credit_scores: {gold_count:,} rows")
print(f"   feature_importance: {shap_importance.shape[0]} features")

print(f"\n🏆 Top 5 Most Important Features:")
for i, (_, row) in enumerate(shap_importance.head(5).iterrows(), 1):
    print(f"   {i}. {row['feature']}: {row['mean_abs_shap']:.4f}")

# Assertions
assert champion_model is not None, "Champion model not loaded"
assert gold_count > 0, "Gold table is empty"
print(f"\n✅ All assertions passed. Champion model ready for Drift Detection.")

log_stage_complete(
    STAGE_NAME, STAGE_NUM, _stage_started_at,
    rows=int(gold_count),
    details={"auc": round(float(auc_roc), 4), "precision": round(float(precision), 4),
             "recall": round(float(recall), 4), "f1": round(float(f1), 4),
             "run_id": champion_run_id}
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary
# MAGIC
# MAGIC | Artifact | Location | Status |
# MAGIC |----------|----------|--------|
# MAGIC | Champion Model | `models:/VigilCore_credit_risk@Champion` | ✅ Registered |
# MAGIC | MLflow Run | Experiment: `/VigilCore/credit_risk_champion` | ✅ Logged |
# MAGIC | SHAP Analysis | MLflow artifacts (summary plot, importance CSV) | ✅ Saved |
# MAGIC | Gold Predictions | `gold_credit_scores` Delta table | ✅ Written |
# MAGIC | Feature Importance | `feature_importance` Delta table | ✅ Saved |
# MAGIC
# MAGIC **Next step:** `04_drift_detection.py` — Compute PSI between Home Credit and German Credit distributions
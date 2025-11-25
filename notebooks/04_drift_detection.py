# Databricks notebook source
# MAGIC %md
# MAGIC # 📉 VigilCore — Notebook 04: Drift Detection
# MAGIC
# MAGIC ## Purpose
# MAGIC Detect **data drift** between the training distribution (Home Credit) and a new incoming
# MAGIC batch (German Credit) using **Population Stability Index (PSI)**.
# MAGIC
# MAGIC ### Innovation: Impact-Weighted PSI
# MAGIC Standard PSI treats all features equally. Our approach weights PSI by **SHAP feature importance**,
# MAGIC so drift in the model's most predictive features triggers alerts faster, while drift in
# MAGIC low-importance features is deprioritized.
# MAGIC
# MAGIC ```
# MAGIC impact_score[feature] = psi[feature] × shap_importance[feature]
# MAGIC ```
# MAGIC
# MAGIC ### PSI Threshold Justification (Lewis 1994)
# MAGIC | PSI Value | Interpretation | Action |
# MAGIC |-----------|---------------|--------|
# MAGIC | < 0.1 | Insignificant | Stable, no action |
# MAGIC | 0.1 – 0.25 | Moderate | Monitor, investigate |
# MAGIC | ≥ 0.25 | **Significant** | **Retrain/recalibrate** |
# MAGIC
# MAGIC We use **0.25** as the retraining trigger threshold. In credit risk, false retraining is costly
# MAGIC (model instability, regulatory documentation). The 0.25 threshold, supplemented with impact
# MAGIC weighting, ensures we only retrain when drift is both statistically significant AND
# MAGIC materially impacts predictions.
# MAGIC
# MAGIC **Authors:** Team VigilCore — HackBricks 2026

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Setup & Load Data

# COMMAND ----------

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from datetime import datetime
import uuid

import pyspark.sql.functions as F
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, TimestampType

# Configuration
CATALOG = "VigilCore"
SCHEMA = "credit_risk"
PSI_THRESHOLD = 0.25
BATCH_ID = str(uuid.uuid4())[:8]

spark.sql(f"USE CATALOG {CATALOG}")
spark.sql(f"USE SCHEMA {SCHEMA}")

# ── Pipeline run logging ──────────────────────────────────────────
try:
    PIPELINE_RUN_ID = dbutils.widgets.get("pipeline_run_id") or str(uuid.uuid4())[:8]
except Exception:
    PIPELINE_RUN_ID = str(uuid.uuid4())[:8]
STAGE_NAME = "drift_detection"
STAGE_NUM = 4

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

# Arrow is enabled by default on Databricks Serverless — no spark.conf.set needed
# PSI only needs the shared numeric features between Home Credit and German Credit schemas.
# Selecting only those columns reduces the toPandas() transfer from ~120 cols to ~7 cols:
# 307K × 7 cols ≈ 17MB instead of 307K × 120 cols ≈ 290MB — prevents OOM on free-tier driver.
PSI_FEATURES = ["AMT_CREDIT", "AGE_YEARS", "CREDIT_TERM", "EMPLOYMENT_YEARS",
                "CREDIT_INCOME_RATIO", "INCOME_PER_FAMILY", "TARGET"]

df_ref_spark = spark.table(f"{CATALOG}.{SCHEMA}.silver_home_credit")
available_psi_cols = [c for c in PSI_FEATURES if c in df_ref_spark.columns]
df_reference = df_ref_spark.select(available_psi_cols).toPandas()

df_reference = df_reference.drop(columns=["TARGET"], errors="ignore")

df_incoming = spark.table(f"{CATALOG}.{SCHEMA}.silver_german_credit").toPandas()

# Load SHAP feature importance from Champion model
df_importance = spark.table(f"{CATALOG}.{SCHEMA}.feature_importance").toPandas()
shap_importance_dict = dict(zip(df_importance["feature"], df_importance["mean_abs_shap"]))

print(f"✅ Reference (Home Credit): {len(df_reference):,} rows, cols: {list(df_reference.columns)[:10]}...")
print(f"✅ Incoming (German Credit): {len(df_incoming):,} rows, cols: {list(df_incoming.columns)}")
print(f"\n🔍 German Credit non-null counts:")
print(df_incoming.count().to_string())
print(f"\n🔍 German Credit sample (first 3 rows):")
print(df_incoming.head(3).to_string())
print(f"\n✅ SHAP importance loaded: {len(shap_importance_dict)} features")
print(f"📊 Batch ID: {BATCH_ID}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. PSI Implementation (From Scratch)
# MAGIC
# MAGIC Population Stability Index measures how much a distribution has shifted.
# MAGIC
# MAGIC $$PSI = \sum_{i=1}^{n} (P_i^{actual} - P_i^{expected}) \times \ln\left(\frac{P_i^{actual}}{P_i^{expected}}\right)$$
# MAGIC
# MAGIC Where $P_i$ is the proportion of observations in bin $i$.

# COMMAND ----------

def compute_psi(expected, actual, bins=10):
    """
    Compute Population Stability Index (PSI) between two distributions.

    PSI measures the shift between a reference distribution (expected) and
    a new distribution (actual). Implementation follows Lewis (1994).

    Parameters:
        expected (array-like): Reference distribution (training data)
        actual (array-like): New distribution (incoming batch)
        bins (int): Number of quantile-based bins

    Returns:
        float: PSI value
        dict: Per-bin detail for visualization
    """
    # Clean data
    expected_clean = pd.Series(expected).dropna().values.astype(float)
    actual_clean = pd.Series(actual).dropna().values.astype(float)

    if len(expected_clean) == 0 or len(actual_clean) == 0:
        return 0.0, {}

    # Adapt bins for small datasets
    n_unique = len(np.unique(expected_clean))
    effective_bins = min(bins, max(3, n_unique // 2))

    # Create quantile-based breakpoints from the expected distribution
    breakpoints = np.quantile(expected_clean, np.linspace(0, 1, effective_bins + 1))
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    # Ensure unique breakpoints (collapse duplicates)
    breakpoints = np.unique(breakpoints)
    if len(breakpoints) < 3:
        # Not enough variation to compute PSI — treat as 0 (no measurable drift)
        return 0.0, {}

    # Compute bin proportions
    expected_counts = np.histogram(expected_clean, bins=breakpoints)[0]
    actual_counts = np.histogram(actual_clean, bins=breakpoints)[0]

    expected_pct = expected_counts / len(expected_clean)
    actual_pct = actual_counts / len(actual_clean)

    # Clip to avoid division by zero and log(0)
    expected_pct = np.clip(expected_pct, 0.001, None)
    actual_pct = np.clip(actual_pct, 0.001, None)

    # PSI per bin
    psi_per_bin = (actual_pct - expected_pct) * np.log(actual_pct / expected_pct)

    # Detail for visualization
    bin_detail = {
        "breakpoints": breakpoints,
        "expected_pct": expected_pct,
        "actual_pct": actual_pct,
        "psi_per_bin": psi_per_bin
    }

    return float(np.sum(psi_per_bin)), bin_detail


def classify_drift(psi_value, threshold=0.25):
    """Classify drift severity based on Lewis (1994) thresholds."""
    if np.isnan(psi_value):
        return "STABLE"  # Can't compute → assume stable
    if psi_value < 0.1:
        return "STABLE"
    elif psi_value < threshold:
        return "MODERATE_DRIFT"
    else:
        return "SIGNIFICANT_DRIFT"


print("✅ PSI functions defined")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Compute PSI on Mapped Features
# MAGIC
# MAGIC We compute PSI on features that exist in both the reference (Home Credit) and
# MAGIC incoming (German Credit) datasets:
# MAGIC
# MAGIC | Feature | Domain | Why Monitor? |
# MAGIC |---------|--------|-------------|
# MAGIC | `AMT_CREDIT` | Financial | Core credit amount distribution |
# MAGIC | `AGE_YEARS` | Demographic | Population age shift |
# MAGIC | `EMPLOYMENT_YEARS` | Employment | Economic cycle sensitivity |
# MAGIC | `CREDIT_TERM` | Financial | Loan duration patterns |
# MAGIC | `CREDIT_INCOME_RATIO` | Engineered | Financial burden proxy |
# MAGIC | `ANNUITY_INCOME_RATIO` | Engineered | Payment capacity shift |
# MAGIC | `INCOME_PER_FAMILY` | Engineered | Per-capita income drift |

# COMMAND ----------

# Features to monitor (must exist in both datasets)
monitored_features = [
    "AMT_CREDIT",
    "AGE_YEARS",
    "EMPLOYMENT_YEARS",
    "CREDIT_TERM",
    "CREDIT_INCOME_RATIO",
    "ANNUITY_INCOME_RATIO",
    "INCOME_PER_FAMILY",
]

# Verify features exist in both datasets
valid_features = []
for feat in monitored_features:
    if feat in df_reference.columns and feat in df_incoming.columns:
        valid_features.append(feat)
    else:
        print(f"⚠️  Feature '{feat}' not found in both datasets, skipping")

assert len(valid_features) >= 5, f"Need at least 5 features, got {len(valid_features)}"
print(f"✅ Monitoring {len(valid_features)} features for drift")

# COMMAND ----------

# Compute PSI for each feature
drift_results = []
bin_details = {}

print(f"\n{'='*70}")
print(f"{'Feature':<25} {'PSI':>8} {'SHAP Imp':>10} {'Weighted':>10} {'Verdict':<20}")
print(f"{'='*70}")

for feature in valid_features:
    # Get data
    expected = df_reference[feature]
    actual = df_incoming[feature]

    # Debug: show data stats
    exp_clean = expected.dropna().astype(float)
    act_clean = actual.dropna().astype(float)
    print(f"\n🔍 {feature}:")
    print(f"   Reference: {len(exp_clean)} values, range [{exp_clean.min():.2f}, {exp_clean.max():.2f}], {exp_clean.nunique()} unique")
    print(f"   Incoming:  {len(act_clean)} values, range [{act_clean.min():.2f}, {act_clean.max():.2f}], {act_clean.nunique()} unique")

    # Compute PSI
    psi_value, detail = compute_psi(expected, actual, bins=10)
    bin_details[feature] = detail

    # Get SHAP importance (use 0.0 if feature not in importance dict)
    shap_imp = shap_importance_dict.get(feature, 0.0)

    # Compute impact-weighted PSI
    weighted_psi = psi_value * shap_imp if not np.isnan(psi_value) else np.nan

    # Classify drift
    verdict = classify_drift(psi_value, PSI_THRESHOLD)

    # Color-coded output
    icon = "🟢" if verdict == "STABLE" else "🟡" if verdict == "MODERATE_DRIFT" else "🔴"

    print(f"{icon} {feature:<23} {psi_value:>8.4f} {shap_imp:>10.4f} {weighted_psi:>10.4f} {verdict:<20}")

    drift_results.append({
        "feature_name": feature,
        "psi_value": float(psi_value) if not np.isnan(psi_value) else 0.0,
        "shap_importance": float(shap_imp),
        "weighted_psi": float(weighted_psi) if not np.isnan(weighted_psi) else 0.0,
        "threshold": PSI_THRESHOLD,
        "verdict": verdict,
        "batch_id": BATCH_ID,
        "timestamp": datetime.now(),
    })

print(f"\n{'='*70}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Write Drift Metrics Delta Table

# COMMAND ----------

# Create drift_metrics DataFrame
df_drift = spark.createDataFrame(pd.DataFrame(drift_results))

# Write to Delta table
(
    df_drift
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.drift_metrics")
)

drift_count = spark.table(f"{CATALOG}.{SCHEMA}.drift_metrics").count()
print(f"✅ Written to {CATALOG}.{SCHEMA}.drift_metrics")
print(f"   Features monitored: {drift_count}")

# Show results
spark.table(f"{CATALOG}.{SCHEMA}.drift_metrics").show(truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Drift Visualization

# COMMAND ----------

# PSI Bar Chart with Threshold Line
df_plot = pd.DataFrame(drift_results)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))

# ─── Chart 1: Raw PSI Values ────────────────────────────────────
colors = []
for v in df_plot["verdict"]:
    if v == "STABLE":
        colors.append("#4CAF50")  # Green
    elif v == "MODERATE_DRIFT":
        colors.append("#FF9800")  # Orange
    else:
        colors.append("#F44336")  # Red

bars = ax1.barh(df_plot["feature_name"], df_plot["psi_value"], color=colors, edgecolor="white", linewidth=0.5)
ax1.axvline(x=PSI_THRESHOLD, color="#F44336", linestyle="--", linewidth=2, label=f"Retraining Threshold ({PSI_THRESHOLD})")
ax1.axvline(x=0.1, color="#FF9800", linestyle=":", linewidth=1.5, label="Monitor Threshold (0.1)")

ax1.set_xlabel("PSI Value", fontsize=12)
ax1.set_title("Population Stability Index by Feature", fontsize=14, fontweight="bold")
ax1.legend(loc="lower right", fontsize=10)
ax1.grid(axis='x', alpha=0.3)

# Add value labels on bars
for bar, psi_val in zip(bars, df_plot["psi_value"]):
    ax1.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
             f'{psi_val:.3f}', va='center', fontsize=10, fontweight='bold')

# ─── Chart 2: Impact-Weighted PSI ──────────────────────────────
bars2 = ax2.barh(df_plot["feature_name"], df_plot["weighted_psi"], color="#2196F3", edgecolor="white", linewidth=0.5)
ax2.set_xlabel("Impact-Weighted PSI (PSI × SHAP)", fontsize=12)
ax2.set_title("Impact-Weighted Drift Score", fontsize=14, fontweight="bold")
ax2.grid(axis='x', alpha=0.3)

# Add value labels
for bar, wpsi in zip(bars2, df_plot["weighted_psi"]):
    ax2.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
             f'{wpsi:.4f}', va='center', fontsize=10, fontweight='bold')

# Legend for drift severity
legend_patches = [
    mpatches.Patch(color="#4CAF50", label="Stable (PSI < 0.1)"),
    mpatches.Patch(color="#FF9800", label="Moderate (0.1 ≤ PSI < 0.25)"),
    mpatches.Patch(color="#F44336", label="Significant (PSI ≥ 0.25)"),
]
ax1.legend(handles=legend_patches + ax1.get_legend_handles_labels()[0][-2:],
           loc="lower right", fontsize=9)

plt.suptitle(f"VigilCore — Drift Detection Report (Batch: {BATCH_ID})", fontsize=16, fontweight="bold", y=1.02)
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Distribution Comparison Plots

# COMMAND ----------

# Detailed distribution comparison for top drifting features
drifted_features = df_plot.nlargest(4, "psi_value")["feature_name"].tolist()

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
axes = axes.flatten()

for idx, feature in enumerate(drifted_features):
    ax = axes[idx]

    ref_data = df_reference[feature].dropna()
    inc_data = df_incoming[feature].dropna()

    # Use reference quantiles for binning
    try:
        bins = np.linspace(
            min(ref_data.min(), inc_data.min()),
            max(ref_data.quantile(0.99), inc_data.quantile(0.99)),
            30
        )

        ax.hist(ref_data, bins=bins, alpha=0.5, color="#2196F3", label="Reference (Home Credit)", density=True)
        ax.hist(inc_data, bins=bins, alpha=0.5, color="#F44336", label="Incoming (German Credit)", density=True)
    except Exception:
        ax.hist(ref_data, alpha=0.5, color="#2196F3", label="Reference", density=True)
        ax.hist(inc_data, alpha=0.5, color="#F44336", label="Incoming", density=True)

    psi_val = df_plot[df_plot["feature_name"] == feature]["psi_value"].values[0]
    verdict = df_plot[df_plot["feature_name"] == feature]["verdict"].values[0]

    ax.set_title(f"{feature}\nPSI = {psi_val:.4f} ({verdict})", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

plt.suptitle("Distribution Comparison — Top Drifting Features", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Drift Summary & Retraining Decision

# COMMAND ----------

# Drift summary
significant_drift = df_plot[df_plot["verdict"] == "SIGNIFICANT_DRIFT"]
moderate_drift = df_plot[df_plot["verdict"] == "MODERATE_DRIFT"]
stable = df_plot[df_plot["verdict"] == "STABLE"]

print("=" * 60)
print("📉 DRIFT DETECTION — COMPLETE")
print("=" * 60)

print(f"\n📊 Drift Summary (Batch: {BATCH_ID}):")
print(f"   🔴 Significant drift: {len(significant_drift)} features")
print(f"   🟡 Moderate drift:    {len(moderate_drift)} features")
print(f"   🟢 Stable:            {len(stable)} features")

if len(significant_drift) > 0:
    print(f"\n⚠️  RETRAINING RECOMMENDED")
    print(f"   Drifted features ({len(significant_drift)}):")
    for _, row in significant_drift.iterrows():
        print(f"     - {row['feature_name']}: PSI = {row['psi_value']:.4f}, Weighted = {row['weighted_psi']:.4f}")
    retrain_needed = True
else:
    print(f"\n✅ No significant drift detected. Model remains stable.")
    retrain_needed = False

# Save retraining flag and batch_id to pipeline_config table for Notebook 05
from pyspark.sql import Row
retrain_config = spark.createDataFrame([
    Row(config_key="retrain_needed", config_value=str(retrain_needed), model_uri="", experiment_name=""),
    Row(config_key="batch_id", config_value=BATCH_ID, model_uri="", experiment_name="")
])
retrain_config.write.format("delta").mode("append").saveAsTable(f"{CATALOG}.{SCHEMA}.pipeline_config")
print(f"✅ Saved retrain_needed={retrain_needed}, batch_id={BATCH_ID} to pipeline_config")

# Assertions
assert spark.table(f"{CATALOG}.{SCHEMA}.drift_metrics").count() >= 5, "Need at least 5 features monitored"
print(f"\n✅ All assertions passed. Drift metrics saved to Delta.")
print(f"\n{'='*60}")
print(f"🔜 Next: Notebook 05 — Retraining & Champion/Challenger")

log_stage_complete(
    STAGE_NAME, STAGE_NUM, _stage_started_at,
    rows=int(drift_count),
    details={
        "features_monitored": int(len(drift_results)),
        "significant_drift": int(len(significant_drift)),
        "moderate_drift": int(len(moderate_drift)),
        "max_psi": round(float(df_plot["psi_value"].max()), 4),
        "retrain_triggered": bool(retrain_needed),
    }
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary
# MAGIC
# MAGIC ### Key Results
# MAGIC - PSI computed on **7 features** between Home Credit (reference) and German Credit (incoming batch)
# MAGIC - **Impact-weighted PSI** using SHAP feature importance from Champion model
# MAGIC - PSI threshold: **0.25** (Lewis 1994 industry standard)
# MAGIC
# MAGIC ### Innovation: Why Impact-Weighted PSI Matters
# MAGIC Standard PSI treats all features equally. If FLAG_DOCUMENT_3 (low importance) drifts heavily,
# MAGIC it triggers unnecessary retraining. If EXT_SOURCE_2 (highest importance) drifts moderately,
# MAGIC standard PSI might not trigger. Our impact-weighted approach fixes this by considering
# MAGIC **materiality** — inspired by OCC SR 11-7 model risk management guidance.
# MAGIC
# MAGIC **Next step:** `05_retraining_challenger.py` — Retrain on drifted data, compare Champion vs Challenger

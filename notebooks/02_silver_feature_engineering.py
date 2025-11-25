# Databricks notebook source
# MAGIC %md
# MAGIC # 🪙 VigilCore — Notebook 02: Silver Feature Engineering
# MAGIC
# MAGIC ## Purpose
# MAGIC Transform raw Bronze data into clean, engineered Silver tables ready for ML training and drift detection.
# MAGIC
# MAGIC ### Processing Pipeline
# MAGIC ```
# MAGIC bronze_home_credit → null imputation → anomaly handling → feature engineering → encoding → silver_home_credit
# MAGIC bronze_german_credit → column mapping → type conversion → silver_german_credit
# MAGIC ```
# MAGIC
# MAGIC ### Engineered Features
# MAGIC | Feature | Formula | Business Logic |
# MAGIC |---------|---------|----------------|
# MAGIC | `CREDIT_INCOME_RATIO` | AMT_CREDIT / AMT_INCOME_TOTAL | Credit burden relative to income |
# MAGIC | `ANNUITY_INCOME_RATIO` | AMT_ANNUITY / AMT_INCOME_TOTAL | Monthly payment capacity |
# MAGIC | `CREDIT_TERM` | AMT_CREDIT / AMT_ANNUITY | Effective loan duration in months |
# MAGIC | `AGE_YEARS` | DAYS_BIRTH / -365 | Applicant age in years |
# MAGIC | `EMPLOYMENT_YEARS` | DAYS_EMPLOYED / -365 | Employment tenure in years |
# MAGIC | `INCOME_PER_FAMILY` | AMT_INCOME_TOTAL / CNT_FAM_MEMBERS | Per-capita family income |
# MAGIC
# MAGIC **Authors:** Team VigilCore — HackBricks 2026

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Setup & Load Bronze Data

# COMMAND ----------

import json
import uuid
from datetime import datetime
import pyspark.sql.functions as F
from pyspark.sql.types import DoubleType, IntegerType

# Configuration
CATALOG = "VigilCore"
SCHEMA = "credit_risk"

spark.sql(f"USE CATALOG {CATALOG}")
spark.sql(f"USE SCHEMA {SCHEMA}")

# ── Pipeline run logging ──────────────────────────────────────────
try:
    PIPELINE_RUN_ID = dbutils.widgets.get("pipeline_run_id") or str(uuid.uuid4())[:8]
except Exception:
    PIPELINE_RUN_ID = str(uuid.uuid4())[:8]
STAGE_NAME = "silver_engineering"
STAGE_NUM = 2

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

# Load bronze tables
df_hc = spark.table(f"{CATALOG}.{SCHEMA}.bronze_home_credit")
df_gc = spark.table(f"{CATALOG}.{SCHEMA}.bronze_german_credit")

print(f"✅ Loaded bronze_home_credit: {df_hc.count():,} rows, {len(df_hc.columns)} columns")
print(f"✅ Loaded bronze_german_credit: {df_gc.count():,} rows, {len(df_gc.columns)} columns")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Home Credit — Null Analysis & Imputation
# MAGIC
# MAGIC ### Strategy
# MAGIC - **EXT_SOURCE columns:** Median imputation (highest predictive power, ~15-40% missing)
# MAGIC - **DAYS_EMPLOYED anomaly:** 55K entries with value 365243 → create binary flag, set to NaN
# MAGIC - **Numeric nulls:** Median imputation for remaining numeric columns
# MAGIC - **Categorical nulls:** Fill with "UNKNOWN"

# COMMAND ----------

# Analyze null percentages for key columns
key_columns = [
    "TARGET", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
    "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
    "DAYS_BIRTH", "DAYS_EMPLOYED", "CNT_FAM_MEMBERS",
    "CODE_GENDER", "FLAG_OWN_CAR", "FLAG_OWN_REALTY"
]

total_rows = df_hc.count()
print("📊 Null Analysis — Key Columns:")
print(f"{'Column':<25} {'Nulls':>10} {'%':>8}")
print("-" * 45)

for col in key_columns:
    if col in df_hc.columns:
        null_count = df_hc.filter(F.col(col).isNull()).count()
        pct = (null_count / total_rows) * 100
        print(f"{col:<25} {null_count:>10,} {pct:>7.1f}%")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2.1 DAYS_EMPLOYED Anomaly
# MAGIC
# MAGIC ~55K entries have `DAYS_EMPLOYED = 365243` (placeholder for "no employment data").
# MAGIC This is a well-known anomaly in the Home Credit dataset.
# MAGIC
# MAGIC **Strategy:**
# MAGIC 1. Create binary flag `EMPLOYED_ANOMALY` (1 = anomalous, 0 = normal)
# MAGIC 2. Replace anomalous values with `null` (will be handled by imputation)

# COMMAND ----------

# Handle DAYS_EMPLOYED anomaly
DAYS_EMPLOYED_ANOMALY = 365243

anomaly_count = df_hc.filter(F.col("DAYS_EMPLOYED") == DAYS_EMPLOYED_ANOMALY).count()
print(f"⚠️  DAYS_EMPLOYED anomaly count: {anomaly_count:,} ({anomaly_count/total_rows*100:.1f}%)")

# Create anomaly flag and clean DAYS_EMPLOYED
df_hc = df_hc.withColumn(
    "EMPLOYED_ANOMALY",
    F.when(F.col("DAYS_EMPLOYED") == DAYS_EMPLOYED_ANOMALY, 1).otherwise(0)
)

df_hc = df_hc.withColumn(
    "DAYS_EMPLOYED",
    F.when(F.col("DAYS_EMPLOYED") == DAYS_EMPLOYED_ANOMALY, None).otherwise(F.col("DAYS_EMPLOYED"))
)

print(f"✅ Created EMPLOYED_ANOMALY flag")
print(f"✅ Replaced {anomaly_count:,} anomalous DAYS_EMPLOYED values with null")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2.2 Null Imputation

# COMMAND ----------

# NOTE: pyspark.ml.feature.Imputer is NOT whitelisted on Serverless compute.
# Using manual median imputation via approxQuantile instead.

# Identify numeric columns for median imputation
numeric_impute_cols = [
    "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
    "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
    "DAYS_BIRTH", "DAYS_EMPLOYED", "DAYS_REGISTRATION", "DAYS_ID_PUBLISH",
    "CNT_FAM_MEMBERS", "CNT_CHILDREN",
    "REGION_POPULATION_RELATIVE", "HOUR_APPR_PROCESS_START",
    "OBS_30_CNT_SOCIAL_CIRCLE", "DEF_30_CNT_SOCIAL_CIRCLE",
    "OBS_60_CNT_SOCIAL_CIRCLE", "DEF_60_CNT_SOCIAL_CIRCLE",
]

# Filter to columns that actually exist in the dataframe
numeric_impute_cols = [c for c in numeric_impute_cols if c in df_hc.columns]

# Cast to Double for imputation
for col_name in numeric_impute_cols:
    df_hc = df_hc.withColumn(col_name, F.col(col_name).cast(DoubleType()))

# Compute medians using approxQuantile (Serverless-safe)
medians = {}
for col_name in numeric_impute_cols:
    med = df_hc.approxQuantile(col_name, [0.5], 0.01)
    medians[col_name] = med[0] if med and med[0] is not None else 0.0

# Apply median fill
df_hc = df_hc.fillna(medians)

print(f"✅ Median imputation applied to {len(numeric_impute_cols)} numeric columns")

# COMMAND ----------

# Categorical null handling — fill with "UNKNOWN"
from pyspark.sql.types import StringType as ST
categorical_cols = [
    field.name for field in df_hc.schema.fields
    if isinstance(field.dataType, ST)
]

for col_name in categorical_cols:
    df_hc = df_hc.withColumn(
        col_name,
        F.when(F.col(col_name).isNull(), F.lit("UNKNOWN")).otherwise(F.col(col_name))
    )

print(f"✅ Filled nulls in {len(categorical_cols)} categorical columns with 'UNKNOWN'")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Feature Engineering
# MAGIC
# MAGIC Creating 6 domain-specific engineered features that capture key credit risk signals.

# COMMAND ----------

# Feature Engineering — 6 new features
df_hc = df_hc.withColumn(
    "CREDIT_INCOME_RATIO",
    F.when(F.col("AMT_INCOME_TOTAL") > 0,
           F.col("AMT_CREDIT") / F.col("AMT_INCOME_TOTAL"))
    .otherwise(None)
)

df_hc = df_hc.withColumn(
    "ANNUITY_INCOME_RATIO",
    F.when(F.col("AMT_INCOME_TOTAL") > 0,
           F.col("AMT_ANNUITY") / F.col("AMT_INCOME_TOTAL"))
    .otherwise(None)
)

df_hc = df_hc.withColumn(
    "CREDIT_TERM",
    F.when(F.col("AMT_ANNUITY") > 0,
           F.col("AMT_CREDIT") / F.col("AMT_ANNUITY"))
    .otherwise(None)
)

df_hc = df_hc.withColumn(
    "AGE_YEARS",
    F.col("DAYS_BIRTH") / -365.0
)

df_hc = df_hc.withColumn(
    "EMPLOYMENT_YEARS",
    F.when(F.col("DAYS_EMPLOYED").isNotNull(),
           F.col("DAYS_EMPLOYED") / -365.0)
    .otherwise(None)
)

# INCOME_PER_FAMILY — use CNT_FAM_MEMBERS if available, else CNT_CHILDREN + 1
if "CNT_FAM_MEMBERS" in df_hc.columns:
    df_hc = df_hc.withColumn(
        "INCOME_PER_FAMILY",
        F.when(F.col("CNT_FAM_MEMBERS") > 0,
               F.col("AMT_INCOME_TOTAL") / F.col("CNT_FAM_MEMBERS"))
        .otherwise(None)
    )
elif "CNT_CHILDREN" in df_hc.columns:
    df_hc = df_hc.withColumn(
        "INCOME_PER_FAMILY",
        F.col("AMT_INCOME_TOTAL") / (F.col("CNT_CHILDREN") + 1)
    )
else:
    df_hc = df_hc.withColumn("INCOME_PER_FAMILY", F.col("AMT_INCOME_TOTAL"))

# Verify new features
engineered_features = [
    "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO", "CREDIT_TERM",
    "AGE_YEARS", "EMPLOYMENT_YEARS", "INCOME_PER_FAMILY"
]
# Filter to features that were actually created
engineered_features = [f for f in engineered_features if f in df_hc.columns]

print("📊 Engineered Feature Statistics:")
df_hc.select(engineered_features).describe().show()

print(f"✅ Created {len(engineered_features)} engineered features")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Categorical Encoding
# MAGIC
# MAGIC **Strategy:**
# MAGIC - **Low cardinality (≤ 5 categories):** One-hot encoding (e.g., CODE_GENDER, FLAG_OWN_CAR)
# MAGIC - **High cardinality (> 5 categories):** Label encoding (e.g., ORGANIZATION_TYPE, OCCUPATION_TYPE)

# COMMAND ----------

# NOTE: Categorical encoding is done in NB03 using pandas pd.factorize() after toPandas().
# This avoids the slow Window-based dense_rank approach that takes 20+ minutes on Serverless.
# String columns are kept as-is in the silver table and encoded at training time.
from pyspark.sql.types import StringType as ST

all_categorical = [
    field.name for field in df_hc.schema.fields
    if isinstance(field.dataType, ST) and field.name not in ["SK_ID_CURR"]
]
print(f"📊 Found {len(all_categorical)} categorical columns (encoding deferred to NB03)")
print(f"   Columns: {all_categorical[:5]}...")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Write Silver Home Credit Table
# MAGIC
# MAGIC Select the final feature set for the Silver layer. We keep:
# MAGIC - ID column (SK_ID_CURR)
# MAGIC - Target variable
# MAGIC - All numeric features (original + engineered)
# MAGIC - Encoded categorical features
# MAGIC - EMPLOYED_ANOMALY flag

# COMMAND ----------

# Write silver_home_credit Delta table
(
    df_hc
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.silver_home_credit")
)

# Read schema once — avoids re-scanning the 307K-row table just for a count/col check
_silver_ref = spark.table(f"{CATALOG}.{SCHEMA}.silver_home_credit")
silver_hc_cols = len(_silver_ref.columns)

print(f"✅ Written to {CATALOG}.{SCHEMA}.silver_home_credit")
print(f"   Columns: {silver_hc_cols}")
print(f"   (Row count skipped — count() triggers full scan; verify via DESCRIBE DETAIL if needed)")

# Verify engineered features exist
silver_cols = _silver_ref.columns
for feat in engineered_features:
    assert feat in silver_cols, f"❌ Missing engineered feature: {feat}"
print(f"✅ All {len(engineered_features)} engineered features present in silver table")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. German Credit → Column Mapping
# MAGIC
# MAGIC Map German Credit attributes to Home Credit schema for drift detection.
# MAGIC
# MAGIC | German Credit Column | Mapping | Home Credit Equivalent |
# MAGIC |---------------------|---------|----------------------|
# MAGIC | `credit_amount` (A5) | Direct | `AMT_CREDIT` |
# MAGIC | `age` (A13) | Direct | `AGE_YEARS` |
# MAGIC | `duration` (A2) | Direct | `CREDIT_TERM` (proxy) |
# MAGIC | `employment` (A7) | Ordinal mapping | `EMPLOYMENT_YEARS` |
# MAGIC | `checking_status` (A1) | Ordinal mapping | Financial stability proxy |
# MAGIC | Derived | credit_amount / income proxy | `CREDIT_INCOME_RATIO` |

# COMMAND ----------

# German Credit column mapping
df_gc_mapped = df_gc.select(
    # Direct mappings
    F.col("credit_amount").cast(DoubleType()).alias("AMT_CREDIT"),
    F.col("age").cast(DoubleType()).alias("AGE_YEARS"),
    F.col("duration").cast(DoubleType()).alias("CREDIT_TERM"),

    # Employment mapping — ordinal encoding of employment duration categories
    # A71: unemployed → 0, A72: <1yr → 0.5, A73: 1-4yr → 2.5, A74: 4-7yr → 5.5, A75: 7+yr → 10
    F.when(F.col("employment") == "A71", 0.0)
     .when(F.col("employment") == "A72", 0.5)
     .when(F.col("employment") == "A73", 2.5)
     .when(F.col("employment") == "A74", 5.5)
     .when(F.col("employment") == "A75", 10.0)
     .otherwise(None)
     .cast(DoubleType())
     .alias("EMPLOYMENT_YEARS"),

    # Checking status mapping — ordinal encoding of financial stability
    # A11: <0 DM → 0, A12: 0-200 DM → 1, A13: >=200 DM → 2, A14: no account → -1
    F.when(F.col("checking_status") == "A11", 0.0)
     .when(F.col("checking_status") == "A12", 1.0)
     .when(F.col("checking_status") == "A13", 2.0)
     .when(F.col("checking_status") == "A14", -1.0)
     .otherwise(None)
     .cast(DoubleType())
     .alias("CHECKING_STATUS_ORD"),

    # Keep class label (remap: 1=Good→0, 2=Bad→1 to match Home Credit TARGET convention)
    F.when(F.col("class") == 1, 0).otherwise(1).alias("TARGET"),

    # Additional useful columns
    F.col("installment_rate").cast(DoubleType()).alias("INSTALLMENT_RATE"),
    F.col("num_dependents").cast(DoubleType()).alias("CNT_FAM_MEMBERS"),
)

# Derive CREDIT_INCOME_RATIO proxy
# German Credit doesn't have income directly, use credit_amount / (installment_rate_pct * duration) as proxy
# Simpler: just use credit_amount scaled for PSI comparison
df_gc_mapped = df_gc_mapped.withColumn(
    "CREDIT_INCOME_RATIO",
    F.when(F.col("INSTALLMENT_RATE") > 0,
           F.col("AMT_CREDIT") / (F.col("INSTALLMENT_RATE") * 1000.0))  # Scale factor
    .otherwise(None)
)

# Derive INCOME_PER_FAMILY proxy
df_gc_mapped = df_gc_mapped.withColumn(
    "INCOME_PER_FAMILY",
    F.when(F.col("CNT_FAM_MEMBERS") > 0,
           F.col("AMT_CREDIT") / (F.col("CREDIT_TERM") * F.col("CNT_FAM_MEMBERS")))
    .otherwise(None)
)

# Derive ANNUITY_INCOME_RATIO proxy
df_gc_mapped = df_gc_mapped.withColumn(
    "ANNUITY_INCOME_RATIO",
    F.when(F.col("CREDIT_TERM") > 0,
           F.col("AMT_CREDIT") / (F.col("CREDIT_TERM") * 100.0))  # Proxy for monthly payment ratio
    .otherwise(None)
)

print("📊 German Credit Mapped Schema:")
df_gc_mapped.printSchema()
print("\n📊 Sample data:")
df_gc_mapped.describe().show()

# COMMAND ----------

# Write silver_german_credit Delta table
(
    df_gc_mapped
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.silver_german_credit")
)

silver_gc_count = spark.table(f"{CATALOG}.{SCHEMA}.silver_german_credit").count()
silver_gc_cols = len(spark.table(f"{CATALOG}.{SCHEMA}.silver_german_credit").columns)

print(f"✅ Written to {CATALOG}.{SCHEMA}.silver_german_credit")
print(f"   Rows:    {silver_gc_count:,}")
print(f"   Columns: {silver_gc_cols}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Silver Layer Validation

# COMMAND ----------

# Final validation
print("=" * 60)
print("🪙 SILVER LAYER FEATURE ENGINEERING — COMPLETE")
print("=" * 60)

# Validate silver_home_credit
shc = spark.table(f"{CATALOG}.{SCHEMA}.silver_home_credit")
print(f"\n📋 silver_home_credit:")
print(f"   Columns: {len(shc.columns)}")
# Skip shc.count() — full scan on 307K rows; row count is visible in NB03 after toPandas()

# Verify all engineered features exist
for feat in engineered_features:
    assert feat in shc.columns, f"❌ Missing: {feat}"
print(f"   ✅ All 6 engineered features present")

# Verify EMPLOYED_ANOMALY exists
assert "EMPLOYED_ANOMALY" in shc.columns
print(f"   ✅ EMPLOYED_ANOMALY flag present")

# Validate silver_german_credit
sgc = spark.table(f"{CATALOG}.{SCHEMA}.silver_german_credit")
print(f"\n📋 silver_german_credit:")
print(f"   Rows:    {sgc.count():,}")
print(f"   Columns: {len(sgc.columns)}")

# Verify mapped columns for PSI comparison
psi_comparison_cols = ["AMT_CREDIT", "AGE_YEARS", "CREDIT_TERM", "EMPLOYMENT_YEARS", "CREDIT_INCOME_RATIO"]
for col in psi_comparison_cols:
    assert col in sgc.columns, f"❌ Missing PSI column: {col}"
print(f"   ✅ All {len(psi_comparison_cols)} PSI comparison columns present")

print(f"\n✅ Silver layer ready for Gold model training and Drift detection.")

log_stage_complete(
    STAGE_NAME, STAGE_NUM, _stage_started_at,
    rows=sgc.count() + spark.table(f"{CATALOG}.{SCHEMA}.silver_home_credit").count(),
    details={
        "engineered_features": len(engineered_features),
        "null_imputation_cols": len(numeric_impute_cols),
        "silver_gc_rows": int(sgc.count()),
    }
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary
# MAGIC
# MAGIC ### silver_home_credit
# MAGIC - **Source:** bronze_home_credit (307K rows)
# MAGIC - **Transformations:** Null imputation (median/UNKNOWN), DAYS_EMPLOYED anomaly handling, 6 engineered features, categorical encoding
# MAGIC - **Key features for model:** EXT_SOURCE_1/2/3, CREDIT_INCOME_RATIO, ANNUITY_INCOME_RATIO, AGE_YEARS, EMPLOYMENT_YEARS
# MAGIC
# MAGIC ### silver_german_credit
# MAGIC - **Source:** bronze_german_credit (1K rows)
# MAGIC - **Transformations:** Column mapping to Home Credit schema, ordinal encoding, derived ratio features
# MAGIC - **Purpose:** Drift detection batch — represents shifted population distribution
# MAGIC
# MAGIC **Next step:** `03_gold_champion_model.py` — Train XGBoost, log with MLflow, register as @Champion

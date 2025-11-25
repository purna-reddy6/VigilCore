# Databricks notebook source
# MAGIC %md
# MAGIC # 🟤 VigilCore — Notebook 01: Bronze Ingestion
# MAGIC
# MAGIC ## Purpose
# MAGIC Load raw datasets into the Bronze layer of our Delta Lakehouse medallion architecture.
# MAGIC
# MAGIC | Dataset | Source | Expected Rows | Role |
# MAGIC |---------|--------|:---:|------|
# MAGIC | Home Credit Default Risk | Kaggle `application_train.csv` | ~307,511 | Training distribution (Champion model) |
# MAGIC | German Credit | UCI Machine Learning Repository | 1,000 | Drift detection batch (shifted population) |
# MAGIC
# MAGIC ### Medallion Architecture
# MAGIC ```
# MAGIC Bronze (Raw) → Silver (Cleaned + Engineered) → Gold (ML-ready + Predictions)
# MAGIC ```
# MAGIC
# MAGIC **Authors:** Team VigilCore — HackBricks 2026

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Setup & Configuration

# COMMAND ----------

import json
import uuid
from datetime import datetime
import pyspark.sql.functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, IntegerType, DoubleType, LongType
)

# Configuration
CATALOG = "VigilCore"
SCHEMA = "credit_risk"

# Database setup - create catalog and schema if they don't exist
spark.sql(f"CREATE CATALOG IF NOT EXISTS {CATALOG}")
spark.sql(f"USE CATALOG {CATALOG}")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA}")
spark.sql(f"USE SCHEMA {SCHEMA}")

print(f"✅ Using catalog: {CATALOG}, schema: {SCHEMA}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Pipeline Run Logging

# COMMAND ----------

# Pipeline run ID — passed by Workflow Job, or auto-generated for standalone runs
try:
    PIPELINE_RUN_ID = dbutils.widgets.get("pipeline_run_id") or str(uuid.uuid4())[:8]
except Exception:
    PIPELINE_RUN_ID = str(uuid.uuid4())[:8]
STAGE_NAME = "bronze_ingestion"
STAGE_NUM = 1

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

def log_stage_start(stage_name: str, stage_num: int) -> datetime:
    started = datetime.now()
    _write_log({
        "run_id": PIPELINE_RUN_ID, "stage": stage_name, "stage_num": stage_num,
        "status": "STARTED", "started_at": started,
        "finished_at": None, "duration_secs": None,
        "rows_processed": None, "details": "{}"
    })
    print(f"📋 [{PIPELINE_RUN_ID}] Stage {stage_num} STARTED: {stage_name}")
    return started

def log_stage_complete(stage_name: str, stage_num: int, started_at: datetime, rows: int, details: dict):
    finished = datetime.now()
    _write_log({
        "run_id": PIPELINE_RUN_ID, "stage": stage_name, "stage_num": stage_num,
        "status": "COMPLETE", "started_at": started_at,
        "finished_at": finished,
        "duration_secs": (finished - started_at).total_seconds(),
        "rows_processed": rows, "details": json.dumps(details)
    })
    print(f"✅ [{PIPELINE_RUN_ID}] Stage {stage_num} COMPLETE: {stage_name} | {rows:,} rows | {(finished-started_at).total_seconds():.1f}s")

_stage_started_at = log_stage_start(STAGE_NAME, STAGE_NUM)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Ingest Home Credit Dataset
# MAGIC
# MAGIC **Source:** Kaggle Home Credit Default Risk — `application_train.csv`
# MAGIC
# MAGIC This is the primary dataset with ~307K loan applications. It contains 122 features
# MAGIC covering applicant demographics, financial information, and external credit scores.
# MAGIC The `TARGET` column indicates default status (1 = default, 0 = no default).
# MAGIC
# MAGIC **Class distribution:** ~92% non-default, ~8% default (significant imbalance)

# COMMAND ----------

# Load Home Credit application_train.csv
# The file should be uploaded to DBFS or a Unity Catalog volume
# Adjust the path based on where the data is stored

# Try multiple possible locations
home_credit_paths = [
    "/Volumes/VigilCore/credit_risk/raw_data/application_train.csv",
    "/FileStore/tables/application_train.csv",
    "/databricks-datasets/home-credit/application_train.csv",
    "dbfs:/FileStore/tables/application_train.csv",
]

df_home_credit = None
for path in home_credit_paths:
    try:
        df_home_credit = (
            spark.read
            .option("header", "true")
            .option("inferSchema", "true")
            .csv(path)
        )
        print(f"✅ Loaded Home Credit data from: {path}")
        break
    except Exception as e:
        print(f"⚠️  Path not found: {path}")
        continue

if df_home_credit is None:
    raise FileNotFoundError(
        "❌ Home Credit dataset not found. Please upload application_train.csv to one of:\n"
        "  - /Volumes/VigilCore/credit_risk/raw_data/\n"
        "  - /FileStore/tables/\n"
        "Use: Upload Data UI or dbutils.fs.cp()"
    )

# COMMAND ----------

# Quick validation
row_count = df_home_credit.count()
col_count = len(df_home_credit.columns)

print(f"📊 Home Credit Dataset Stats:")
print(f"   Rows:    {row_count:,}")
print(f"   Columns: {col_count}")
print(f"   Target distribution:")

df_home_credit.groupBy("TARGET").count().orderBy("TARGET").show()

assert row_count > 10000, f"Expected > 10K rows, got {row_count:,}"
print(f"✅ Row count validated: {row_count:,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Home Credit Schema Overview
# MAGIC
# MAGIC | Category | Key Columns | Description |
# MAGIC |----------|-------------|-------------|
# MAGIC | **Target** | `TARGET` | Binary default label (1 = default) |
# MAGIC | **Financial** | `AMT_INCOME_TOTAL`, `AMT_CREDIT`, `AMT_ANNUITY`, `AMT_GOODS_PRICE` | Loan financials |
# MAGIC | **External Scores** | `EXT_SOURCE_1`, `EXT_SOURCE_2`, `EXT_SOURCE_3` | External credit scores (highest predictive power) |
# MAGIC | **Temporal** | `DAYS_BIRTH`, `DAYS_EMPLOYED`, `DAYS_REGISTRATION` | Days-based temporal features |
# MAGIC | **Demographics** | `CODE_GENDER`, `CNT_CHILDREN`, `CNT_FAM_MEMBERS` | Applicant demographics |
# MAGIC | **Housing** | `FLAG_OWN_CAR`, `FLAG_OWN_REALTY` | Asset ownership |

# COMMAND ----------

# Write to Delta as bronze_home_credit
(
    df_home_credit
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.bronze_home_credit")
)

print(f"✅ Written to {CATALOG}.{SCHEMA}.bronze_home_credit")
print(f"   Rows: {spark.table(f'{CATALOG}.{SCHEMA}.bronze_home_credit').count():,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Ingest German Credit Dataset
# MAGIC
# MAGIC **Source:** UCI Machine Learning Repository — German Credit Data
# MAGIC
# MAGIC This dataset represents a **different population** from a different time period and geography.
# MAGIC We use it as our **drift detection batch** to simulate production data shift.
# MAGIC
# MAGIC | Attribute | Name | Description |
# MAGIC |-----------|------|-------------|
# MAGIC | A1 | checking_status | Status of existing checking account |
# MAGIC | A2 | duration | Duration in months |
# MAGIC | A3 | credit_history | Credit history |
# MAGIC | A4 | purpose | Purpose of the loan |
# MAGIC | A5 | credit_amount | Credit amount |
# MAGIC | A6 | savings_status | Savings account/bonds |
# MAGIC | A7 | employment | Present employment since |
# MAGIC | A8 | installment_rate | Installment rate (% of disposable income) |
# MAGIC | A9 | personal_status | Personal status and sex |
# MAGIC | A10 | other_parties | Other debtors / guarantors |
# MAGIC | A11 | residence_since | Present residence since |
# MAGIC | A12 | property_magnitude | Property |
# MAGIC | A13 | age | Age in years |
# MAGIC | A14 | other_payment_plans | Other installment plans |
# MAGIC | A15 | housing | Housing |
# MAGIC | A16 | existing_credits | Number of existing credits at this bank |
# MAGIC | A17 | job | Job |
# MAGIC | A18 | num_dependents | Number of people liable for maintenance |
# MAGIC | A19 | own_telephone | Telephone |
# MAGIC | A20 | foreign_worker | Foreign worker |
# MAGIC | A21 | class | Credit risk class (1 = Good, 2 = Bad) |

# COMMAND ----------

# German Credit column names (UCI format: space-separated, no header)
german_credit_columns = [
    "checking_status", "duration", "credit_history", "purpose", "credit_amount",
    "savings_status", "employment", "installment_rate", "personal_status",
    "other_parties", "residence_since", "property_magnitude", "age",
    "other_payment_plans", "housing", "existing_credits", "job",
    "num_dependents", "own_telephone", "foreign_worker", "class"
]

# Schema definition for German Credit
german_credit_schema = StructType([
    StructField("checking_status", StringType(), True),
    StructField("duration", IntegerType(), True),
    StructField("credit_history", StringType(), True),
    StructField("purpose", StringType(), True),
    StructField("credit_amount", IntegerType(), True),
    StructField("savings_status", StringType(), True),
    StructField("employment", StringType(), True),
    StructField("installment_rate", IntegerType(), True),
    StructField("personal_status", StringType(), True),
    StructField("other_parties", StringType(), True),
    StructField("residence_since", IntegerType(), True),
    StructField("property_magnitude", StringType(), True),
    StructField("age", IntegerType(), True),
    StructField("other_payment_plans", StringType(), True),
    StructField("housing", StringType(), True),
    StructField("existing_credits", IntegerType(), True),
    StructField("job", StringType(), True),
    StructField("num_dependents", IntegerType(), True),
    StructField("own_telephone", StringType(), True),
    StructField("foreign_worker", StringType(), True),
    StructField("class", IntegerType(), True),
])

# COMMAND ----------

# Load German Credit dataset
# This file is space-separated with no header
german_credit_paths = [
    "/Volumes/VigilCore/credit_risk/raw_data/german.data",
    "/FileStore/tables/german.data",
    "dbfs:/FileStore/tables/german.data",
]

df_german_credit = None
for path in german_credit_paths:
    try:
        df_german_credit = (
            spark.read
            .option("header", "false")
            .option("delimiter", " ")
            .schema(german_credit_schema)
            .csv(path)
        )
        print(f"✅ Loaded German Credit data from: {path}")
        break
    except Exception as e:
        print(f"⚠️  Path not found: {path}")
        continue

if df_german_credit is None:
    raise FileNotFoundError(
        "❌ German Credit dataset not found. Please upload german.data to one of:\n"
        "  - /Volumes/VigilCore/credit_risk/raw_data/\n"
        "  - /FileStore/tables/\n"
        "Use: Upload Data UI or dbutils.fs.cp()"
    )

# COMMAND ----------

# Validate German Credit
row_count_gc = df_german_credit.count()
col_count_gc = len(df_german_credit.columns)

print(f"📊 German Credit Dataset Stats:")
print(f"   Rows:    {row_count_gc:,}")
print(f"   Columns: {col_count_gc}")
print(f"   Class distribution (1=Good, 2=Bad):")

df_german_credit.groupBy("class").count().orderBy("class").show()

assert row_count_gc == 1000, f"Expected 1,000 rows, got {row_count_gc:,}"
print(f"✅ Row count validated: {row_count_gc:,} = 1,000")

# COMMAND ----------

# Write to Delta as bronze_german_credit
(
    df_german_credit
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.bronze_german_credit")
)

print(f"✅ Written to {CATALOG}.{SCHEMA}.bronze_german_credit")
print(f"   Rows: {spark.table(f'{CATALOG}.{SCHEMA}.bronze_german_credit').count():,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Bronze Layer Validation

# COMMAND ----------

# Final validation
print("=" * 60)
print("🟤 BRONZE LAYER INGESTION — COMPLETE")
print("=" * 60)

tables = {
    f"{CATALOG}.{SCHEMA}.bronze_home_credit": "> 10,000",
    f"{CATALOG}.{SCHEMA}.bronze_german_credit": "= 1,000"
}

for table_name, expected in tables.items():
    count = spark.table(table_name).count()
    cols = len(spark.table(table_name).columns)
    print(f"\n📋 {table_name}")
    print(f"   Rows:    {count:,} (expected {expected})")
    print(f"   Columns: {cols}")

# Verify both tables exist and are queryable
hc_final = spark.table(f"{CATALOG}.{SCHEMA}.bronze_home_credit").count()
gc_final = spark.table(f"{CATALOG}.{SCHEMA}.bronze_german_credit").count()
assert hc_final > 10000
assert gc_final == 1000

print(f"\n✅ All assertions passed. Bronze layer ready for Silver processing.")

log_stage_complete(
    STAGE_NAME, STAGE_NUM, _stage_started_at,
    rows=hc_final + gc_final,
    details={"home_credit_rows": hc_final, "german_credit_rows": gc_final}
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary
# MAGIC
# MAGIC | Table | Rows | Columns | Status |
# MAGIC |-------|------|---------|--------|
# MAGIC | `bronze_home_credit` | ~307,511 | 122 | ✅ Ingested |
# MAGIC | `bronze_german_credit` | 1,000 | 21 | ✅ Ingested |
# MAGIC
# MAGIC **Next step:** `02_silver_feature_engineering.py` — clean, impute, encode, and engineer features.

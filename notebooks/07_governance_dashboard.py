# Databricks notebook source
# MAGIC %md
# MAGIC # 🏛️ VigilCore — Notebook 07: Governance & Dashboard
# MAGIC
# MAGIC ## Purpose
# MAGIC Register all VigilCore outputs in **Unity Catalog**, document full **data lineage**,
# MAGIC and create a **SQL Dashboard** for monitoring drift trends and LLM evaluation quality.
# MAGIC
# MAGIC ### Governance Architecture
# MAGIC ```
# MAGIC Unity Catalog: VigilCore
# MAGIC └── Schema: credit_risk
# MAGIC     ├── bronze_home_credit        (Raw: 307K loan applications)
# MAGIC     ├── bronze_german_credit      (Raw: 1K credit records)
# MAGIC     ├── silver_home_credit        (Engineered: cleaned + 6 features)
# MAGIC     ├── silver_german_credit      (Mapped: German → Home Credit schema)
# MAGIC     ├── gold_credit_scores        (Predictions + SHAP explanations)
# MAGIC     ├── feature_importance        (SHAP importance ranking)
# MAGIC     ├── drift_metrics             (PSI + impact-weighted drift scores)
# MAGIC     ├── retraining_triggers       (Drift trigger events)
# MAGIC     ├── model_comparison          (Champion vs Challenger metrics)
# MAGIC     └── llm_eval_scores           (4-signal evaluation results)
# MAGIC ```
# MAGIC
# MAGIC **Authors:** Team VigilCore — HackBricks 2026

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Setup

# COMMAND ----------

import json
import uuid
import pyspark.sql.functions as F
from datetime import datetime

# Configuration
CATALOG = "VigilCore"
SCHEMA = "credit_risk"

spark.sql(f"USE CATALOG {CATALOG}")
spark.sql(f"USE SCHEMA {SCHEMA}")

print(f"✅ Using {CATALOG}.{SCHEMA}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Pipeline Run Logging

# COMMAND ----------

# Ensure pipeline_run_log table exists (creates it if this is the first run without the job)
spark.sql(f"""
CREATE TABLE IF NOT EXISTS {CATALOG}.{SCHEMA}.pipeline_run_log (
    run_id        STRING,
    stage         STRING,
    stage_num     INT,
    status        STRING,
    started_at    TIMESTAMP,
    finished_at   TIMESTAMP,
    duration_secs DOUBLE,
    rows_processed LONG,
    details       STRING
) USING DELTA
""")
print("✅ pipeline_run_log table ready")

try:
    PIPELINE_RUN_ID = dbutils.widgets.get("pipeline_run_id") or str(uuid.uuid4())[:8]
except Exception:
    PIPELINE_RUN_ID = str(uuid.uuid4())[:8]
STAGE_NAME = "governance"
STAGE_NUM = 7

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
# MAGIC ## 2. Verify All Tables Exist in Unity Catalog

# COMMAND ----------

# Expected tables from all notebooks
expected_tables = [
    "bronze_home_credit",
    "bronze_german_credit",
    "silver_home_credit",
    "silver_german_credit",
    "gold_credit_scores",
    "feature_importance",
    "drift_metrics",
    "retraining_triggers",
    "model_comparison",
    "llm_eval_scores",
]

print("=" * 70)
print("🏛️ UNITY CATALOG — TABLE REGISTRY")
print("=" * 70)
print(f"\n{'Table':<30} {'Rows':>10} {'Columns':>8} {'Status':<8}")
print("-" * 60)

all_tables_present = True
table_stats = {}

for table_name in expected_tables:
    full_name = f"{CATALOG}.{SCHEMA}.{table_name}"
    try:
        df = spark.table(full_name)
        count = df.count()
        cols = len(df.columns)
        table_stats[table_name] = {"rows": count, "columns": cols}
        print(f"✅ {table_name:<28} {count:>10,} {cols:>8}   OK")
    except Exception as e:
        all_tables_present = False
        table_stats[table_name] = {"rows": 0, "columns": 0}
        print(f"❌ {table_name:<28} {'N/A':>10} {'N/A':>8}   MISSING")

print(f"\n{'='*70}")
if all_tables_present:
    print("✅ All tables registered in Unity Catalog")
else:
    print("⚠️  Some tables are missing — run preceding notebooks first")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Add Table Descriptions & Tags
# MAGIC
# MAGIC Unity Catalog supports table-level and column-level descriptions for governance.

# COMMAND ----------

# Table descriptions for governance documentation
table_descriptions = {
    "bronze_home_credit": "Raw Home Credit Default Risk dataset. 307K loan applications with 122 features. Source: Kaggle.",
    "bronze_german_credit": "Raw German Credit dataset. 1K credit records from UCI ML Repository. Used as drift detection batch.",
    "silver_home_credit": "Cleaned and engineered Home Credit data. Includes 6 engineered features, null imputation, categorical encoding.",
    "silver_german_credit": "German Credit mapped to Home Credit schema. Column mapping enables cross-dataset PSI computation.",
    "gold_credit_scores": "XGBoost predictions with per-row SHAP explanations. Includes prediction probability and top-3 contributing features.",
    "feature_importance": "SHAP feature importance ranking from Champion model. Used for impact-weighted PSI in drift detection.",
    "drift_metrics": "Per-feature PSI values, SHAP importance weights, and drift verdicts. Computed between Home Credit and German Credit.",
    "retraining_triggers": "Audit log of retraining trigger events. Records which features drifted and the trigger reason.",
    "model_comparison": "Champion vs Challenger comparison results. Per-metric gate results (AUC, Precision, Recall) with promotion verdict.",
    "llm_eval_scores": "4-signal LLM evaluation results. Factual Grounding, Regulation Validity, Logical Coherence, Completeness scores per explanation.",
}

for table_name, description in table_descriptions.items():
    try:
        spark.sql(f"COMMENT ON TABLE {CATALOG}.{SCHEMA}.{table_name} IS '{description}'")
        print(f"✅ Description set: {table_name}")
    except Exception as e:
        print(f"⚠️  Could not set description for {table_name}: {str(e)[:50]}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Data Lineage Documentation
# MAGIC
# MAGIC Full lineage of data flow through the VigilCore pipeline.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Complete Data Lineage
# MAGIC
# MAGIC ```
# MAGIC ┌─────────────────────────────────────────────────────────────────┐
# MAGIC │                     📥 DATA SOURCES                           │
# MAGIC ├─────────────────────────────────────────────────────────────────┤
# MAGIC │ application_train.csv (Kaggle)    german.data (UCI)            │
# MAGIC │ 307,511 rows × 122 cols           1,000 rows × 21 cols        │
# MAGIC └──────────────┬──────────────────────────────┬──────────────────┘
# MAGIC                │ Notebook 01                   │ Notebook 01
# MAGIC                ▼                               ▼
# MAGIC ┌──────────────────────┐         ┌──────────────────────────┐
# MAGIC │  bronze_home_credit  │         │  bronze_german_credit    │
# MAGIC │  (Raw Delta)         │         │  (Raw Delta)             │
# MAGIC └──────────┬───────────┘         └──────────┬───────────────┘
# MAGIC            │ Notebook 02                     │ Notebook 02
# MAGIC            │ • Null imputation               │ • Column mapping
# MAGIC            │ • DAYS_EMPLOYED anomaly          │ • Ordinal encoding
# MAGIC            │ • 6 engineered features          │ • Derived ratios
# MAGIC            │ • Categorical encoding           │
# MAGIC            ▼                                  ▼
# MAGIC ┌──────────────────────┐         ┌──────────────────────────┐
# MAGIC │  silver_home_credit  │         │  silver_german_credit    │
# MAGIC │  (Engineered Delta)  │         │  (Mapped Delta)          │
# MAGIC └──────────┬───────────┘         └──────────┬───────────────┘
# MAGIC            │                                  │
# MAGIC            │ Notebook 03                      │ Notebook 04
# MAGIC            │ • 80/20 stratified split         │ • PSI computation
# MAGIC            │ • XGBoost training               │ • Impact weighting
# MAGIC            │ • SHAP analysis                  │
# MAGIC            ▼                                  ▼
# MAGIC ┌──────────────────────┐  ┌───────────────────────┐  ┌──────────────┐
# MAGIC │ gold_credit_scores   │  │  feature_importance   │  │ drift_metrics│
# MAGIC │ (Predictions+SHAP)   │  │  (SHAP ranking)       │  │ (PSI values) │
# MAGIC └──────────┬───────────┘  └───────────┬───────────┘  └──────┬───────┘
# MAGIC            │                           │                      │
# MAGIC            │ Notebook 05               │ Notebook 04          │ Notebook 05
# MAGIC            │                           │                      │
# MAGIC            ▼                           ▼                      ▼
# MAGIC ┌──────────────────────┐  ┌────────────────────────────────────────┐
# MAGIC │ model_comparison     │  │  retraining_triggers                   │
# MAGIC │ (Champion/Challenger)│  │  (Drift trigger audit log)             │
# MAGIC └─────────────────────┘  └────────────────────────────────────────┘
# MAGIC            │
# MAGIC            │ Notebook 06
# MAGIC            ▼
# MAGIC ┌──────────────────────┐
# MAGIC │  llm_eval_scores     │
# MAGIC │  (4-signal eval)     │
# MAGIC └──────────────────────┘
# MAGIC ```

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. SQL Dashboard Views
# MAGIC
# MAGIC Create SQL views optimized for the Databricks SQL Dashboard.

# COMMAND ----------

# View 1: Drift Summary Dashboard
spark.sql(f"""
CREATE OR REPLACE VIEW {CATALOG}.{SCHEMA}.v_drift_summary AS
SELECT
    feature_name,
    psi_value,
    shap_importance,
    weighted_psi,
    threshold,
    verdict,
    CASE
        WHEN verdict = 'SIGNIFICANT_DRIFT' THEN '🔴'
        WHEN verdict = 'MODERATE_DRIFT' THEN '🟡'
        ELSE '🟢'
    END AS status_icon,
    batch_id,
    timestamp
FROM {CATALOG}.{SCHEMA}.drift_metrics
ORDER BY weighted_psi DESC
""")
print("✅ View created: v_drift_summary")

# COMMAND ----------

# View 2: Model Performance Comparison
spark.sql(f"""
CREATE OR REPLACE VIEW {CATALOG}.{SCHEMA}.v_model_performance AS
SELECT
    comparison_id,
    metric_name,
    champion_value,
    challenger_value,
    challenger_value - champion_value AS improvement,
    CASE WHEN gate_passed THEN '✅' ELSE '❌' END AS gate_result,
    verdict,
    timestamp
FROM {CATALOG}.{SCHEMA}.model_comparison
ORDER BY timestamp DESC, metric_name
""")
print("✅ View created: v_model_performance")

# COMMAND ----------

# View 3: LLM Quality Dashboard
spark.sql(f"""
CREATE OR REPLACE VIEW {CATALOG}.{SCHEMA}.v_llm_quality AS
SELECT
    eval_id,
    sk_id_curr,
    factual_grounding_score,
    regulation_validity_score,
    logical_coherence_score,
    completeness_score,
    composite_score,
    quality_label,
    CASE
        WHEN quality_label = 'HIGH' THEN '🟢'
        WHEN quality_label = 'MEDIUM' THEN '🟡'
        WHEN quality_label = 'LOW' THEN '🟠'
        ELSE '🔴'
    END AS quality_icon,
    hallucination_injected,
    hallucination_type,
    timestamp
FROM {CATALOG}.{SCHEMA}.llm_eval_scores
ORDER BY composite_score DESC
""")
print("✅ View created: v_llm_quality")

# COMMAND ----------

# View 4: Overall System Health
spark.sql(f"""
CREATE OR REPLACE VIEW {CATALOG}.{SCHEMA}.v_system_health AS
SELECT
    'drift_detection' AS component,
    (SELECT COUNT(*) FROM {CATALOG}.{SCHEMA}.drift_metrics WHERE verdict = 'SIGNIFICANT_DRIFT') AS critical_count,
    (SELECT COUNT(*) FROM {CATALOG}.{SCHEMA}.drift_metrics) AS total_count,
    (SELECT MAX(timestamp) FROM {CATALOG}.{SCHEMA}.drift_metrics) AS last_updated

UNION ALL

SELECT
    'model_quality' AS component,
    (SELECT COUNT(*) FROM {CATALOG}.{SCHEMA}.model_comparison WHERE verdict = 'REJECTED') AS critical_count,
    (SELECT COUNT(*) FROM {CATALOG}.{SCHEMA}.model_comparison) AS total_count,
    (SELECT MAX(timestamp) FROM {CATALOG}.{SCHEMA}.model_comparison) AS last_updated

UNION ALL

SELECT
    'llm_quality' AS component,
    (SELECT COUNT(*) FROM {CATALOG}.{SCHEMA}.llm_eval_scores WHERE quality_label IN ('LOW', 'CRITICAL')) AS critical_count,
    (SELECT COUNT(*) FROM {CATALOG}.{SCHEMA}.llm_eval_scores) AS total_count,
    (SELECT MAX(timestamp) FROM {CATALOG}.{SCHEMA}.llm_eval_scores) AS last_updated
""")
print("✅ View created: v_system_health")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Dashboard Query Templates
# MAGIC
# MAGIC These SQL queries can be directly used in Databricks SQL Dashboard widgets.

# COMMAND ----------

# MAGIC %sql
# MAGIC -- QUERY 1: Drift Monitor
# MAGIC -- Use as a Bar Chart widget in SQL Dashboard
# MAGIC SELECT feature_name, psi_value, weighted_psi, verdict, status_icon
# MAGIC FROM VigilCore.credit_risk.v_drift_summary
# MAGIC ORDER BY psi_value DESC

# COMMAND ----------

# MAGIC %sql
# MAGIC -- QUERY 2: Model Comparison
# MAGIC -- Use as a Table widget in SQL Dashboard
# MAGIC SELECT metric_name, champion_value, challenger_value,
# MAGIC        ROUND(improvement, 4) as improvement, gate_result, verdict
# MAGIC FROM VigilCore.credit_risk.v_model_performance

# COMMAND ----------

# MAGIC %sql
# MAGIC -- QUERY 3: LLM Quality Distribution
# MAGIC -- Use as a Pie Chart widget in SQL Dashboard
# MAGIC SELECT quality_label, COUNT(*) as count
# MAGIC FROM VigilCore.credit_risk.v_llm_quality
# MAGIC GROUP BY quality_label
# MAGIC ORDER BY count DESC

# COMMAND ----------

# MAGIC %sql
# MAGIC -- QUERY 4: Per-Signal Average Scores
# MAGIC -- Use as a Bar Chart widget
# MAGIC SELECT
# MAGIC     'Factual Grounding' AS signal, ROUND(AVG(factual_grounding_score), 2) AS avg_score FROM VigilCore.credit_risk.llm_eval_scores
# MAGIC UNION ALL
# MAGIC SELECT 'Regulation Validity', ROUND(AVG(regulation_validity_score), 2) FROM VigilCore.credit_risk.llm_eval_scores
# MAGIC UNION ALL
# MAGIC SELECT 'Logical Coherence', ROUND(AVG(logical_coherence_score), 2) FROM VigilCore.credit_risk.llm_eval_scores
# MAGIC UNION ALL
# MAGIC SELECT 'Completeness', ROUND(AVG(completeness_score), 2) FROM VigilCore.credit_risk.llm_eval_scores

# COMMAND ----------

# MAGIC %sql
# MAGIC -- QUERY 5: System Health Overview
# MAGIC -- Use as a Counter/KPI widget
# MAGIC SELECT component, critical_count, total_count,
# MAGIC        ROUND(critical_count * 100.0 / total_count, 1) AS critical_pct,
# MAGIC        last_updated
# MAGIC FROM VigilCore.credit_risk.v_system_health

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. MLflow Model Registry Summary

# COMMAND ----------

import mlflow
from mlflow.tracking import MlflowClient

mlflow.set_registry_uri("databricks")
client = MlflowClient(registry_uri="databricks")
WS_MODEL_NAME = "VigilCore_credit_risk"

print("=" * 60)
print("🏛️ MLflow MODEL REGISTRY — SUMMARY")
print("=" * 60)

try:
    model_versions = client.search_model_versions(f"name='{WS_MODEL_NAME}'")
    print(f"\n📋 Model: {WS_MODEL_NAME}")
    print(f"   Total versions: {len(model_versions)}")

    print(f"\n{'Version':<10} {'Stage':<12} {'Aliases':<20} {'Created':<25}")
    print("-" * 70)

    for mv in sorted(model_versions, key=lambda x: int(x.version)):
        aliases = ", ".join(mv.aliases) if mv.aliases else "-"
        print(f"v{mv.version:<9} {mv.current_stage:<12} {aliases:<20} {mv.creation_timestamp}")

except Exception as e:
    print(f"⚠️  Could not query model registry: {str(e)[:80]}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Generate Governance Report

# COMMAND ----------

# Pipeline statistics report
print("=" * 70)
print("🏛️ VigilCore — GOVERNANCE REPORT")
print("=" * 70)

print(f"\n📅 Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"📍 Catalog: {CATALOG}")
print(f"📍 Schema: {SCHEMA}")

print(f"\n{'─'*70}")
print(f"📊 DATA ASSETS")
print(f"{'─'*70}")
total_rows = 0
for table_name, stats in table_stats.items():
    total_rows += stats["rows"]
    layer = "🟤 Bronze" if "bronze" in table_name else "🪙 Silver" if "silver" in table_name else "🥇 Gold" if "gold" in table_name else "📊 Analytics"
    print(f"   {layer} {table_name}: {stats['rows']:>10,} rows × {stats['columns']:>3} cols")
print(f"   {'─'*50}")
print(f"   Total records across all tables: {total_rows:,}")

print(f"\n{'─'*70}")
print(f"📊 MODEL GOVERNANCE")
print(f"{'─'*70}")
print(f"   Model: {WS_MODEL_NAME}")
print(f"   Registry: MLflow Model Registry (Unity Catalog integrated)")
print(f"   Promotion: Triple-gate (AUC + Precision + Recall)")
print(f"   Drift monitoring: PSI with impact-weighted threshold (0.25)")

print(f"\n{'─'*70}")
print(f"📊 LLM GOVERNANCE")
print(f"{'─'*70}")
try:
    llm_stats = spark.sql(f"""
        SELECT
            COUNT(*) as total_evals,
            ROUND(AVG(composite_score), 4) as avg_composite,
            SUM(CASE WHEN quality_label IN ('LOW', 'CRITICAL') THEN 1 ELSE 0 END) as quality_alerts
        FROM {CATALOG}.{SCHEMA}.llm_eval_scores
    """).collect()[0]
    print(f"   Total evaluations: {llm_stats['total_evals']}")
    print(f"   Average composite score: {llm_stats['avg_composite']}")
    print(f"   Quality alerts (LOW/CRITICAL): {llm_stats['quality_alerts']}")
except Exception:
    print("   ⚠️ LLM eval scores not available yet")

print(f"\n{'─'*70}")
print(f"📊 VIEWS CREATED FOR SQL DASHBOARD")
print(f"{'─'*70}")
views = ["v_drift_summary", "v_model_performance", "v_llm_quality", "v_system_health"]
for view in views:
    print(f"   ✅ {CATALOG}.{SCHEMA}.{view}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## View 5: Pipeline Progress (Live Dashboard Widget 1)

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE VIEW {CATALOG}.{SCHEMA}.v_pipeline_progress AS
WITH latest_run AS (
    SELECT run_id
    FROM {CATALOG}.{SCHEMA}.pipeline_run_log
    ORDER BY started_at DESC
    LIMIT 1
),
stage_latest AS (
    -- For each stage, take the most recent status row (COMPLETE beats STARTED)
    SELECT
        l.run_id, l.stage, l.stage_num, l.status,
        l.started_at, l.finished_at, l.duration_secs,
        l.rows_processed, l.details,
        ROW_NUMBER() OVER (PARTITION BY l.stage ORDER BY l.started_at DESC) AS rn
    FROM {CATALOG}.{SCHEMA}.pipeline_run_log l
    JOIN latest_run r ON l.run_id = r.run_id
)
SELECT
    stage_num,
    stage,
    status,
    CASE status
        WHEN 'COMPLETE' THEN '✅'
        WHEN 'STARTED'  THEN '⏳'
        WHEN 'FAILED'   THEN '❌'
        ELSE '⬜'
    END AS icon,
    started_at,
    ROUND(duration_secs, 1)  AS duration_secs,
    rows_processed,
    details,
    run_id
FROM stage_latest
WHERE rn = 1
ORDER BY stage_num
""")
print("✅ View created: v_pipeline_progress")

print(f"\n{'='*70}")
print(f"✅ GOVERNANCE SETUP COMPLETE")
print(f"{'='*70}")

_tables_registered = sum(1 for s in table_stats.values() if s["rows"] > 0)
log_stage_complete(
    STAGE_NAME, STAGE_NUM, _stage_started_at,
    rows=_tables_registered,
    details={
        "tables_registered": _tables_registered,
        "views_created": 5,
        "descriptions_set": len(table_descriptions),
    }
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Databricks SQL Dashboard Instructions
# MAGIC
# MAGIC ### Creating the Dashboard
# MAGIC
# MAGIC 1. Navigate to **SQL > Dashboards > Create Dashboard**
# MAGIC 2. Add the following widgets using the queries above:
# MAGIC
# MAGIC | Widget | Query | Visualization Type |
# MAGIC |--------|-------|-------------------|
# MAGIC | Drift Monitor | Query 1 (v_drift_summary) | Horizontal Bar Chart |
# MAGIC | Model Comparison | Query 2 (v_model_performance) | Table |
# MAGIC | LLM Quality Dist | Query 3 (v_llm_quality count) | Pie Chart |
# MAGIC | Signal Scores | Query 4 (per-signal avg) | Bar Chart |
# MAGIC | System Health | Query 5 (v_system_health) | Counter/KPI |
# MAGIC
# MAGIC ### Dashboard Layout
# MAGIC ```
# MAGIC ┌──────────────────┬──────────────────┬──────────────┐
# MAGIC │ System Health     │ Drift Monitor    │ LLM Quality  │
# MAGIC │ (3 KPI cards)     │ (Bar chart)      │ (Pie chart)  │
# MAGIC ├──────────────────┴──────────────────┴──────────────┤
# MAGIC │ Model Comparison Table                              │
# MAGIC ├──────────────────────────────────────────────────────┤
# MAGIC │ Signal Scores (Bar chart)                            │
# MAGIC └──────────────────────────────────────────────────────┘
# MAGIC ```

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary
# MAGIC
# MAGIC | Component | Status |
# MAGIC |-----------|--------|
# MAGIC | All tables registered in Unity Catalog | ✅ |
# MAGIC | Table descriptions set | ✅ |
# MAGIC | Data lineage documented | ✅ |
# MAGIC | 4 SQL views created for dashboard | ✅ |
# MAGIC | 5 dashboard query templates provided | ✅ |
# MAGIC | MLflow Model Registry summary | ✅ |
# MAGIC | Governance report generated | ✅ |
# MAGIC
# MAGIC ### Technologies Used
# MAGIC - **Delta Lake:** Medallion architecture (Bronze → Silver → Gold)
# MAGIC - **MLflow:** Experiment tracking, Model Registry, `mlflow.evaluate()`
# MAGIC - **Unity Catalog:** Table governance, lineage, access control
# MAGIC - **Databricks SQL:** Dashboard views and query templates
# MAGIC - **XGBoost:** Credit risk classification
# MAGIC - **SHAP:** Feature importance and per-prediction explainability
# MAGIC
# MAGIC ---
# MAGIC
# MAGIC ## 🏁 VigilCore Pipeline — COMPLETE
# MAGIC
# MAGIC All 7 notebooks have been executed. The complete monitoring and governance
# MAGIC pipeline is operational:
# MAGIC
# MAGIC 1. ✅ **Bronze Ingestion** — Raw data loaded
# MAGIC 2. ✅ **Silver Engineering** — Features cleaned and engineered
# MAGIC 3. ✅ **Gold Champion** — Model trained and registered
# MAGIC 4. ✅ **Drift Detection** — PSI computed with impact weighting
# MAGIC 5. ✅ **Champion/Challenger** — Retraining with triple-gate promotion
# MAGIC 6. ✅ **LLM Evaluation** — 4-signal composite scoring
# MAGIC 7. ✅ **Governance** — Unity Catalog + SQL Dashboard

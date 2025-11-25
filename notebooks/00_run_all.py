# Databricks notebook source
# MAGIC %md
# MAGIC # 🚀 VigilCore — Master Pipeline Runner
# MAGIC
# MAGIC ## Single-Command Execution
# MAGIC Run this notebook to execute the **complete VigilCore pipeline** end-to-end.
# MAGIC
# MAGIC ### Pipeline Order
# MAGIC ```
# MAGIC 01 Bronze Ingestion → 02 Silver Engineering → 03 Gold Champion → 04 Drift Detection
# MAGIC     → 05 Champion/Challenger → 06 LLM Evaluation → 07 Governance & Dashboard
# MAGIC ```
# MAGIC
# MAGIC ### Pre-requisites
# MAGIC 1. Upload `application_train.csv` to `/FileStore/tables/` or a Unity Catalog volume
# MAGIC 2. Upload `german.data` to `/FileStore/tables/` or a Unity Catalog volume
# MAGIC 3. Upload `rbi_regulations.json` to `/FileStore/tables/` or a Unity Catalog volume
# MAGIC 4. Cluster with ML Runtime (for XGBoost, SHAP, MLflow)
# MAGIC
# MAGIC **Authors:** Team VigilCore — HackBricks 2026

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configuration
# MAGIC Set `RUN_MODE` to control execution:
# MAGIC - `"full"` — Run all 7 notebooks (first-time setup)
# MAGIC - `"from_drift"` — Skip data prep, start from drift detection (notebooks 04-07)
# MAGIC - `"llm_only"` — Run only LLM evaluation + governance (notebooks 06-07)

# COMMAND ----------

# Configuration
RUN_MODE = "full"  # Options: "full", "from_drift", "llm_only"
TIMEOUT_SECONDS = 1800  # 30 minutes max per notebook

# Notebook execution order
notebooks = {
    "full": [
        "01_bronze_ingestion",
        "02_silver_feature_engineering",
        "03_gold_champion_model",
        "04_drift_detection",
        "05_retraining_challenger",
        "06_llm_eval_pipeline",
        "07_governance_dashboard",
    ],
    "from_drift": [
        "04_drift_detection",
        "05_retraining_challenger",
        "06_llm_eval_pipeline",
        "07_governance_dashboard",
    ],
    "llm_only": [
        "06_llm_eval_pipeline",
        "07_governance_dashboard",
    ],
}

selected_notebooks = notebooks[RUN_MODE]
print(f"🚀 VigilCore Pipeline — Mode: {RUN_MODE}")
print(f"   Notebooks to run: {len(selected_notebooks)}")
for i, nb in enumerate(selected_notebooks, 1):
    print(f"   {i}. {nb}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Execute Pipeline

# COMMAND ----------

import time

# Get the current notebook's directory for relative paths
notebook_dir = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
base_dir = "/".join(notebook_dir.split("/")[:-1])

results = {}
total_start = time.time()

print("=" * 70)
print("🚀 STARTING VigilCore PIPELINE")
print("=" * 70)

for i, notebook_name in enumerate(selected_notebooks, 1):
    notebook_path = f"{base_dir}/{notebook_name}"
    
    print(f"\n{'─'*70}")
    print(f"📓 [{i}/{len(selected_notebooks)}] Running: {notebook_name}")
    print(f"   Path: {notebook_path}")
    print(f"{'─'*70}")
    
    start_time = time.time()
    
    try:
        result = dbutils.notebook.run(
            notebook_path,
            timeout_seconds=TIMEOUT_SECONDS
        )
        elapsed = time.time() - start_time
        results[notebook_name] = {
            "status": "✅ SUCCESS",
            "elapsed": elapsed,
            "result": result
        }
        print(f"   ✅ Completed in {elapsed:.1f}s")
        
    except Exception as e:
        elapsed = time.time() - start_time
        error_msg = str(e)[:200]
        results[notebook_name] = {
            "status": "❌ FAILED",
            "elapsed": elapsed,
            "error": error_msg
        }
        print(f"   ❌ FAILED after {elapsed:.1f}s: {error_msg}")
        
        # Ask whether to continue on failure
        print(f"\n⚠️  Notebook {notebook_name} failed. Continuing with remaining notebooks...")
        # In demo mode, don't stop — try remaining notebooks

total_elapsed = time.time() - total_start

# COMMAND ----------

# MAGIC %md
# MAGIC ## Pipeline Summary

# COMMAND ----------

# Final report
print("=" * 70)
print("🏁 VigilCore PIPELINE — COMPLETE")
print("=" * 70)
print(f"\n⏱️  Total execution time: {total_elapsed:.1f}s ({total_elapsed/60:.1f} min)")
print(f"📋 Mode: {RUN_MODE}")

print(f"\n{'Notebook':<35} {'Status':<15} {'Time':>8}")
print("-" * 60)

success_count = 0
fail_count = 0

for notebook_name, info in results.items():
    status = info["status"]
    elapsed = info["elapsed"]
    print(f"  {notebook_name:<33} {status:<15} {elapsed:>7.1f}s")
    if "SUCCESS" in status:
        success_count += 1
    else:
        fail_count += 1

print(f"\n📊 Results: {success_count} succeeded, {fail_count} failed out of {len(results)} notebooks")

if fail_count == 0:
    print("\n🎉 ALL NOTEBOOKS COMPLETED SUCCESSFULLY!")
    print("   → Delta tables populated")
    print("   → MLflow experiments logged")
    print("   → Model Registry updated")
    print("   → LLM evaluation ready")
    print("   → Governance views created")
else:
    print(f"\n⚠️  {fail_count} notebook(s) failed. Check errors above.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Quick Verification Query

# COMMAND ----------

# Quick check that key tables exist
verification_tables = [
    "VigilCore.credit_risk.bronze_home_credit",
    "VigilCore.credit_risk.silver_home_credit",
    "VigilCore.credit_risk.gold_credit_scores",
    "VigilCore.credit_risk.drift_metrics",
    "VigilCore.credit_risk.model_comparison",
    "VigilCore.credit_risk.llm_eval_scores",
]

print("\n📋 Table Verification:")
for table in verification_tables:
    try:
        count = spark.table(table).count()
        print(f"  ✅ {table}: {count:,} rows")
    except Exception:
        print(f"  ❌ {table}: NOT FOUND")

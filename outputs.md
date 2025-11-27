# VigilCore — Runtime Outputs
**Run Date:** 2026-04-11  
**Catalog:** `VigilCore.credit_risk`  
**Team:** VigilCore — HackBricks 2026

---

## Notebook 01: Bronze Ingestion

```
✅ Using catalog: VigilCore, schema: credit_risk

✅ Loaded Home Credit data from: /Volumes/VigilCore/credit_risk/raw_data/application_train.csv

📊 Home Credit Dataset Stats:
   Rows:    307,511
   Columns: 122
   Target distribution:
+------+------+
|TARGET| count|
+------+------+
|     0|282686|
|     1| 24825|
+------+------+

✅ Row count validated: 307,511
✅ Written to VigilCore.credit_risk.bronze_home_credit
   Rows: 307,511

✅ Loaded German Credit data from: /Volumes/VigilCore/credit_risk/raw_data/german.data

📊 German Credit Dataset Stats:
   Rows:    1,000
   Columns: 21
   Class distribution (1=Good, 2=Bad):
+-----+-----+
|class|count|
+-----+-----+
|    1|  700|
|    2|  300|
+-----+-----+

✅ Row count validated: 1,000
✅ Written to VigilCore.credit_risk.bronze_german_credit
   Rows: 1,000

============================================================
🟤 BRONZE LAYER INGESTION — COMPLETE
============================================================

📋 VigilCore.credit_risk.bronze_home_credit
   Rows:    307,511 (expected > 10,000)
   Columns: 122

📋 VigilCore.credit_risk.bronze_german_credit
   Rows:    1,000 (expected = 1,000)
   Columns: 21

✅ All assertions passed. Bronze layer ready for Silver processing.
```

---

## Notebook 02: Silver Feature Engineering

> No cell outputs captured in HTML export (notebook ran successfully — silver tables confirmed present in NB07 registry).

**Tables produced (confirmed in NB07):**
- `silver_home_credit`: 307,511 rows × 129 cols
- `silver_german_credit`: 1,000 rows × 11 cols

---

## Notebook 03: Gold Champion Model

```
✅ xgboost + shap installed

⏳ importing matplotlib...   ✅ matplotlib (0.0s)
⏳ importing mlflow...       ✅ mlflow (0.0s)
⏳ importing xgboost...      ✅ xgboost (0.0s)
⏳ importing numpy/pandas... ✅ numpy/pandas (0.0s)
⏳ importing shap...         ✅ shap (0.0s)
                             ✅ sklearn (0.0s)
⏳ importing pyspark...      ✅ pyspark (0.0s)
⏳ running spark.sql USE CATALOG... ✅ USE CATALOG (0.6s)
⏳ running spark.sql USE SCHEMA...  ✅ USE SCHEMA (0.9s)
⏳ setting mlflow registry...       ✅ mlflow registry set (1.0s)

✅ MLflow experiment: /Shared/VigilCore/credit_risk_champion
✅ MLflow registry: databricks-uc
✅ Model registry target: VigilCore.credit_risk.VigilCore_credit_risk

📊 Silver Home Credit: 129 columns loaded
📊 Slimmed to 113 columns (dropped 16 string cols)
⏳ transferring silver table to driver...
✅ toPandas complete: 307,511 rows × 113 columns (6.1s)
📊 Feature count: 111
📊 Target distribution:
   0    0.919271
   1    0.080729
✅ Feature matrix: (307511, 111)
✅ Target vector: (307511,)
✅ Default rate: 0.0807 (8.1%)

📊 Train set: 246,008 rows (8.1% default)
📊 Test set:   61,503 rows (8.1% default)

📊 scale_pos_weight: 11.37

[MLflow autologging warnings — non-fatal]
2026/04/11 17:09:44 WARNING mlflow.utils.autologging_utils: You are using an unsupported version of xgboost...
2026/04/11 17:10:28 INFO mlflow.store.artifact.artifact_repo: The progress bar can be disabled...
2026/04/11 17:11:06 WARNING mlflow.utils.autologging_utils: MLflow autologging encountered a warning: integer column(s) cannot represent missing values...

📊 Champion Model Performance:
   AUC-ROC:   0.7593
   Precision: 0.1781
   Recall:    0.6338
   F1 Score:  0.2781

🔍 Computing SHAP values (this may take a moment)...
✅ SHAP values computed successfully

📊 Top 15 Features by SHAP Importance:
          feature  mean_abs_shap
      EXT_SOURCE_3         0.3734
      EXT_SOURCE_2         0.2891
      EXT_SOURCE_1         0.1203
   AMT_GOODS_PRICE         0.0924
    EMPLOYMENT_YEARS        0.0866
       AMT_CREDIT          0.0858
      DAYS_ID_PUBLISH       0.0812
         AGE_YEARS          0.0607
   CREDIT_INCOME_RATIO      0.0275
       CREDIT_TERM          0.1933
   INCOME_PER_FAMILY        0.0373
         ...

✅ Champion training complete. Run ID: abb83f9270174877b89834b869de8ec0

✅ Champion model loaded from run: abb83f9270174877b89834b869de8ec0
📋 Model URI: runs:/abb83f9270174877b89834b869de8ec0/model
✅ Run ID saved to VigilCore.credit_risk.pipeline_config

🔍 Computing SHAP values for gold table (sample)...
✅ Gold DataFrame built: 307,511 rows

✅ Written to VigilCore.credit_risk.gold_credit_scores
   Rows: 307,511

📊 Sample Gold Predictions:
+----------+------+--------------------+-----------------+---------------+--------------------+
|SK_ID_CURR|TARGET|    prediction_proba|prediction_binary| shap_feature_1|        shap_value_1|
+----------+------+--------------------+-----------------+---------------+--------------------+
|    100002|     1|  0.9120485186576843|                1|   EXT_SOURCE_3|  0.8637971878051758|
|    100003|     0|  0.2872107923030853|                0|AMT_GOODS_PRICE|-0.44753289222717285|
|    100004|     0| 0.21846607327461243|                0|   EXT_SOURCE_3| -0.7299456596374512|
|    100006|     0| 0.30139750242233276|                0|    CREDIT_TERM| -0.5809532403945923|
|    100007|     0| 0.46414995193481445|                0|   EXT_SOURCE_2|  0.3858882784843445|
|    100008|     0|  0.2267308533191681|                0|   EXT_SOURCE_3| -0.6493645906448364|
|    100009|     0| 0.08557183295488358|                0|   EXT_SOURCE_1|  -0.633685827255249|
|    100010|     0|  0.1887761950492859|                0|   EXT_SOURCE_2| -0.6563342809677124|
|    100011|     0| 0.34944209456443787|                0|   EXT_SOURCE_3| -0.6306387782096863|
|    100012|     0| 0.12143534421920776|                0|   EXT_SOURCE_2| -0.9720943570137024|
+----------+------+--------------------+-----------------+---------------+--------------------+

✅ Feature importance saved to VigilCore.credit_risk.feature_importance
   Features: 111

============================================================
🥇 GOLD CHAMPION MODEL — COMPLETE
============================================================

📋 Model:
   Run ID: abb83f9270174877b89834b869de8ec0
   Model URI: runs:/abb83f9270174877b89834b869de8ec0/model
   Config Table: VigilCore.credit_risk.pipeline_config

📊 Performance Metrics:
   AUC-ROC:   0.7593
   Precision: 0.1781
   Recall:    0.6338
   F1 Score:  0.2781

📋 Delta Tables Created:
   gold_credit_scores: 307,511 rows
   feature_importance: 111 features

🏆 Top 5 Most Important Features:
   1. EXT_SOURCE_3:       0.3734
   2. EXT_SOURCE_2:       0.2891
   3. EXT_SOURCE_1:       0.1203
   4. AMT_GOODS_PRICE:    0.0924
   5. EMPLOYMENT_YEARS:   0.0866

✅ All assertions passed. Champion model ready for Drift Detection.
```

---

## Notebook 04: Drift Detection

```
✅ Reference (Home Credit): 307,511 rows
   cols: ['AMT_CREDIT', 'AGE_YEARS', 'CREDIT_TERM', 'EMPLOYMENT_YEARS', 'CREDIT_INCOME_RATIO', 'INCOME_PER_FAMILY']
✅ Incoming (German Credit): 1,000 rows
   cols: ['AMT_CREDIT', 'AGE_YEARS', 'CREDIT_TERM', 'EMPLOYMENT_YEARS', 'CHECKING_STATUS_ORD',
          'TARGET', 'INSTALLMENT_RATE', 'CNT_FAM_MEMBERS', 'CREDIT_INCOME_RATIO',
          'INCOME_PER_FAMILY', 'ANNUITY_INCOME_RATIO']
✅ SHAP importance loaded: 111 features
📊 Batch ID: 4f6771f1

🔍 German Credit non-null counts:
AMT_CREDIT              1000
AGE_YEARS               1000
CREDIT_TERM             1000
EMPLOYMENT_YEARS        1000
CHECKING_STATUS_ORD     1000
TARGET                  1000
INSTALLMENT_RATE        1000
CNT_FAM_MEMBERS         1000
CREDIT_INCOME_RATIO     1000
INCOME_PER_FAMILY       1000
ANNUITY_INCOME_RATIO    1000

🔍 German Credit sample (first 3 rows):
   AMT_CREDIT  AGE_YEARS  CREDIT_TERM  EMPLOYMENT_YEARS  ...  CREDIT_INCOME_RATIO  INCOME_PER_FAMILY  ANNUITY_INCOME_RATIO
0      1169.0       67.0          6.0              10.0  ...              0.29225         194.833333              1.948333
1      5951.0       22.0         48.0               2.5  ...              2.97550         123.979167              1.239792

✅ PSI functions defined

⚠️  Feature 'ANNUITY_INCOME_RATIO' not found in both datasets, skipping
✅ Monitoring 6 features for drift

======================================================================
Feature                    PSI     SHAP Imp   Weighted  Verdict
======================================================================

🔍 AMT_CREDIT:
   Reference: 307,511 values, range [45000.00, 4050000.00], 5603 unique
   Incoming:    1,000 values, range [250.00, 18424.00], 921 unique
🔴 AMT_CREDIT             6.4619     0.0858     0.5544  SIGNIFICANT_DRIFT

🔍 AGE_YEARS:
   Reference: 307,511 values, range [20.52, 69.12], 17460 unique
   Incoming:    1,000 values, range [19.00, 75.00], 53 unique
🔴 AGE_YEARS              0.5828     0.0607     0.0354  SIGNIFICANT_DRIFT

🔍 EMPLOYMENT_YEARS:
   Reference: 307,511 values, range [-0.00, 49.07], 12573 unique
   Incoming:    1,000 values, range [0.00, 10.00], 5 unique
🔴 EMPLOYMENT_YEARS       3.4117     0.0866     0.2956  SIGNIFICANT_DRIFT

🔍 CREDIT_TERM:
   Reference: 307,511 values
🔴 CREDIT_TERM            0.8331     0.1933     0.1611  SIGNIFICANT_DRIFT

🔍 CREDIT_INCOME_RATIO:
   Reference: 307,511 values
🔴 CREDIT_INCOME_RATIO    1.7652     0.0275     0.0486  SIGNIFICANT_DRIFT

🔍 INCOME_PER_FAMILY:
   Reference: 307,511 values
🔴 INCOME_PER_FAMILY      6.4006     0.0373     0.2384  SIGNIFICANT_DRIFT

======================================================================

✅ Written to VigilCore.credit_risk.drift_metrics
   Features monitored: 6

+-------------------+------------------+--------------------+--------------------+---------+-----------------+--------+--------------------------+
|feature_name       |psi_value         |shap_importance     |weighted_psi        |threshold|verdict          |batch_id|timestamp                 |
+-------------------+------------------+--------------------+--------------------+---------+-----------------+--------+--------------------------+
|AMT_CREDIT         |6.461863140048314 |0.08579351007938385 |0.554385920437334   |0.25     |SIGNIFICANT_DRIFT|4f6771f1|2026-04-11 17:13:43.698747|
|AGE_YEARS          |0.5827885296287887|0.060705699026584625|0.035378585075791044|0.25     |SIGNIFICANT_DRIFT|4f6771f1|2026-04-11 17:13:43.806657|
|EMPLOYMENT_YEARS   |3.4117383602303963|0.08664258569478989 |0.29560183324446404 |0.25     |SIGNIFICANT_DRIFT|4f6771f1|2026-04-11 17:13:43.913861|
|CREDIT_TERM        |0.8331158308997612|0.19334587454795837 |0.1610795089250633  |0.25     |SIGNIFICANT_DRIFT|4f6771f1|2026-04-11 17:13:44.033797|
|CREDIT_INCOME_RATIO|1.7652306835123626|0.02750559337437153 |0.04855371739265497 |0.25     |SIGNIFICANT_DRIFT|4f6771f1|2026-04-11 17:13:44.125794|
|INCOME_PER_FAMILY  |6.400622977001905 |0.03725219517946243 |0.23843725640942687 |0.25     |SIGNIFICANT_DRIFT|4f6771f1|2026-04-11 17:13:44.181948|
+-------------------+------------------+--------------------+--------------------+---------+-----------------+--------+--------------------------+

============================================================
📉 DRIFT DETECTION — COMPLETE
============================================================

📊 Drift Summary (Batch: 4f6771f1):
   🔴 Significant drift: 6 features
   🟡 Moderate drift:    0 features
   🟢 Stable:            0 features

⚠️  RETRAINING RECOMMENDED
   Drifted features (6):
     - AMT_CREDIT:         PSI = 6.4619, Weighted = 0.5544
     - AGE_YEARS:          PSI = 0.5828, Weighted = 0.0354
     - EMPLOYMENT_YEARS:   PSI = 3.4117, Weighted = 0.2956
     - CREDIT_TERM:        PSI = 0.8331, Weighted = 0.1611
     - CREDIT_INCOME_RATIO:PSI = 1.7652, Weighted = 0.0486
     - INCOME_PER_FAMILY:  PSI = 6.4006, Weighted = 0.2384

✅ Saved retrain_needed=True, batch_id=4f6771f1 to pipeline_config
✅ All assertions passed. Drift metrics saved to Delta.
🔜 Next: Notebook 05 — Retraining & Champion/Challenger
```

---

## Notebook 05: Retraining & Champion/Challenger

> No cell outputs captured in HTML export.

**Tables produced (confirmed in NB07):**
- `retraining_triggers`: 3 rows × 7 cols
- `model_comparison`: 3 rows × 11 cols

---

## Notebook 06: LLM Evaluation Pipeline

```
✅ Experiment: /Shared/VigilCore/llm_evaluation

✅ Loaded RBI corpus from: /Volumes/VigilCore/credit_risk/raw_data/rbi_regulations.json
✅ RBI corpus: 25 regulations loaded
   Citation IDs: 25
   Circular refs: 25

📊 Total rejected applicants: 89,264
✅ Evaluation sample: 20 applicants
✅ Silver feature context loaded

✅ LLM Explanation Generator defined

✅ Generated 20 explanations for evaluation
   Clean:                  8
   Regulation hallucination: 4
   Factual hallucination:  4
   Logic hallucination:    4

✅ Scorer 1: Factual Grounding defined
✅ Scorer 2: Regulation Validity defined
✅ Scorer 3: Logical Coherence defined
✅ Scorer 4: Completeness defined
✅ Composite scorer defined
   Weights: Factual=30%, Regulation=30%, Coherence=20%, Completeness=20%

==========================================================================================
ID         Type          Factual RegValid Coherent Complete  Composite
==========================================================================================
🟢 4c372774 none             5.00     5.00     5.00     5.00     5.0000
🟢 5bc6ffdd regulation       5.00     3.00     5.00     5.00     4.4000
🟢 b50161bb factual          4.00     5.00     5.00     5.00     4.7000
🟢 8995765e logic            5.00     5.00     2.00     5.00     4.4000
🟢 d9a3f05f none             5.00     5.00     5.00     5.00     5.0000
🟢 f0d048bc none             5.00     5.00     5.00     5.00     5.0000
🟢 cb9a72f9 regulation       5.00     3.00     5.00     5.00     4.4000
🟢 5b0f1ce0 factual          4.00     5.00     5.00     5.00     4.7000
🟢 77f4bd82 logic            5.00     5.00     2.00     5.00     4.4000
🟢 faab4442 none             5.00     5.00     5.00     5.00     5.0000
🟢 58e86bf6 none             5.00     5.00     5.00     5.00     5.0000
🟢 2b571772 regulation       5.00     3.00     5.00     5.00     4.4000
🟢 158a6db9 factual          4.00     5.00     5.00     5.00     4.7000
🟢 81e279d0 logic            5.00     5.00     2.00     5.00     4.4000
🟢 255bda66 none             5.00     5.00     5.00     5.00     5.0000
🟢 311e3704 none             5.00     5.00     5.00     5.00     5.0000
🟢 5c3fb00a regulation       5.00     3.00     5.00     5.00     4.4000
[... 3 more rows with same pattern ...]

✅ Written to VigilCore.credit_risk.llm_eval_scores
   Rows: 20

MLflow evaluation run: c56d22164be24da68c6a55d614d3fbde

============================================================
🧠 LLM EVALUATION PIPELINE — COMPLETE
============================================================

📊 Evaluation Summary:
   Explanations evaluated: 20
   Mean composite score: 4.7000

📊 Per-Signal Averages:
   Factual Grounding  (30%): 4.8000
   Regulation Validity(30%): 4.6000
   Logical Coherence  (20%): 4.4000
   Completeness       (20%): 5.0000

📊 Quality Distribution:
   HIGH: 20

📊 Hallucination Detection:
   Clean avg:        5.0000
   Hallucinated avg: 4.5000
```

---

## Notebook 07: Governance Dashboard

```
✅ Using VigilCore.credit_risk

======================================================================
🏛️ UNITY CATALOG — TABLE REGISTRY
======================================================================

Table                          Rows     Columns  Status
------------------------------------------------------------
✅ bronze_home_credit       307,511      122      OK
✅ bronze_german_credit       1,000       21      OK
✅ silver_home_credit       307,511      129      OK
✅ silver_german_credit       1,000       11      OK
✅ gold_credit_scores       307,511       10      OK
✅ feature_importance           111        2      OK
✅ drift_metrics                  6        8      OK
✅ retraining_triggers            3        7      OK
✅ model_comparison               3       11      OK
✅ llm_eval_scores               20       17      OK
======================================================================
✅ All tables registered in Unity Catalog

✅ Description set: bronze_home_credit
✅ Description set: bronze_german_credit
✅ Description set: silver_home_credit
✅ Description set: silver_german_credit
✅ Description set: gold_credit_scores
✅ Description set: feature_importance
✅ Description set: drift_metrics
✅ Description set: retraining_triggers
✅ Description set: model_comparison
✅ Description set: llm_eval_scores

✅ View created: v_drift_summary
✅ View created: v_model_performance
✅ View created: v_llm_quality
✅ View created: v_system_health

======================================================================
🏛️ VigilCore — GOVERNANCE REPORT
======================================================================

📅 Report generated: 2026-04-11 17:32:43
📍 Catalog: VigilCore
📍 Schema: credit_risk

──────────────────────────────────────────────────────────────────────
📊 DATA ASSETS
──────────────────────────────────────────────────────────────────────
   🟤 Bronze bronze_home_credit:      307,511 rows × 122 cols
   🟤 Bronze bronze_german_credit:      1,000 rows ×  21 cols
   🪙 Silver silver_home_credit:      307,511 rows × 129 cols
   🪙 Silver silver_german_credit:      1,000 rows ×  11 cols
   🥇 Gold   gold_credit_scores:      307,511 rows ×  10 cols
   📊 Analytics feature_importance:       111 rows ×   2 cols
   📊 Analytics drift_metrics:              6 rows ×   8 cols
   📊 Analytics retraining_triggers:        3 rows ×   7 cols
   📊 Analytics model_comparison:           3 rows ×  11 cols
   📊 Analytics llm_eval_scores:           20 rows ×  17 cols
   ──────────────────────────────────────────────────────
   Total records across all tables: 616,397

──────────────────────────────────────────────────────────────────────
📊 MODEL GOVERNANCE
──────────────────────────────────────────────────────────────────────
   Model: VigilCore_credit_risk
   Registry: MLflow Model Registry (Unity Catalog integrated)
   Promotion: Triple-gate (AUC + Precision + Recall)
   Drift monitoring: PSI with impact-weighted threshold (0.25)

──────────────────────────────────────────────────────────────────────
📊 LLM GOVERNANCE
──────────────────────────────────────────────────────────────────────
   Total evaluations: 20
   Average composite score: 4.7
   Quality alerts (LOW/CRITICAL): 0

──────────────────────────────────────────────────────────────────────
📊 VIEWS CREATED FOR SQL DASHBOARD
──────────────────────────────────────────────────────────────────────
   ✅ VigilCore.credit_risk.v_drift_summary
   ✅ VigilCore.credit_risk.v_model_performance
   ✅ VigilCore.credit_risk.v_llm_quality
   ✅ VigilCore.credit_risk.v_system_health

======================================================================
✅ GOVERNANCE SETUP COMPLETE
======================================================================
```

---

## Quick Reference — Key Numbers

| Metric | Value |
|--------|-------|
| Training rows | 307,511 |
| Features used | 111 |
| Champion AUC-ROC | 0.7593 |
| Champion Precision | 0.1781 |
| Champion Recall | 0.6338 |
| Champion F1 | 0.2781 |
| Default rate | 8.07% |
| Top feature (SHAP) | EXT_SOURCE_3 = 0.3734 |
| Drift batch | 4f6771f1 |
| Features drifted | 6 / 6 (all SIGNIFICANT) |
| Max PSI | AMT_CREDIT = 6.46 |
| LLM evals run | 20 |
| Mean composite score | 4.70 / 5.00 |
| Hallucination detection | Clean=5.00, Hallucinated=4.50 |
| MLflow Champion run | abb83f9270174877b89834b869de8ec0 |
| MLflow LLM eval run | c56d22164be24da68c6a55d614d3fbde |
| Total UC tables | 10 |
| Total records | 616,397 |

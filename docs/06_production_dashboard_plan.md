# VigilCore — Production Dashboard & Live Monitoring Plan

## Goal
Transform the 7-notebook pipeline into a production-grade monitoring system with:
- Live pipeline progress tracking (watch it run in real time)
- Auto-refreshing SQL dashboard (results populate as each stage finishes)
- Databricks Workflow Job (visual DAG orchestration)

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                  ORCHESTRATION LAYER                         │
│         Databricks Workflow Job (DAG of 7 tasks)            │
│    NB01 → NB02 → NB03 → NB04 → NB05 → NB06 → NB07         │
└─────────────────────────┬───────────────────────────────────┘
                          │ each notebook writes to
                          ▼
┌─────────────────────────────────────────────────────────────┐
│                   DATA LAYER (Delta)                         │
│  pipeline_run_log  ←  progress tracker (new)                │
│  bronze/silver/gold tables  ←  existing                     │
│  drift_metrics, model_comparison, llm_eval_scores ← existing│
└─────────────────────────┬───────────────────────────────────┘
                          │ queried by
                          ▼
┌─────────────────────────────────────────────────────────────┐
│              MONITORING LAYER (SQL Dashboard)                │
│  Auto-refresh every 30s                                      │
│  7 widgets: Progress | Drift | Champion | Challenger | LLM  │
└─────────────────────────────────────────────────────────────┘
```

---

## Component 1: `pipeline_run_log` Delta Table

### Schema
```
pipeline_run_log:
  run_id          STRING    -- UUID for the full pipeline run
  stage           STRING    -- e.g. "bronze_ingestion"
  stage_num       INT       -- 1-7
  status          STRING    -- STARTED | COMPLETE | FAILED
  started_at      TIMESTAMP
  finished_at     TIMESTAMP -- null while RUNNING
  duration_secs   DOUBLE    -- null while RUNNING
  rows_processed  LONG      -- key output metric per stage
  details         STRING    -- JSON blob of stage-specific stats
```

### What each notebook writes

| NB | Stage Name | `rows_processed` | `details` (JSON) |
|----|-----------|-----------------|-----------------|
| 01 | `bronze_ingestion` | 308,511 | `{"home_credit_rows": 307511, "german_credit_rows": 1000}` |
| 02 | `silver_engineering` | 308,511 | `{"engineered_features": 6, "null_imputation_cols": 19}` |
| 03 | `gold_champion` | 307,511 | `{"auc": 0.76, "precision": 0.62, "recall": 0.58, "run_id": "..."}` |
| 04 | `drift_detection` | 7 | `{"significant_drift": 3, "max_psi": 0.41, "retrain_triggered": true}` |
| 05 | `retraining` | 308,511 | `{"verdict": "PROMOTED", "challenger_auc": 0.77, "gates_passed": 3}` |
| 06 | `llm_evaluation` | 20 | `{"avg_composite": 3.8, "hallucinations_caught": 8, "quality_alerts": 4}` |
| 07 | `governance` | 10 | `{"tables_registered": 10, "views_created": 4, "descriptions_set": 10}` |

### Helper function (added to each notebook)
```python
import uuid
from datetime import datetime

PIPELINE_RUN_ID = dbutils.widgets.getOrDefault("pipeline_run_id", str(uuid.uuid4())[:8])

def log_stage_start(stage_name: str, stage_num: int):
    spark.createDataFrame([{
        "run_id": PIPELINE_RUN_ID,
        "stage": stage_name,
        "stage_num": stage_num,
        "status": "STARTED",
        "started_at": datetime.now(),
        "finished_at": None,
        "duration_secs": None,
        "rows_processed": None,
        "details": "{}"
    }]).write.format("delta").mode("append").option("mergeSchema","true") \
      .saveAsTable("VigilCore.credit_risk.pipeline_run_log")

def log_stage_complete(stage_name: str, stage_num: int, started_at, rows: int, details: dict):
    finished = datetime.now()
    spark.createDataFrame([{
        "run_id": PIPELINE_RUN_ID,
        "stage": stage_name,
        "stage_num": stage_num,
        "status": "COMPLETE",
        "started_at": started_at,
        "finished_at": finished,
        "duration_secs": (finished - started_at).total_seconds(),
        "rows_processed": rows,
        "details": json.dumps(details)
    }]).write.format("delta").mode("append").option("mergeSchema","true") \
      .saveAsTable("VigilCore.credit_risk.pipeline_run_log")
```

### Placement in each notebook
- Call `log_stage_start()` at the very top (after imports)
- Call `log_stage_complete()` in the final validation cell with actual metrics

---

## Component 2: SQL Dashboard

### Dashboard Name
`VigilCore — Live Pipeline Monitor`

### Auto-refresh
Set to **30 seconds** in Databricks SQL Dashboard settings.

---

### Widget 1: Pipeline Progress Tracker
**Type:** Table  
**Refresh:** 30s  
**Position:** Top full-width

```sql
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
    ROUND(duration_secs, 1) AS duration_secs,
    rows_processed,
    details
FROM VigilCore.credit_risk.pipeline_run_log
WHERE run_id = (SELECT run_id FROM VigilCore.credit_risk.pipeline_run_log ORDER BY started_at DESC LIMIT 1)
ORDER BY stage_num
```

---

### Widget 2: System Health KPIs
**Type:** Counter (3 cards)  
**Position:** Row 2, left third

```sql
-- Card 1: Drift Status
SELECT
    CASE
        WHEN COUNT(*) > 0 THEN 'DRIFT DETECTED'
        ELSE 'STABLE'
    END AS drift_status,
    COUNT(*) AS drifted_features
FROM VigilCore.credit_risk.drift_metrics
WHERE verdict = 'SIGNIFICANT_DRIFT'
```

```sql
-- Card 2: Model Status
SELECT verdict AS model_status
FROM VigilCore.credit_risk.model_comparison
ORDER BY timestamp DESC LIMIT 1
```

```sql
-- Card 3: LLM Quality
SELECT ROUND(AVG(composite_score), 2) AS avg_llm_quality
FROM VigilCore.credit_risk.llm_eval_scores
```

---

### Widget 3: Drift Monitor — PSI Bar Chart
**Type:** Horizontal Bar Chart  
**Position:** Row 2, middle third  
**X-axis:** `psi_value`, **Y-axis:** `feature_name`, **Color:** `verdict`

```sql
SELECT feature_name, psi_value, weighted_psi, verdict,
    CASE verdict
        WHEN 'SIGNIFICANT_DRIFT' THEN '#F44336'
        WHEN 'MODERATE_DRIFT'    THEN '#FF9800'
        ELSE '#4CAF50'
    END AS color
FROM VigilCore.credit_risk.v_drift_summary
ORDER BY psi_value DESC
```

---

### Widget 4: Champion vs Challenger Gate Results
**Type:** Table with conditional formatting  
**Position:** Row 2, right third

```sql
SELECT
    metric_name,
    ROUND(champion_value, 4)   AS champion,
    ROUND(challenger_value, 4) AS challenger,
    ROUND(improvement, 4)      AS delta,
    gate_result,
    verdict
FROM VigilCore.credit_risk.v_model_performance
ORDER BY metric_name
```

---

### Widget 5: LLM Signal Scores — Bar Chart
**Type:** Bar Chart  
**Position:** Row 3, left half

```sql
SELECT 'Factual Grounding'    AS signal, ROUND(AVG(factual_grounding_score), 2)    AS avg_score FROM VigilCore.credit_risk.llm_eval_scores
UNION ALL
SELECT 'Regulation Validity', ROUND(AVG(regulation_validity_score), 2) FROM VigilCore.credit_risk.llm_eval_scores
UNION ALL
SELECT 'Logical Coherence',   ROUND(AVG(logical_coherence_score), 2)   FROM VigilCore.credit_risk.llm_eval_scores
UNION ALL
SELECT 'Completeness',        ROUND(AVG(completeness_score), 2)        FROM VigilCore.credit_risk.llm_eval_scores
```

---

### Widget 6: LLM Quality Distribution — Pie Chart
**Type:** Pie Chart  
**Position:** Row 3, right half

```sql
SELECT quality_label, COUNT(*) AS count
FROM VigilCore.credit_risk.llm_eval_scores
GROUP BY quality_label
ORDER BY count DESC
```

---

### Widget 7: Hallucination Feed — Live Table
**Type:** Table  
**Position:** Row 4, full width  
**Purpose:** Shows the most recent flagged explanations — the "dramatic" widget for demos

```sql
SELECT
    eval_id,
    sk_id_curr,
    hallucination_type,
    ROUND(factual_grounding_score, 2)    AS factual,
    ROUND(regulation_validity_score, 2)  AS regulation,
    ROUND(logical_coherence_score, 2)    AS coherence,
    ROUND(completeness_score, 2)         AS completeness,
    ROUND(composite_score, 2)            AS composite,
    quality_label,
    quality_icon,
    timestamp
FROM VigilCore.credit_risk.v_llm_quality
WHERE hallucination_injected = true
ORDER BY composite_score ASC
LIMIT 10
```

---

## Component 3: Databricks Workflow Job

### Job Name
`VigilCore — Full Pipeline`

### Config File
`VigilCore/workflow_job.json`

```json
{
  "name": "VigilCore — Full Pipeline",
  "tasks": [
    {
      "task_key": "01_bronze_ingestion",
      "notebook_task": {
        "notebook_path": "/Workspace/Repos/.../VigilCore/notebooks/01_bronze_ingestion",
        "base_parameters": {"pipeline_run_id": "{{run_id}}"}
      },
      "new_cluster": {"spark_version": "15.4.x-scala2.12", "node_type_id": "i3.xlarge", "num_workers": 2}
    },
    {
      "task_key": "02_silver_engineering",
      "depends_on": [{"task_key": "01_bronze_ingestion"}],
      "notebook_task": {"notebook_path": "...02_silver_feature_engineering"}
    },
    {
      "task_key": "03_gold_champion",
      "depends_on": [{"task_key": "02_silver_engineering"}],
      "notebook_task": {"notebook_path": "...03_gold_champion_model"}
    },
    {
      "task_key": "04_drift_detection",
      "depends_on": [{"task_key": "03_gold_champion"}],
      "notebook_task": {"notebook_path": "...04_drift_detection"}
    },
    {
      "task_key": "05_retraining",
      "depends_on": [{"task_key": "04_drift_detection"}],
      "notebook_task": {"notebook_path": "...05_retraining_challenger"}
    },
    {
      "task_key": "06_llm_eval",
      "depends_on": [{"task_key": "05_retraining"}],
      "notebook_task": {"notebook_path": "...06_llm_eval_pipeline"}
    },
    {
      "task_key": "07_governance",
      "depends_on": [{"task_key": "06_llm_eval"}],
      "notebook_task": {"notebook_path": "...07_governance_dashboard"}
    }
  ]
}
```

### Key Job Settings
- **Cluster:** Serverless (matches current notebook config)
- **Parameter:** `pipeline_run_id` passed as job parameter → each notebook reads it via `dbutils.widgets` → used in `pipeline_run_log` so all stages share the same run ID
- **Notifications:** Email on failure (optional, looks production)
- **Schedule:** Can set to daily CRON — shows "this runs every night" story

---

## Component 4: Dashboard Layout

```
┌─────────────────────────────────────────────────────────────────┐
│  Widget 1: Pipeline Progress Tracker (full width)               │
│  stage_num | stage | status | duration | rows_processed         │
├────────────┬─────────────────────┬──────────────────────────────┤
│ Widget 2   │  Widget 3           │  Widget 4                    │
│ KPI Cards  │  PSI Bar Chart      │  Champion vs Challenger       │
│ (3 cards)  │  (drift per feature)│  (gate results table)        │
├────────────┴──────────┬──────────┴──────────────────────────────┤
│  Widget 5             │  Widget 6                               │
│  LLM Signal Scores    │  Quality Distribution (pie)             │
│  (bar chart)          │                                         │
├───────────────────────┴─────────────────────────────────────────┤
│  Widget 7: Hallucination Feed (full width)                      │
│  Most recent flagged explanations, sorted by composite ASC      │
└─────────────────────────────────────────────────────────────────┘
```

---

## Implementation Order

1. **Add `pipeline_run_log` writes to all 7 notebooks** — start with NB01 as template, replicate pattern
2. **Create `v_pipeline_progress` SQL view** in NB07 (alongside existing 4 views)
3. **Create the Databricks SQL Dashboard** manually in the UI using the 7 queries above
4. **Set auto-refresh to 30 seconds**
5. **Create the Workflow Job** in Databricks Jobs UI (or import `workflow_job.json`)
6. **Test full run** via the Job — verify dashboard populates stage by stage
7. **Rehearse the demo** — know exactly which screen to be on at each moment

---

## Demo Script (once built)

1. Open dashboard — everything is empty/grey (clean state)
2. Open Workflow Job UI in another tab
3. Hit **Run Now**
4. Switch back to dashboard — Widget 1 shows NB01 as ⏳ STARTED
5. Talk through the architecture while NB01-NB03 run (~5 min)
6. NB04 finishes — PSI bars populate, drift verdict appears (red bars = drama)
7. NB05 finishes — Champion vs Challenger gates flip green/red
8. NB06 finishes — hallucination feed populates, show a caught hallucination
9. NB07 finishes — system health goes all green
10. Point at dashboard: "This is what a production credit risk monitoring system looks like."

---

## Notes & Risks

- **`dbutils.widgets.getOrDefault`** — use this pattern (not `dbutils.widgets.get`) so notebooks still run standalone without the job parameter
- **Delta ACID** — concurrent writes from parallel tasks are safe; our pipeline is sequential so no conflict
- **Serverless cluster cold start** — first task takes ~2 min to start; factor into demo timing
- **Dashboard refresh lag** — 30s refresh means up to 30s delay after a notebook writes; acceptable for demo
- **`pipeline_run_log` accumulates** — add `LIMIT 1` subquery for latest `run_id` in all dashboard queries (already in Widget 1 above)

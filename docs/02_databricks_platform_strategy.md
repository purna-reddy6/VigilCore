# Databricks Platform Strategy — VigilCore

## Core Principle
Every Databricks feature used must be structurally necessary. Remove any one and the architecture breaks. This is not decoration — it IS the architecture.

---

## Platform Feature Mapping

### Delta Lake — Data Foundation
**Role:** Bronze/Silver/Gold medallion + ALL monitoring output tables
**Why required:** Versioned, queryable, governed storage for both data pipeline and MLOps metadata
**Tables:**
- `bronze_home_credit` — Raw ingested
- `silver_home_credit` — Cleaned + engineered features  
- `gold_credit_scores` — Model predictions + SHAP values
- `drift_metrics` — PSI per feature per batch
- `retraining_triggers` — Trigger events
- `model_comparison` — Champion vs Challenger metrics
- `llm_eval_scores` — Per-explanation 4-signal breakdown
- `monitoring_dashboard` — Aggregated quality metrics

### MLflow Experiment Tracking
**Role:** Log every training run with parameters, metrics, artifacts
**Why required:** Experiment reproducibility, comparison across runs, artifact management
**Implementation:**
- `mlflow.autolog()` for XGBoost training
- Manual logging for custom metrics (PSI, composite eval score)
- Artifact logging for SHAP plots, drift reports

### MLflow Model Registry
**Role:** Champion/Challenger governance with aliases
**Why required:** Version-controlled model lifecycle management
**Implementation:**
```python
# Register Champion
client.set_registered_model_alias("credit_risk_model", "Champion", version_1)

# After retraining, register Challenger
client.set_registered_model_alias("credit_risk_model", "Challenger", version_2)

# If Challenger wins, promote
client.set_registered_model_alias("credit_risk_model", "Champion", version_2)
```

### mlflow.evaluate()
**Role:** Custom hallucination metrics + model comparison
**Why required:** Scalable, standardized evaluation framework for both ML and LLM outputs
**Two usage patterns:**
1. **ML model comparison:** Champion vs Challenger on holdout set
2. **LLM evaluation:** Custom scorers for factual grounding, regulation validity, coherence, completeness

### Unity Catalog
**Role:** Governance of all tables, models, and lineage
**Why required:** Audit trail, access control, data lineage from raw → model → prediction → monitoring
**Implementation:** Register all Delta tables and models in UC namespace

### Model Serving (if available)
**Role:** LLM endpoint for rejection explanation generation
**Why required:** Enables the explanation generation pipeline
**Fallback:** Use external API (OpenAI/Gemini) if Model Serving not available in workspace tier

### Lakehouse Monitoring (bonus)
**Role:** Automated data quality monitoring
**Why useful:** Complements custom PSI with platform-native monitoring
**If available:** Configure on Silver/Gold tables for automated quality alerts

### SQL Dashboard (bonus)
**Role:** Stakeholder-facing drift trends + eval quality visualization
**Implementation:** SQL queries on drift_metrics and llm_eval_scores tables

---

## What We're NOT Using (and why)
- **Zerobus** — No real-time streaming needed; drift detection is batch
- **Lakebase** — No OLTP operational state needed; all monitoring is analytical
- **Real-Time Spark Mode** — Batch PSI computation, not sub-second latency
- **Vector Search** — No semantic search needed; regulation checking is deterministic
- **Agent Framework** — No multi-agent orchestration; single pipeline architecture

This is deliberate. We only use features that are architecturally required. No feature tourism.

---

## The "Remove One" Test
```
❌ Remove Delta Lake     → No versioned monitoring tables, no lineage
❌ Remove MLflow Registry → No Champion/Challenger governance
❌ Remove mlflow.evaluate → No scalable LLM eval or model comparison
❌ Remove Unity Catalog   → No governed audit trail

Remove ANY component → the system breaks.
```

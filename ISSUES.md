# VigilCore — Issues & TODO

## Critical Fixes (will cost points if missing)

- [x] **NB05: Add real `mlflow.evaluate()` call**
  Added `mlflow.evaluate()` for both Champion and Challenger with `model_type="classifier"`. Results logged under `champion_*` / `challenger_*` prefixes in a dedicated `champion_vs_challenger_eval` run. Visible in MLflow UI.

- [x] **NB03: Attempt `mlflow.register_model()` with graceful fallback**
  Added registration attempt for UC registry first, workspace registry second, run URI fallback third. `@Champion` alias set on success. NB05 mirrors the same pattern for `@Challenger`.

- [x] **NB06: Add real LLM call**
  Replaced template generator with Databricks Foundation Model API call (`databricks-meta-llama-3-3-70b-instruct`). Hallucination injection done via poisoned system prompts — LLM generates the bad letter, deterministic scorers catch it. Template fallback preserved if API unavailable. This is architecturally correct: no LLM-as-judge circularity.

---

## High Impact (differentiates winners from participants)

- [ ] **Presentation: Write and rehearse the 5-minute story**
  Arc: "The model was right six months ago. Here's what happened. Here's how we caught it. Here's the hallucination we found. Here's how we stopped it." This is what wins Round 3. (~2 hr)

- [ ] **Demo: Write a live demo script**
  Decide: which notebook output to open first, which chart is most impressive, which hallucination example is most dramatic. Prepare the exact screens to click through. (~1 hr)

- [ ] **NB05: Fix the Champion evaluation test set mismatch**
  Champion is currently evaluated on the augmented (Home Credit + German Credit) test set but was trained on pure Home Credit only. Evaluate both models on a held-out pure Home Credit test set so the comparison is fair. A sharp judge will ask. (~30 min)

---

## Medium Impact (polish that judges notice)

- [ ] **NB04: Verify `ANNUITY_INCOME_RATIO` is in `silver_german_credit`**
  It's in the monitored features list but the assert only checks 5 columns. If it's missing at runtime the assert fails silently. (~15 min)

- [ ] **NB07: Create the SQL dashboard manually before demo**
  4 SQL views and query templates exist but no actual Databricks SQL dashboard object. Even a screenshot of queries running in SQL editor counts. (~30 min)

- [ ] **NB03/NB05: Clean `pipeline_config` on re-run**
  NB03 overwrites `pipeline_config`, NB05 appends and conditionally overwrites. Stale rows pile up on second run. Add a truncate-first or `WHERE config_key` merge. (~15 min)

---

## Presentation Layer (Round 3 scoring)

- [ ] **Slides: Add quantified business impact numbers**
  ₹1,000+ crore NPA exposure, 100K daily applications, 6-12 month label lag. Already in Q&A doc — needs to be on slides. (~30 min)

- [ ] **Prepare "what broke / what we learned" answer**
  Round 3 scores "Team Growth & Resilience." Document 2-3 real technical hurdles (Imputer serverless issue, UC registry limitations, mlflow.evaluate() schema constraints) and how we adapted. (~20 min)

- [ ] **Rehearse 20-second elevator pitch**
  "VigilCore is a self-healing credit risk pipeline — it detects when the model has drifted, retrains a challenger, promotes it only if it's actually better, and catches hallucinations in the rejection letters it generates." (~20 min)

---

## Summary

| # | Task | Effort | Priority |
|---|------|--------|----------|
| 1 | Real `mlflow.evaluate()` in NB05 | ~1 hr | Critical |
| 2 | `mlflow.register_model()` in NB03 | ~30 min | Critical |
| 3 | One real LLM call in NB06 | ~1 hr | Critical |
| 4 | Rehearse presentation story | ~2 hr | High |
| 5 | Live demo script | ~1 hr | High |
| 6 | Fix Champion eval test set in NB05 | ~30 min | High |
| 7 | Verify `ANNUITY_INCOME_RATIO` in NB04 | ~15 min | Medium |
| 8 | Create SQL dashboard manually | ~30 min | Medium |
| 9 | Clean `pipeline_config` on re-run | ~15 min | Medium |
| 10 | Business impact numbers on slides | ~30 min | Presentation |
| 11 | "What broke" answer | ~20 min | Presentation |
| 12 | 20-second elevator pitch | ~20 min | Presentation |

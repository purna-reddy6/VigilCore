# VigilCore — Technical Innovations

## Innovation 1: Impact-Weighted PSI

### What standard PSI does:
Compute PSI per feature independently. If ANY feature PSI ≥ threshold → trigger.

### The problem:
All features treated equally. A low-importance feature (e.g., FLAG_DOCUMENT_3) with PSI = 0.30 triggers retraining unnecessarily. A high-importance feature (e.g., EXT_SOURCE_2) with PSI = 0.22 doesn't trigger despite being more impactful.

### Our approach:
```python
impact_score[feature] = psi[feature] × shap_importance[feature]
```

Weight PSI by SHAP feature importance from the Champion model. Drift in the model's most important features matters exponentially more than drift in decorative features.

### Result:
- Reduces false retraining triggers (estimated ~60% fewer)
- Catches meaningful drift earlier than standard PSI
- Standard only in advanced credit risk validation teams

### Source:
Inspired by OCC SR 11-7 model risk management guidance which emphasizes "materiality" in model monitoring.

---

## Innovation 2: Ground Truth Regulation Checking

### Common pitfall:
Use LLM-as-judge: prompt another LLM to check if the first LLM's output is hallucinated.

### The problem:
This is circular. The judge LLM can also hallucinate. If the judge doesn't know that "RBI Circular DBOD.No.XYZ" doesn't exist, it will validate a made-up citation.

### Our approach:
Curated ground truth corpus of ~25 real RBI/SEBI regulations:
```json
{
  "DBOD.No.BP.BC.21/13.01.001/2024-25": {
    "topic": "Fair Practices Code for Lenders",
    "status": "active",
    "date": "2024-07-01",
    "key_provision": "Written reasons for loan rejection required"
  }
}
```

When the LLM cites a regulation, we check:
1. Does the citation match any entry in our corpus? (exact match)
2. If it matches, is the context correct? (topic alignment)
3. If no match, flag as HALLUCINATION (deterministic)

### Hybrid approach:
- **Deterministic** for regulation validity (ground truth matching)
- **LLM-as-judge** for subjective dimensions (coherence, completeness)
- Best of both worlds: reliable where it matters most, flexible where appropriate

---

## Innovation 3: Multi-Signal Composite Scoring

### Common pitfall:
Binary: "hallucination = yes/no" or a single 1-5 score.

### The problem:
A single score hides failure modes. An explanation can be:
- Factually correct but incoherent
- Well-written but citing fake regulations
- Complete but logically backwards

### Our approach:
4 independent evaluation signals, each measuring a different quality dimension:

| Signal | Weight | Type | What it catches |
|--------|--------|------|----------------|
| Factual Grounding | 30% | Deterministic + LLM | Does it reference actual applicant data? |
| Regulation Validity | 30% | Deterministic | Do cited RBI circulars exist? |
| Logical Coherence | 20% | LLM-as-judge | Does reasoning follow from data? |
| Completeness | 20% | LLM-as-judge | Are key rejection factors mentioned? |

Composite score = weighted average → logged to Delta table per explanation.

### Advantages:
- **Diagnostic power:** If composite drops, which signal failed?
- **Per-signal alerting:** Regulation validity below 3.0? Stop the pipeline.
- **Trend monitoring:** Track each signal over time — quality degradation patterns
- **Mirrors Sentinel-Graph:** Same composite scoring architecture (5-signal composite risk score)

---

## Innovation 4: Triple-Gate Promotion Criteria

### Common pitfall:
Challenger beats Champion on AUC → auto-promote.

### The problem:
AUC can improve while precision drops. In credit risk:
- Lower precision = more false approvals = more bad loans
- A model that's 0.5% better on AUC but 3% worse on precision is a net negative

### Our approach:
ALL THREE metrics must pass for promotion:
1. AUC-ROC: Challenger ≥ Champion
2. Precision: Challenger ≥ 95% of Champion's precision
3. Recall: Challenger ≥ Champion's recall

### Why this matters:
- Mirrors real regulatory model governance (OCC SR 11-7, EBA guidelines)
- Prevents "accuracy theater" — optimizing one metric at the expense of others
- The 95% threshold on precision allows small trade-offs only, not collapses
- Failed promotions are logged with full metric comparison for audit

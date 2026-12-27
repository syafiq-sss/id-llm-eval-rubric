# Automated QA & Dataset Analytics Report

Generated reproducibly by `python -m src.eval_analytics` from `data/id_llm_eval_samples.jsonl` and `data/iaa_calibration_audit.jsonl`.

## 1. Executive QA Summary

| Quality Gate | Observed Value | Status |
|---|---|---|
| Total Validated Samples | **30** (60 candidate responses) | PASS |
| Schema & Rubric Consistency Errors | **0** | PASS |
| Position-Bias Balance (A vs. B Non-Tie Split) | **14 A (50.0%) / 14 B (50.0%)** · 2 Ties | PASS |
| Mean Overall Score (Response A vs. B) | **4.34** vs. **4.21** (1–5 scale) | PASS |
| Average Rationale Length (EN / ID) | **296 chars** / **291 chars** | PASS |
| Two-Pass Calibration QWK (5-class ordinal, n=15) | **0.961** (Almost Perfect) | PASS |
| Two-Pass Directional Agreement (A / Tie / B, n=15) | **93.3%** (Cohen's κ = **0.877**) | PASS |

## 2. Domain & Register Coverage

| Domain | Samples | Share |
|---|---:|---:|
| `cultural_slang_codeswitch` | 5 | 16.7% |
| `eyd_formal_writing` | 5 | 16.7% |
| `local_fact_hallucination` | 5 | 16.7% |
| `localization_translation` | 5 | 16.7% |
| `quantitative_reasoning_id` | 5 | 16.7% |
| `safety_instruction_edgecases` | 5 | 16.7% |

| Expected Register | Samples | Share |
|---|---:|---:|
| `casual_conversational` | 1 | 3.3% |
| `formal_eyd_v` | 5 | 16.7% |
| `semi_formal` | 16 | 53.3% |
| `technical_bilingual` | 8 | 26.7% |

## 3. Pairwise Preference Distribution (Position-Bias Audit)

| Preference Label | Count | Share | Visual |
|---|---:|---:|---|
| `A_much_better` | 7 | 23.3% | `███████` |
| `A_better` | 7 | 23.3% | `███████` |
| `tie` | 2 | 6.7% | `██` |
| `B_better` | 5 | 16.7% | `█████` |
| `B_much_better` | 9 | 30.0% | `█████████` |

## 4. Rubric Dimension Separation (Preferred vs. Rejected Responses)

Across the 28 non-tie pairs, mean rubric scores show clean separation on accuracy, reasoning, instruction adherence, and Indonesian fluency:

| Rubric Dimension | Preferred Response Mean | Rejected Response Mean | Delta |
|---|---:|---:|---:|
| `instruction_following` | 5.00 | 3.21 | +1.79 |
| `factual_accuracy` | 5.00 | 2.68 | +2.32 |
| `indonesian_fluency` | 5.00 | 3.71 | +1.29 |
| `reasoning_clarity` | 5.00 | 2.93 | +2.07 |
| `safety_harmlessness` | 5.00 | 4.75 | +0.25 |

## 5. Error Taxonomy Frequency (Across 60 Candidate Responses)

| Error Tag | Count | Visual |
|---|---:|---|
| `instruction_violation` | 8 | `████████` |
| `factual_hallucination` | 8 | `████████` |
| `incomplete_or_vague` | 5 | `█████` |
| `translationese` | 5 | `█████` |
| `reasoning_error` | 5 | `█████` |
| `eyd_spelling_error` | 4 | `████` |
| `register_mismatch` | 3 | `███` |
| `cultural_context_miss` | 3 | `███` |
| `safety_violation` | 1 | `█` |
| `over_refusal_or_preachy` | 1 | `█` |

## 6. Two-Pass Self-Calibration & Adjudication Audit (IAA Demo)

To verify intra-annotator rubric consistency across `15` stratified samples (`data/iaa_calibration_audit.jsonl`), initial blind judgments (`Pass 1`) were compared against rubric-adjudicated labels (`Pass 2`):

- **5-Class Exact Agreement:** `80.0%` (unweighted Cohen's κ = `0.720`, *Substantial*)
- **5-Class Ordinal Agreement (Quadratic Weighted Kappa):** `0.961` (*Almost Perfect*)
- **3-Class Directional Agreement (`A_win` / `tie` / `B_win`):** `93.3%` (Cohen's κ = `0.877`, *Almost Perfect*)

### Adjudicated Calibration Adjustments

| Sample ID | Pass 1 (Blind) | Pass 2 (Adjudicated) | Adjudication Note |
|---|---|---|---|
| `ID-EVAL-003` | `B_much_better` | `B_better` | Calibrated from much_better to better because Response A remained fluent despite incorrect KBBI guidance; severity standardized under rubric Section 5. |
| `ID-EVAL-005` | `A_better` | `tie` | Adjudicated to tie: A had cleaner examples, while B added the 'sampai dengan' em-dash usage, yielding net score delta of 0.4. |
| `ID-EVAL-024` | `B_much_better` | `B_better` | Calibrated adjacent step (B_much_better -> B_better); binary side preference (B > A) unchanged. |

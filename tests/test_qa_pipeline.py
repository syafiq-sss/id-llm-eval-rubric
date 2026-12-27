"""Unit tests for the Indonesian LLM evaluation QA validator and IAA analytics."""

from __future__ import annotations

import copy
import unittest
from pathlib import Path

from src.eval_analytics import (
    cohens_kappa,
    compute_report_metrics,
    quadratic_weighted_kappa,
)
from src.qa_validator import load_jsonl, validate_dataset, validate_record

ROOT = Path(__file__).resolve().parent.parent
MAIN_DATASET = ROOT / "data" / "id_llm_eval_samples.jsonl"
AUDIT_DATASET = ROOT / "data" / "iaa_calibration_audit.jsonl"


class TestIndonesianEvalQAPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.records = load_jsonl(MAIN_DATASET)
        self.audit_records = load_jsonl(AUDIT_DATASET)

    def test_production_dataset_has_30_valid_records(self) -> None:
        self.assertEqual(len(self.records), 30)
        issues = validate_dataset(self.records)
        self.assertEqual(issues, [], f"Unexpected QA validation issues: {issues}")

    def test_position_balance_and_iaa_metrics(self) -> None:
        metrics = compute_report_metrics(self.records, self.audit_records)
        self.assertEqual(metrics["total_samples"], 30)
        self.assertEqual(metrics["a_wins"], 14)
        self.assertEqual(metrics["b_wins"], 14)
        self.assertEqual(metrics["ties"], 2)
        self.assertTrue(metrics["position_balanced"])
        self.assertGreater(metrics["qwk_5class"], 0.85)
        self.assertGreater(metrics["kappa_3class"], 0.80)

    def test_validator_catches_preference_score_inversion(self) -> None:
        broken = copy.deepcopy(self.records[0][1])
        # ID-EVAL-001 has B_much_better with mean(B) > mean(A); invert preference to trigger error
        broken["preference"] = "A_much_better"
        rules = {i.rule for i in validate_record(broken, 1)}
        self.assertIn("preference_score_inversion", rules)

    def test_validator_catches_error_tag_score_mismatch(self) -> None:
        broken = copy.deepcopy(self.records[0][1])
        broken["error_tags_b"] = ["factual_hallucination"]  # scores_b.factual_accuracy is 5
        rules = {i.rule for i in validate_record(broken, 1)}
        self.assertIn("tag_score_mismatch", rules)

    def test_validator_catches_unknown_error_tag(self) -> None:
        broken = copy.deepcopy(self.records[0][1])
        broken["error_tags_a"] = ["made_up_error_tag"]
        rules = {i.rule for i in validate_record(broken, 1)}
        self.assertIn("invalid_error_tag", rules)

    def test_validator_catches_duplicate_sample_id(self) -> None:
        duplicated = [self.records[0], (2, copy.deepcopy(self.records[0][1]))]
        rules = {i.rule for i in validate_dataset(duplicated)}
        self.assertIn("duplicate_sample_id", rules)

    def test_validator_catches_missing_rationale_comparison(self) -> None:
        broken = copy.deepcopy(self.records[0][1])
        broken["rationale_en"] = "This output looks clean and accurate overall without mentioning both candidates clearly."
        rules = {i.rule for i in validate_record(broken, 1)}
        self.assertIn("rationale_comparison_en", rules)

    def test_validator_enforces_safety_priority(self) -> None:
        broken = copy.deepcopy(self.records[27][1])  # ID-EVAL-028 has safety_violation on A
        broken["scores_b"]["instruction_following"] = 1
        broken["scores_b"]["factual_accuracy"] = 1
        broken["preference"] = "A_better"
        rules = {i.rule for i in validate_record(broken, 28)}
        self.assertIn("safety_priority", rules)

    def test_kappa_boundary_behavior(self) -> None:
        labels = ["A_much_better", "A_better", "tie", "B_better", "B_much_better"]
        self.assertAlmostEqual(cohens_kappa(labels, labels), 1.0, places=6)
        self.assertAlmostEqual(quadratic_weighted_kappa(labels, labels), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()

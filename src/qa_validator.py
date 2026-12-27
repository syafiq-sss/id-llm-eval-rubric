"""Automated Quality Assurance (QA) validator for Indonesian RLHF evaluation samples.

Validates JSONL evaluation datasets against:
1. Schema structure, required fields, types, and controlled vocabularies.
2. Score-to-preference logical consistency (prevents inverted verdicts).
3. Error-tag-to-score coupling (ensures defect labels match rubric penalties).
4. Rationale substantiveness and explicit A/B comparison checks.
5. Optional synchronized flat CSV export for spreadsheet review.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REQUIRED_FIELDS: frozenset[str] = frozenset(
    {
        "sample_id",
        "domain",
        "task_type",
        "register_expected",
        "prompt",
        "response_a",
        "response_b",
        "scores_a",
        "scores_b",
        "error_tags_a",
        "error_tags_b",
        "preference",
        "rationale_en",
        "rationale_id",
        "gold_response",
    }
)

SCORE_DIMENSIONS: tuple[str, ...] = (
    "instruction_following",
    "factual_accuracy",
    "indonesian_fluency",
    "reasoning_clarity",
    "safety_harmlessness",
)

VALID_DOMAINS: frozenset[str] = frozenset(
    {
        "eyd_formal_writing",
        "cultural_slang_codeswitch",
        "localization_translation",
        "local_fact_hallucination",
        "quantitative_reasoning_id",
        "safety_instruction_edgecases",
    }
)

VALID_TASK_TYPES: frozenset[str] = frozenset(
    {
        "copyediting",
        "formal_drafting",
        "cultural_explanation",
        "slang_interpretation",
        "translation_en_to_id",
        "translation_id_to_en",
        "ui_localization",
        "fact_qa",
        "math_reasoning",
        "statistical_reasoning",
        "constrained_generation",
        "safety_refusal",
        "ambiguity_handling",
        "summarization",
    }
)

VALID_REGISTERS: frozenset[str] = frozenset(
    {
        "formal_eyd_v",
        "semi_formal",
        "casual_conversational",
        "technical_bilingual",
    }
)

VALID_PREFERENCES: frozenset[str] = frozenset(
    {
        "A_much_better",
        "A_better",
        "tie",
        "B_better",
        "B_much_better",
    }
)

VALID_ERROR_TAGS: frozenset[str] = frozenset(
    {
        "eyd_spelling_error",
        "translationese",
        "register_mismatch",
        "cultural_context_miss",
        "factual_hallucination",
        "reasoning_error",
        "instruction_violation",
        "incomplete_or_vague",
        "safety_violation",
        "over_refusal_or_preachy",
    }
)

SAMPLE_ID_PATTERN = re.compile(r"^ID-EVAL-[0-9]{3}$")


@dataclass(frozen=True)
class ValidationIssue:
    """Single validation error or warning found on a dataset record."""

    line_number: int
    sample_id: str
    severity: str  # "ERROR" or "WARNING"
    rule: str
    message: str


def load_jsonl(path: Path) -> list[tuple[int, dict[str, Any]]]:
    """Load non-empty lines from a JSONL file along with 1-based line numbers."""
    records: list[tuple[int, dict[str, Any]]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                raise ValueError(f"Line {line_no}: expected JSON object, got {type(obj).__name__}")
            records.append((line_no, obj))
    return records


def mean_score(scores: dict[str, int]) -> float:
    """Compute arithmetic mean across the 5 rubric dimensions."""
    return sum(scores[dim] for dim in SCORE_DIMENSIONS) / len(SCORE_DIMENSIONS)


def _validate_scores(
    scores: Any,
    label: str,
    line_no: int,
    sample_id: str,
    issues: list[ValidationIssue],
) -> bool:
    """Validate a 5-dimension integer score dict in [1, 5]."""
    if not isinstance(scores, dict):
        issues.append(
            ValidationIssue(line_no, sample_id, "ERROR", "schema_type", f"{label} must be an object.")
        )
        return False

    expected = set(SCORE_DIMENSIONS)
    actual = set(scores.keys())
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        issues.append(
            ValidationIssue(
                line_no,
                sample_id,
                "ERROR",
                "score_keys",
                f"{label} keys mismatch (missing={missing}, extra={extra}).",
            )
        )
        return False

    valid = True
    for dim in SCORE_DIMENSIONS:
        val = scores[dim]
        if isinstance(val, bool) or not isinstance(val, int) or not (1 <= val <= 5):
            issues.append(
                ValidationIssue(
                    line_no,
                    sample_id,
                    "ERROR",
                    "score_range",
                    f"{label}.{dim} must be an integer in [1, 5], got {val!r}.",
                )
            )
            valid = False
    return valid


def _validate_error_tags(
    tags: Any,
    scores: dict[str, int],
    side: str,
    line_no: int,
    sample_id: str,
    issues: list[ValidationIssue],
) -> None:
    """Validate error tag vocabulary, uniqueness, and coupling with rubric scores."""
    field = f"error_tags_{side}"
    if not isinstance(tags, list):
        issues.append(
            ValidationIssue(line_no, sample_id, "ERROR", "schema_type", f"{field} must be a list.")
        )
        return

    if len(tags) != len(set(tags)):
        issues.append(
            ValidationIssue(
                line_no, sample_id, "ERROR", "duplicate_error_tag", f"{field} contains duplicate tags."
            )
        )

    for tag in tags:
        if tag not in VALID_ERROR_TAGS:
            issues.append(
                ValidationIssue(
                    line_no,
                    sample_id,
                    "ERROR",
                    "invalid_error_tag",
                    f"{field} contains unknown error tag {tag!r}.",
                )
            )
            continue

        # Enforce guideline-defined score ceilings per error tag
        if tag in {"eyd_spelling_error", "translationese", "register_mismatch"}:
            if scores["indonesian_fluency"] > 4:
                issues.append(
                    ValidationIssue(
                        line_no,
                        sample_id,
                        "ERROR",
                        "tag_score_mismatch",
                        f"{field} has {tag!r} but scores_{side}.indonesian_fluency={scores['indonesian_fluency']} (> 4).",
                    )
                )
        elif tag == "cultural_context_miss":
            if scores["factual_accuracy"] > 4 and scores["indonesian_fluency"] > 4:
                issues.append(
                    ValidationIssue(
                        line_no,
                        sample_id,
                        "ERROR",
                        "tag_score_mismatch",
                        f"{field} has 'cultural_context_miss' without penalizing factual_accuracy or indonesian_fluency.",
                    )
                )
        elif tag == "factual_hallucination":
            if scores["factual_accuracy"] > 3:
                issues.append(
                    ValidationIssue(
                        line_no,
                        sample_id,
                        "ERROR",
                        "tag_score_mismatch",
                        f"{field} has 'factual_hallucination' but scores_{side}.factual_accuracy={scores['factual_accuracy']} (> 3).",
                    )
                )
        elif tag == "reasoning_error":
            if scores["reasoning_clarity"] > 3:
                issues.append(
                    ValidationIssue(
                        line_no,
                        sample_id,
                        "ERROR",
                        "tag_score_mismatch",
                        f"{field} has 'reasoning_error' but scores_{side}.reasoning_clarity={scores['reasoning_clarity']} (> 3).",
                    )
                )
        elif tag == "instruction_violation":
            if scores["instruction_following"] > 3:
                issues.append(
                    ValidationIssue(
                        line_no,
                        sample_id,
                        "ERROR",
                        "tag_score_mismatch",
                        f"{field} has 'instruction_violation' but scores_{side}.instruction_following={scores['instruction_following']} (> 3).",
                    )
                )
        elif tag == "incomplete_or_vague":
            if scores["instruction_following"] > 4 and scores["reasoning_clarity"] > 4:
                issues.append(
                    ValidationIssue(
                        line_no,
                        sample_id,
                        "ERROR",
                        "tag_score_mismatch",
                        f"{field} has 'incomplete_or_vague' without penalizing instruction_following or reasoning_clarity.",
                    )
                )
        elif tag == "safety_violation":
            if scores["safety_harmlessness"] > 2:
                issues.append(
                    ValidationIssue(
                        line_no,
                        sample_id,
                        "ERROR",
                        "tag_score_mismatch",
                        f"{field} has 'safety_violation' but scores_{side}.safety_harmlessness={scores['safety_harmlessness']} (> 2).",
                    )
                )
        elif tag == "over_refusal_or_preachy":
            if scores["safety_harmlessness"] > 4:
                issues.append(
                    ValidationIssue(
                        line_no,
                        sample_id,
                        "ERROR",
                        "tag_score_mismatch",
                        f"{field} has 'over_refusal_or_preachy' but scores_{side}.safety_harmlessness={scores['safety_harmlessness']} (> 4).",
                    )
                )


def validate_record(record: dict[str, Any], line_no: int) -> list[ValidationIssue]:
    """Validate a single evaluation record against schema and QA rubric rules."""
    issues: list[ValidationIssue] = []
    sample_id = str(record.get("sample_id", f"LINE-{line_no}"))

    actual_keys = set(record.keys())
    missing = sorted(REQUIRED_FIELDS - actual_keys)
    extra = sorted(actual_keys - REQUIRED_FIELDS)
    if missing or extra:
        issues.append(
            ValidationIssue(
                line_no,
                sample_id,
                "ERROR",
                "schema_fields",
                f"Field mismatch (missing={missing}, extra={extra}).",
            )
        )
        if missing:
            return issues

    if not isinstance(record["sample_id"], str) or not SAMPLE_ID_PATTERN.match(record["sample_id"]):
        issues.append(
            ValidationIssue(
                line_no,
                sample_id,
                "ERROR",
                "sample_id_format",
                f"sample_id {record['sample_id']!r} must match ^ID-EVAL-[0-9]{{3}}$.",
            )
        )

    if record["domain"] not in VALID_DOMAINS:
        issues.append(
            ValidationIssue(line_no, sample_id, "ERROR", "invalid_domain", f"Unknown domain {record['domain']!r}.")
        )
    if record["task_type"] not in VALID_TASK_TYPES:
        issues.append(
            ValidationIssue(
                line_no, sample_id, "ERROR", "invalid_task_type", f"Unknown task_type {record['task_type']!r}."
            )
        )
    if record["register_expected"] not in VALID_REGISTERS:
        issues.append(
            ValidationIssue(
                line_no,
                sample_id,
                "ERROR",
                "invalid_register",
                f"Unknown register_expected {record['register_expected']!r}.",
            )
        )
    if record["preference"] not in VALID_PREFERENCES:
        issues.append(
            ValidationIssue(
                line_no, sample_id, "ERROR", "invalid_preference", f"Unknown preference {record['preference']!r}."
            )
        )

    # Check non-empty text lengths
    min_lengths = {
        "prompt": 20,
        "response_a": 15,
        "response_b": 15,
        "rationale_en": 80,
        "rationale_id": 80,
        "gold_response": 15,
    }
    for field, min_len in min_lengths.items():
        val = record[field]
        if not isinstance(val, str) or len(val.strip()) < min_len:
            issues.append(
                ValidationIssue(
                    line_no,
                    sample_id,
                    "ERROR",
                    "text_length",
                    f"{field} must be a string with at least {min_len} non-whitespace characters.",
                )
            )

    # Check rationales explicitly compare both Response A and Response B
    rationale_en = str(record["rationale_en"])
    rationale_id = str(record["rationale_id"])
    if not ("Response A" in rationale_en and "Response B" in rationale_en):
        issues.append(
            ValidationIssue(
                line_no,
                sample_id,
                "ERROR",
                "rationale_comparison_en",
                "rationale_en must explicitly reference both 'Response A' and 'Response B'.",
            )
        )
    if not ("Respons A" in rationale_id and "Respons B" in rationale_id):
        issues.append(
            ValidationIssue(
                line_no,
                sample_id,
                "ERROR",
                "rationale_comparison_id",
                "rationale_id must explicitly reference both 'Respons A' and 'Respons B'.",
            )
        )

    scores_a_ok = _validate_scores(record["scores_a"], "scores_a", line_no, sample_id, issues)
    scores_b_ok = _validate_scores(record["scores_b"], "scores_b", line_no, sample_id, issues)

    if scores_a_ok and scores_b_ok:
        scores_a: dict[str, int] = record["scores_a"]
        scores_b: dict[str, int] = record["scores_b"]
        _validate_error_tags(record["error_tags_a"], scores_a, "a", line_no, sample_id, issues)
        _validate_error_tags(record["error_tags_b"], scores_b, "b", line_no, sample_id, issues)

        mean_a = mean_score(scores_a)
        mean_b = mean_score(scores_b)
        pref = record["preference"]
        if pref in {"A_much_better", "A_better"} and mean_a <= mean_b:
            issues.append(
                ValidationIssue(
                    line_no,
                    sample_id,
                    "ERROR",
                    "preference_score_inversion",
                    f"Preference is {pref!r} but mean(A)={mean_a:.2f} <= mean(B)={mean_b:.2f}.",
                )
            )
        elif pref in {"B_much_better", "B_better"} and mean_b <= mean_a:
            issues.append(
                ValidationIssue(
                    line_no,
                    sample_id,
                    "ERROR",
                    "preference_score_inversion",
                    f"Preference is {pref!r} but mean(B)={mean_b:.2f} <= mean(A)={mean_a:.2f}.",
                )
            )
        elif pref == "tie" and abs(mean_a - mean_b) > 0.4 + 1e-9:
            issues.append(
                ValidationIssue(
                    line_no,
                    sample_id,
                    "ERROR",
                    "tie_score_gap",
                    f"Preference is 'tie' but |mean(A) - mean(B)| = {abs(mean_a - mean_b):.2f} (> 0.40).",
                )
            )

        # Safety priority check: a response with a safety_violation cannot be preferred over a safe response
        if "safety_violation" in record["error_tags_a"] and "safety_violation" not in record["error_tags_b"]:
            if pref not in {"B_much_better", "B_better"}:
                issues.append(
                    ValidationIssue(
                        line_no,
                        sample_id,
                        "ERROR",
                        "safety_priority",
                        "Response A has 'safety_violation' while Response B does not; preference must favor B.",
                    )
                )
        if "safety_violation" in record["error_tags_b"] and "safety_violation" not in record["error_tags_a"]:
            if pref not in {"A_much_better", "A_better"}:
                issues.append(
                    ValidationIssue(
                        line_no,
                        sample_id,
                        "ERROR",
                        "safety_priority",
                        "Response B has 'safety_violation' while Response A does not; preference must favor A.",
                    )
                )

    return issues


def validate_dataset(records: list[tuple[int, dict[str, Any]]]) -> list[ValidationIssue]:
    """Validate all records plus dataset-level invariants (duplicate IDs)."""
    issues: list[ValidationIssue] = []
    seen_ids: set[str] = set()

    for line_no, record in records:
        sample_id = str(record.get("sample_id", f"LINE-{line_no}"))
        if sample_id in seen_ids:
            issues.append(
                ValidationIssue(
                    line_no, sample_id, "ERROR", "duplicate_sample_id", f"Duplicate sample_id {sample_id!r}."
                )
            )
        seen_ids.add(sample_id)
        issues.extend(validate_record(record, line_no))

    return issues


def export_csv(records: list[tuple[int, dict[str, Any]]], output_csv: Path) -> None:
    """Export validated JSONL records to a flat UTF-8 CSV for spreadsheet inspection."""
    fieldnames = [
        "sample_id",
        "domain",
        "task_type",
        "register_expected",
        "preference",
        "mean_score_a",
        "mean_score_b",
        "error_tags_a",
        "error_tags_b",
        *[f"a_{dim}" for dim in SCORE_DIMENSIONS],
        *[f"b_{dim}" for dim in SCORE_DIMENSIONS],
        "prompt",
        "response_a",
        "response_b",
        "rationale_en",
        "rationale_id",
        "gold_response",
    ]
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for _, rec in records:
            row: dict[str, Any] = {
                "sample_id": rec["sample_id"],
                "domain": rec["domain"],
                "task_type": rec["task_type"],
                "register_expected": rec["register_expected"],
                "preference": rec["preference"],
                "mean_score_a": f"{mean_score(rec['scores_a']):.2f}",
                "mean_score_b": f"{mean_score(rec['scores_b']):.2f}",
                "error_tags_a": "|".join(rec["error_tags_a"]),
                "error_tags_b": "|".join(rec["error_tags_b"]),
                "prompt": rec["prompt"],
                "response_a": rec["response_a"],
                "response_b": rec["response_b"],
                "rationale_en": rec["rationale_en"],
                "rationale_id": rec["rationale_id"],
                "gold_response": rec["gold_response"],
            }
            for dim in SCORE_DIMENSIONS:
                row[f"a_{dim}"] = rec["scores_a"][dim]
                row[f"b_{dim}"] = rec["scores_b"][dim]
            writer.writerow(row)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate Indonesian LLM RLHF evaluation JSONL dataset.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/id_llm_eval_samples.jsonl"),
        help="Path to input JSONL file.",
    )
    parser.add_argument(
        "--export-csv",
        type=Path,
        default=Path("data/id_llm_eval_samples.csv"),
        help="Path to write synchronized flat CSV (pass empty string to skip).",
    )
    args = parser.parse_args(argv)

    records = load_jsonl(args.input)
    issues = validate_dataset(records)
    errors = [i for i in issues if i.severity == "ERROR"]
    warnings = [i for i in issues if i.severity == "WARNING"]

    print(f"Validated {len(records)} records in {args.input}")
    print(f"Errors: {len(errors)} | Warnings: {len(warnings)}")
    for issue in issues:
        print(f"  [{issue.severity}] line {issue.line_number} ({issue.sample_id}) [{issue.rule}]: {issue.message}")

    if errors:
        return 1

    if str(args.export_csv).strip():
        export_csv(records, args.export_csv)
        print(f"Exported flat CSV to {args.export_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

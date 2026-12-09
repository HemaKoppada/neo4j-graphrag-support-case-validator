from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

REQUIRED_CASE_FIELDS = (
    "id",
    "casenumber",
    "status",
    "subject",
    "description",
    "issue_plain_text",
    "root_cause",
    "resolution_plain_text",
    "createddate",
)
VALID_STATUSES = {"Open", "In Progress", "Closed"}
NULL_TEXT_VALUES = {"null", "none", "n/a", "na"}
def _is_missing_optional(value: Any) -> bool:
    return (
        value is None
        or value == ""
        or value == []
        or value == {}
        or (
            isinstance(value, str)
            and value.strip().lower() in NULL_TEXT_VALUES
        )
    )


def _collect_missing_values(
    value: Any,
    path: str,
    counts: Counter[str],
    marker_styles: Counter[str],
) -> None:
    if value is None:
        counts[path] += 1
        marker_styles["python_null"] += 1
        return
    if isinstance(value, str) and value.strip().lower() in NULL_TEXT_VALUES:
        counts[path] += 1
        marker_styles["literal_null_text"] += 1
        return
    if value == "":
        counts[path] += 1
        marker_styles["empty_string"] += 1
        return
    if value == []:
        counts[path] += 1
        marker_styles["empty_list"] += 1
        return
    if value == {}:
        counts[path] += 1
        marker_styles["empty_object"] += 1
        return
    if isinstance(value, dict):
        for key, child in value.items():
            _collect_missing_values(child, f"{path}.{key}", counts, marker_styles)
    elif isinstance(value, list):
        for child in value:
            _collect_missing_values(child, f"{path}[]", counts, marker_styles)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_number}.")
            cases.append(record)
    return cases


def load_ground_truth(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not {"case_id", "retrieval_eligible"}.issubset(
            reader.fieldnames
        ):
            raise ValueError("Ground truth CSV must include case_id and retrieval_eligible.")
        return list(reader)


def case_validation_errors(case: dict[str, Any]) -> list[str]:
    errors = [
        f"missing_or_invalid_{field}"
        for field in REQUIRED_CASE_FIELDS
        if not isinstance(case.get(field), str)
        or not case[field].strip()
        or case[field].strip().lower() in NULL_TEXT_VALUES
    ]
    if case.get("status") not in VALID_STATUSES:
        errors.append("invalid_status")
    for field in ("createddate", "lastmodifieddate", "systemmodstamp", "closeddate"):
        value = case.get(field)
        if field == "closeddate" and _is_missing_optional(value):
            continue
        if not _is_missing_optional(value):
            try:
                datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            except ValueError:
                errors.append(f"invalid_{field}")
    return errors


def is_eligible_closed_case(
    case: dict[str, Any], ground_truth_row: dict[str, str] | None
) -> bool:
    return (
        not case_validation_errors(case)
        and case.get("status") == "Closed"
        and ground_truth_row is not None
        and ground_truth_row.get("retrieval_eligible") == "Yes"
    )


def stable_case_key(seed: int, cluster_id: str, case_id: str) -> str:
    value = f"{seed}:{cluster_id}:{case_id}".encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def cohort_id(case_ids: Iterable[str]) -> str:
    canonical_ids = "\n".join(sorted(case_ids)).encode("utf-8")
    return hashlib.sha256(canonical_ids).hexdigest()


def build_evidence_text(case: dict[str, Any]) -> str:
    fields = (
        ("Subject", "subject"),
        ("Issue", "issue_plain_text"),
        ("Description", "description"),
        ("Product", "product_hierarchy"),
        ("Error codes", "error_codes"),
        ("Root cause", "root_cause"),
        ("Resolution", "resolution_plain_text"),
    )
    return "\n".join(
        f"{label}: {case[key].strip()}"
        for label, key in fields
        if isinstance(case.get(key), str) and case[key].strip()
    )


def summarize_quality(
    cases: list[dict[str, Any]], ground_truth_rows: list[dict[str, str]]
) -> dict[str, Any]:
    ids = [str(case.get("id", "")).strip() for case in cases]
    case_numbers = [str(case.get("casenumber", "")).strip() for case in cases]
    record_hashes = [
        hashlib.sha256(
            json.dumps(case, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        for case in cases
    ]
    gt_ids = [row.get("case_id", "") for row in ground_truth_rows]
    gt_by_id = {case_id: True for case_id in gt_ids}
    errors = [case_validation_errors(case) for case in cases]
    missing_value_counts: Counter[str] = Counter()
    null_marker_styles: Counter[str] = Counter()
    for case in cases:
        _collect_missing_values(case, "case", missing_value_counts, null_marker_styles)
    top_level_fields = sorted({field for case in cases for field in case})
    return {
        "source_case_count": len(cases),
        "malformed_records": 0,
        "duplicate_case_ids": len(ids) - len(set(ids)),
        "duplicate_case_numbers": len(case_numbers) - len(set(case_numbers)),
        "duplicate_full_records": len(record_hashes) - len(set(record_hashes)),
        "invalid_records": sum(bool(case_errors) for case_errors in errors),
        "validation_error_counts": dict(
            Counter(error for record_errors in errors for error in record_errors)
        ),
        "status_counts": dict(Counter(str(case.get("status")) for case in cases)),
        "missing_or_null_case_counts_by_top_level_field": {
            field: sum(_is_missing_optional(case.get(field)) for case in cases)
            for field in top_level_fields
        },
        "missing_value_occurrences_by_field_path": dict(sorted(missing_value_counts.items())),
        "missing_value_marker_style_counts": dict(null_marker_styles),
        "ground_truth_row_count": len(ground_truth_rows),
        "ground_truth_case_id_duplicates": len(gt_ids) - len(set(gt_ids)),
        "ground_truth_ids_without_cases": len(
            set(gt_by_id) - set(ids)
        ),
        "retrieval_eligible_ground_truth_rows": sum(
            row.get("retrieval_eligible") == "Yes" for row in ground_truth_rows
        ),
    }

from __future__ import annotations

from scripts.build_cohort import select_cohort
from graphrag_support.dataset import case_validation_errors, cohort_id


def make_case(case_id: str) -> dict[str, str]:
    return {
        "id": case_id,
        "casenumber": f"CASE-{case_id}",
        "status": "Closed",
        "subject": "Generated test subject",
        "description": "Generated test description",
        "issue_plain_text": "Generated test issue",
        "root_cause": "Generated test cause",
        "resolution_plain_text": "Generated test resolution",
        "createddate": "2025-01-01 10:00:00",
        "lastmodifieddate": "2025-01-01 11:00:00",
        "systemmodstamp": "2025-01-01 11:00:00",
    }


def test_cohort_selection_is_deterministic_and_cluster_balanced() -> None:
    cases = [make_case(f"c{cluster}-{index}") for cluster in range(2) for index in range(3)]
    ground_truth = [
        {
            "case_id": case["id"],
            "retrieval_eligible": "Yes",
            "problem_cluster_id": case["id"].split("-")[0],
        }
        for case in cases
    ]

    chosen_first, truth_first = select_cohort(cases, ground_truth, target_count=3)
    chosen_again, _ = select_cohort(cases, ground_truth, target_count=3)

    assert [case["id"] for case in chosen_first] == [
        case["id"] for case in chosen_again
    ]
    assert len({case["id"] for case in chosen_first}) == 3
    assert len(truth_first) == 3
    assert len({row["problem_cluster_id"] for row in truth_first}) == 2
    assert cohort_id(case["id"] for case in chosen_first) == cohort_id(
        case["id"] for case in chosen_again
    )


def test_case_validation_rejects_missing_required_fields_and_bad_dates() -> None:
    case = make_case("case-1")
    case["subject"] = ""
    case["createddate"] = "not-a-date"

    errors = case_validation_errors(case)

    assert "missing_or_invalid_subject" in errors
    assert "invalid_createddate" in errors


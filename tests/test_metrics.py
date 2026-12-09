from __future__ import annotations

import pytest

from graphrag_support.metrics import aggregate_micro, score_retrieval


def test_precision_recall_and_f1_use_id_set_intersection() -> None:
    result = score_retrieval(
        retrieved_ids=["A", "C", "C"],
        ground_truth_ids=["A", "B"],
        corpus_ids={"A", "B", "C"},
    )

    assert result["retrieved_count"] == 2
    assert result["available_ground_truth_count"] == 2
    assert result["true_positive_count"] == 1
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(0.5)
    assert result["f1"] == pytest.approx(0.5)


def test_truth_outside_cohort_is_not_scored_as_retrievable() -> None:
    result = score_retrieval(
        retrieved_ids=["A"],
        ground_truth_ids=["outside"],
        corpus_ids={"A", "B"},
    )

    assert result["evaluation_status"] == "no_ground_truth_in_cohort"
    assert result["ground_truth_ids_outside_cohort"] == ["outside"]
    assert result["precision"] is None
    assert result["recall"] is None
    assert result["f1"] is None


def test_empty_retrieval_with_available_truth_scores_zero() -> None:
    result = score_retrieval(
        retrieved_ids=[],
        ground_truth_ids=["A"],
        corpus_ids={"A", "B"},
    )

    assert result["precision"] == 0.0
    assert result["recall"] == 0.0
    assert result["f1"] == 0.0


def test_micro_scores_pool_counts_and_skip_unscored_rows() -> None:
    rows = [
        {
            "evaluation_status": "scored",
            "retrieved_count": 2,
            "available_ground_truth_count": 2,
            "true_positive_count": 1,
        },
        {
            "evaluation_status": "no_ground_truth_in_cohort",
            "retrieved_count": 1,
            "available_ground_truth_count": 0,
            "true_positive_count": 0,
        },
    ]

    result = aggregate_micro(rows)

    assert result["question_count"] == 1
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(0.5)
    assert result["f1"] == pytest.approx(0.5)

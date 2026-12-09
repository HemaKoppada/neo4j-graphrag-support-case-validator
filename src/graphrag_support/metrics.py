from __future__ import annotations

from collections.abc import Iterable
from typing import Any


def score_retrieval(
    retrieved_ids: Iterable[str],
    ground_truth_ids: Iterable[str],
    corpus_ids: set[str],
) -> dict[str, Any]:
    retrieved = set(retrieved_ids) & corpus_ids
    supplied_truth = set(ground_truth_ids)
    relevant = supplied_truth & corpus_ids
    hit_count = len(retrieved & relevant)
    if not relevant:
        precision = recall = f1 = None
        status = "no_ground_truth_in_cohort"
    else:
        precision = hit_count / len(retrieved) if retrieved else 0.0
        recall = hit_count / len(relevant)
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        status = "scored"
    return {
        "retrieved_count": len(retrieved),
        "ground_truth_count": len(supplied_truth),
        "available_ground_truth_count": len(relevant),
        "true_positive_count": hit_count,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "evaluation_status": status,
        "ground_truth_ids_outside_cohort": sorted(supplied_truth - corpus_ids),
    }


def aggregate_micro(rows: list[dict[str, Any]]) -> dict[str, float | int | None]:
    scored = [row for row in rows if row["evaluation_status"] == "scored"]
    retrieved_count = sum(row["retrieved_count"] for row in scored)
    relevant_count = sum(row["available_ground_truth_count"] for row in scored)
    hits = sum(row["true_positive_count"] for row in scored)
    if not scored:
        return {
            "question_count": 0,
            "precision": None,
            "recall": None,
            "f1": None,
        }
    precision = hits / retrieved_count if retrieved_count else 0.0
    recall = hits / relevant_count if relevant_count else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "question_count": len(scored),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }

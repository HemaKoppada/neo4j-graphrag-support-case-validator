from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from graphrag_support.dataset import (  # noqa: E402
    case_validation_errors,
    cohort_id,
    is_eligible_closed_case,
    load_ground_truth,
    load_jsonl,
    stable_case_key,
    summarize_quality,
)

SEED = 20260807
TARGET_COUNT = 5000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_cohort(
    cases: list[dict[str, Any]],
    truth_rows: list[dict[str, str]],
    target_count: int = TARGET_COUNT,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    ids = [str(case.get("id", "")).strip() for case in cases]
    case_numbers = [str(case.get("casenumber", "")).strip() for case in cases]
    if len(ids) != len(set(ids)) or len(case_numbers) != len(set(case_numbers)):
        raise ValueError("Source cases contain duplicate IDs or case numbers.")

    truth_by_id: dict[str, dict[str, str]] = {}
    for row in truth_rows:
        case_id = (row.get("case_id") or "").strip()
        if not case_id or case_id in truth_by_id:
            raise ValueError("Ground truth contains a missing or duplicate case_id.")
        truth_by_id[case_id] = row

    cases_by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        case_id = str(case["id"]).strip()
        truth = truth_by_id.get(case_id)
        if is_eligible_closed_case(case, truth):
            cluster_id = (truth.get("problem_cluster_id") or "").strip()
            if not cluster_id:
                raise ValueError(f"Eligible case {case_id} has no problem_cluster_id.")
            cases_by_cluster[cluster_id].append(case)

    if sum(map(len, cases_by_cluster.values())) < target_count:
        raise ValueError(
            f"Only {sum(map(len, cases_by_cluster.values()))} valid eligible cases "
            f"are available; {target_count} are required."
        )

    cluster_ids = sorted(cases_by_cluster)
    for cluster_id in cluster_ids:
        cases_by_cluster[cluster_id].sort(
            key=lambda case: stable_case_key(SEED, cluster_id, str(case["id"]))
        )

    chosen: list[dict[str, Any]] = []
    round_index = 0
    while len(chosen) < target_count:
        added = False
        for cluster_id in cluster_ids:
            cluster_cases = cases_by_cluster[cluster_id]
            if round_index < len(cluster_cases):
                chosen.append(cluster_cases[round_index])
                added = True
                if len(chosen) == target_count:
                    break
        if not added:
            raise RuntimeError("Unable to fill the approved cohort size.")
        round_index += 1

    chosen_ids = {str(case["id"]) for case in chosen}
    chosen_truth = [row for row in truth_rows if row["case_id"] in chosen_ids]
    if len(chosen_truth) != target_count:
        raise ValueError("Selected cases could not be matched one-to-one with ground truth.")
    return chosen, chosen_truth


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
            file.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create the fixed, deterministic 5,000-case retrieval cohort."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Folder containing all_cases.jsonl and ground_truth.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data",
    )
    args = parser.parse_args()
    source_cases_path = args.input_dir / "all_cases.jsonl"
    source_truth_path = args.input_dir / "ground_truth.csv"
    if not source_cases_path.is_file() or not source_truth_path.is_file():
        raise FileNotFoundError(
            "Expected all_cases.jsonl and ground_truth.csv in --input-dir."
        )

    cases = load_jsonl(source_cases_path)
    truth_rows = load_ground_truth(source_truth_path)
    source_quality = summarize_quality(cases, truth_rows)
    if source_quality["ground_truth_case_id_duplicates"]:
        raise ValueError("Ground truth case IDs are not unique.")
    if source_quality["ground_truth_ids_without_cases"]:
        raise ValueError("Ground truth contains case IDs not found in the source cases.")

    selected_cases, selected_truth = select_cohort(cases, truth_rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cases_path = args.output_dir / "selected_cases.jsonl"
    truth_path = args.output_dir / "selected_ground_truth.csv"
    ids_path = args.output_dir / "selected_case_ids.txt"
    report_path = args.output_dir / "data_quality_report.json"
    manifest_path = args.output_dir / "cohort_manifest.json"

    selected_ids = [str(case["id"]) for case in selected_cases]
    write_jsonl(cases_path, selected_cases)
    with truth_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(selected_truth[0]))
        writer.writeheader()
        writer.writerows(selected_truth)
    ids_path.write_text("\n".join(sorted(selected_ids)) + "\n", encoding="utf-8")

    selected_clusters = Counter(
        row["problem_cluster_id"] for row in selected_truth
    )
    report = {
        "selection_policy": (
            "Valid Closed cases with retrieval_eligible=Yes; deterministic "
            "round-robin by problem cluster, with SHA-256 seeded ordering."
        ),
        "source_quality": source_quality,
        "selected_cohort_quality": summarize_quality(selected_cases, selected_truth),
        "selected_case_count": len(selected_cases),
        "selected_ground_truth_count": len(selected_truth),
        "selected_cluster_count": len(selected_clusters),
        "selected_cases_per_cluster": {
            "minimum": min(selected_clusters.values()),
            "maximum": max(selected_clusters.values()),
        },
        "cohort_id": cohort_id(selected_ids),
    }
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    manifest = {
        "dataset_name": "GraphRAG Support Case Assistant selected cohort",
        "selection_seed": SEED,
        "target_case_count": TARGET_COUNT,
        "selected_case_count": len(selected_cases),
        "selected_ground_truth_count": len(selected_truth),
        "selected_case_ids_sha256": cohort_id(selected_ids),
        "cohort_id": cohort_id(selected_ids),
        "selected_cases_sha256": sha256_file(cases_path),
        "selected_ground_truth_sha256": sha256_file(truth_path),
        "source_case_count": len(cases),
        "source_ground_truth_count": len(truth_rows),
        "source_cases_sha256": sha256_file(source_cases_path),
        "source_ground_truth_sha256": sha256_file(source_truth_path),
        "selected_cluster_count": len(selected_clusters),
        "selected_cases_per_cluster": {
            "minimum": min(selected_clusters.values()),
            "maximum": max(selected_clusters.values()),
        },
        "source_data_is_not_copied_into_cohort": True,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "selected_cases": len(selected_cases),
                "selected_ground_truth_rows": len(selected_truth),
                "selected_clusters": len(selected_clusters),
                "cases_per_cluster": report["selected_cases_per_cluster"],
                "cohort_id": manifest["cohort_id"],
                "data_dir": str(args.output_dir.resolve()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

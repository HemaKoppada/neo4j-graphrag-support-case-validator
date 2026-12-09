from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from graphrag_support.config import Settings  # noqa: E402
from graphrag_support.dataset import (  # noqa: E402
    build_evidence_text,
    cohort_id,
    load_jsonl,
)
from graphrag_support.gemini_client import GeminiClient  # noqa: E402
from graphrag_support.neo4j_store import Neo4jStore  # noqa: E402

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def verify_dataset_files() -> tuple[list[dict], str]:
    manifest_path = DATA_DIR / "cohort_manifest.json"
    cases_path = DATA_DIR / "selected_cases.jsonl"
    if not manifest_path.is_file() or not cases_path.is_file():
        raise FileNotFoundError(
            "The selected cohort is missing. Run scripts/build_cohort.py first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = load_jsonl(cases_path)
    ids = [str(case["id"]) for case in cases]
    actual_cohort_id = cohort_id(ids)
    cases_hash = hashlib.sha256(cases_path.read_bytes()).hexdigest()
    if len(cases) != 5000 or len(set(ids)) != 5000:
        raise ValueError("Selected cohort must contain exactly 5,000 unique cases.")
    if manifest.get("cohort_id") != actual_cohort_id:
        raise ValueError("Selected-case IDs do not match the cohort manifest.")
    if manifest.get("selected_cases_sha256") != cases_hash:
        raise ValueError("Selected cases do not match the cohort manifest checksum.")
    return cases, actual_cohort_id


def main() -> None:
    cases, cohort = verify_dataset_files()
    settings = Settings.from_env()
    settings.require_neo4j()
    gemini = GeminiClient(settings)
    texts = [build_evidence_text(case) for case in cases]
    store = Neo4jStore(settings, cohort)
    try:
        store.verify_connectivity()
        store.ensure_schema()
        embeddings: list[list[float]] = []
        batch_size = 32
        for start in range(0, len(texts), batch_size):
            embeddings.extend(
                gemini.embed_documents(texts[start : start + batch_size])
            )
            print(f"Embedded {len(embeddings)}/{len(cases)} cases.")
            time.sleep(0.1)
        if len(embeddings) != len(cases):
            raise RuntimeError("Embedding count does not match the selected case count.")
        store.upsert_cases(cases, texts, embeddings)
        store.wait_for_vector_index()
        verified_count = store.verify_cohort(set(str(case["id"]) for case in cases))
        print(
            json.dumps(
                {
                    "neo4j_database": settings.neo4j_database,
                    "cohort_id": cohort,
                    "verified_case_count": verified_count,
                    "status": "verified",
                },
                indent=2,
            )
        )
    finally:
        store.close()


if __name__ == "__main__":
    main()

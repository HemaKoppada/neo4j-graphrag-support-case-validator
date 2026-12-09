from __future__ import annotations

import io
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from neo4j.exceptions import Neo4jError

PROJECT_ROOT = Path(__file__).resolve().parent
SOURCE_DIR = PROJECT_ROOT / "src"
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

from graphrag_support.config import Settings
from graphrag_support.dataset import cohort_id, load_ground_truth, load_jsonl
from graphrag_support.gemini_client import GeminiClient
from graphrag_support.metrics import aggregate_micro, score_retrieval
from graphrag_support.neo4j_store import Neo4jStore

DATA_DIR = PROJECT_ROOT / "data"
EXPECTED_CASE_COUNT = 5000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@st.cache_data
def load_selected_data() -> tuple[list[dict[str, Any]], list[dict[str, str]], dict, dict]:
    cases_path = DATA_DIR / "selected_cases.jsonl"
    truth_path = DATA_DIR / "selected_ground_truth.csv"
    report_path = DATA_DIR / "data_quality_report.json"
    manifest_path = DATA_DIR / "cohort_manifest.json"
    missing = [
        path.name
        for path in (cases_path, truth_path, report_path, manifest_path)
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Required cohort files are missing: "
            + ", ".join(missing)
            + ". Run scripts/build_cohort.py."
        )
    cases = load_jsonl(cases_path)
    ground_truth = load_ground_truth(truth_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ids = [str(case.get("id", "")) for case in cases]
    if len(cases) != EXPECTED_CASE_COUNT or len(set(ids)) != EXPECTED_CASE_COUNT:
        raise ValueError("The selected dataset must contain exactly 5,000 unique cases.")
    if cohort_id(ids) != manifest.get("cohort_id"):
        raise ValueError("Selected case IDs do not match the cohort manifest.")
    if sha256_file(cases_path) != manifest.get("selected_cases_sha256"):
        raise ValueError("Selected case content does not match the cohort manifest.")
    if sha256_file(truth_path) != manifest.get("selected_ground_truth_sha256"):
        raise ValueError("Selected ground truth does not match the cohort manifest.")
    if {row.get("case_id") for row in ground_truth} != set(ids):
        raise ValueError("Selected ground-truth rows do not match the selected cases.")
    return cases, ground_truth, report, manifest


@st.cache_resource
def get_gemini_client(
    api_key: str, generation_model: str, embedding_model: str, dimensions: int
) -> GeminiClient:
    settings = Settings(
        gemini_api_key=api_key,
        generation_model=generation_model,
        embedding_model=embedding_model,
        embedding_dimensions=dimensions,
        neo4j_uri=None,
        neo4j_username=None,
        neo4j_password=None,
        neo4j_database="neo4j",
    )
    return GeminiClient(settings)


@st.cache_resource
def get_neo4j_store(
    uri: str,
    username: str,
    password: str,
    database: str,
    dimensions: int,
    cohort: str,
) -> Neo4jStore:
    settings = Settings(
        gemini_api_key=None,
        generation_model="",
        embedding_model="",
        embedding_dimensions=dimensions,
        neo4j_uri=uri,
        neo4j_username=username,
        neo4j_password=password,
        neo4j_database=database,
    )
    return Neo4jStore(settings, cohort)


def make_store(settings: Settings, cohort: str) -> Neo4jStore:
    uri, username, password = settings.require_neo4j()
    return get_neo4j_store(
        uri,
        username,
        password,
        settings.neo4j_database,
        settings.embedding_dimensions,
        cohort,
    )


def render_case_evidence(case: dict[str, Any]) -> None:
    score = case["score"]
    score_text = f"{score:.4f}" if score is not None else "graph-linked"
    st.markdown(
        f"**Case `{case['case_id']}`** · {case['retrieval_method']} · "
        f"score: {score_text}"
    )
    st.caption(
        f"{case['case_number']} · {case['product_family']} / "
        f"{case['product_model']} · {case['issue_category']}"
    )
    st.markdown(f"**Relevant evidence**\n\n{case['evidence_text']}")
    st.markdown(f"**Root cause**\n\n{case['root_cause'] or 'Not recorded'}")
    st.markdown(f"**Resolution**\n\n{case['resolution'] or 'Not recorded'}")


def parse_truth_ids(value: Any) -> list[str]:
    if value is None or pd.isna(value):
        return []
    return [item.strip() for item in str(value).replace(",", "|").replace(";", "|").split("|") if item.strip()]


def evaluation_input(
    frame: pd.DataFrame, truth_rows: list[dict[str, str]]
) -> list[dict[str, Any]]:
    native_truth = {row["case_id"]: row for row in truth_rows}
    if {"question", "ground_truth_ids"}.issubset(frame.columns):
        records = []
        for row in frame.to_dict(orient="records"):
            question = str(row.get("question") or "").strip()
            if not question:
                raise ValueError("Every CSV row must have a nonempty question.")
            records.append(
                {
                    "question": question,
                    "ground_truth_ids": parse_truth_ids(row.get("ground_truth_ids")),
                    "query_case_id": "",
                }
            )
        return records
    if "case_id" in frame.columns:
        records = []
        for raw_id in frame["case_id"].tolist():
            case_id = str(raw_id).strip()
            truth = native_truth.get(case_id)
            if truth is None:
                raise ValueError(
                    f"case_id {case_id!r} is not in the selected ground-truth subset."
                )
            question = (truth.get("canonical_issue") or "").strip()
            if not question:
                raise ValueError(f"No supplied canonical_issue for case_id {case_id!r}.")
            records.append(
                {
                    "question": question,
                    "ground_truth_ids": parse_truth_ids(truth.get("similar_case_ids")),
                    "query_case_id": case_id,
                }
            )
        return records
    raise ValueError(
        "CSV must contain question and ground_truth_ids columns, or a case_id "
        "column referencing a selected row in the supplied ground truth."
    )


def run_evaluation(
    records: list[dict[str, Any]],
    client: GeminiClient,
    store: Neo4jStore,
    corpus_ids: set[str],
    top_k: int,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    questions = [record["question"] for record in records]
    progress = st.progress(0.0, text="Embedding evaluation questions…")
    vectors: list[list[float]] = []
    batch_size = 32
    for start in range(0, len(questions), batch_size):
        vectors.extend(client.embed_queries(questions[start : start + batch_size]))
        progress.progress(
            min(0.2 + 0.3 * len(vectors) / len(questions), 0.5),
            text=f"Embedded {len(vectors)}/{len(questions)} questions…",
        )
    for index, (record, vector) in enumerate(zip(records, vectors), start=1):
        retrieved = store.retrieve(vector, top_k=top_k)
        score = score_retrieval(
            (case["case_id"] for case in retrieved),
            record["ground_truth_ids"],
            corpus_ids,
        )
        results.append(
            {
                "query_case_id": record["query_case_id"],
                "question": record["question"],
                "retrieved_case_ids": [case["case_id"] for case in retrieved],
                "ground_truth_ids": record["ground_truth_ids"],
                "available_ground_truth_ids": sorted(
                    set(record["ground_truth_ids"]) & corpus_ids
                ),
                "retrieved_evidence": [
                    {
                        "case_id": case["case_id"],
                        "method": case["retrieval_method"],
                        "score": case["score"],
                        "evidence": case["evidence_text"],
                        "root_cause": case["root_cause"],
                        "resolution": case["resolution"],
                    }
                    for case in retrieved
                ],
                **score,
            }
        )
        progress.progress(
            0.5 + 0.5 * index / len(records),
            text=f"Retrieved and scored {index}/{len(records)} questions…",
        )
    progress.empty()
    return results


def results_frame(results: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for result in results:
        row = dict(result)
        for field in (
            "retrieved_case_ids",
            "ground_truth_ids",
            "available_ground_truth_ids",
            "ground_truth_ids_outside_cohort",
            "retrieved_evidence",
        ):
            row[field] = json.dumps(row.get(field, []), ensure_ascii=False)
        rows.append(row)
    return pd.DataFrame(rows)


def show_data_and_neo4j(
    cases: list[dict[str, Any]], report: dict, manifest: dict, settings: Settings
) -> None:
    st.subheader("Selected dataset")
    columns = st.columns(4)
    columns[0].metric("Cases", len(cases))
    columns[1].metric("Unique IDs", len({str(case["id"]) for case in cases}))
    columns[2].metric("Selected clusters", report["selected_cluster_count"])
    columns[3].metric("Invalid selected records", report["selected_cohort_quality"]["invalid_records"])
    st.caption(
        f"Selection: {report['selection_policy']} · cohort `{manifest['cohort_id'][:12]}`"
    )
    st.markdown("**Selected-case quality**")
    st.json(report["selected_cohort_quality"])
    with st.expander("Source audit summary (counts only; source cases are not used by the app)"):
        st.json(report["source_quality"])

    st.subheader("Neo4j status")
    try:
        store = make_store(settings, manifest["cohort_id"])
    except ValueError as exc:
        st.warning(str(exc))
        return
    try:
        store.verify_connectivity()
        actual_ids = set(store.get_cohort_case_ids())
        expected_ids = {str(case["id"]) for case in cases}
        exact_match = actual_ids == expected_ids
        st.metric("Actual selected-cohort nodes", len(actual_ids))
        if exact_match and len(actual_ids) == EXPECTED_CASE_COUNT:
            st.success("Connected. Neo4j contains exactly the selected 5,000 case IDs.")
        else:
            st.error(
                "Connected, but the Neo4j cohort does not exactly match the selected "
                f"dataset (missing={len(expected_ids - actual_ids)}, "
                f"unexpected={len(actual_ids - expected_ids)})."
            )
    except (Neo4jError, OSError, TimeoutError) as exc:
        st.error(f"Neo4j is unavailable: {exc}")


def main() -> None:
    st.set_page_config(
        page_title="GraphRAG Support Case Assistant",
        page_icon="🛠️",
        layout="wide",
    )
    st.title("GraphRAG Support Case Assistant")
    st.caption(
        "Answers are grounded in the fixed, selected 5,000-case Neo4j cohort. "
        "No OpenAI key is used."
    )
    try:
        cases, truth_rows, report, manifest = load_selected_data()
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        st.error(str(exc))
        st.stop()
    settings = Settings.from_env()
    corpus_ids = {str(case["id"]) for case in cases}
    ask_tab, eval_tab, dashboard_tab = st.tabs(
        ["Ask", "Bulk evaluation", "Data & Neo4j dashboard"]
    )

    with ask_tab:
        question = st.text_area("Ask a support question", height=100)
        top_k = st.slider("Vector matches (graph adds same-issue context)", 1, 10, 5)
        if st.button("Search and answer", type="primary", disabled=not question.strip()):
            try:
                gemini = get_gemini_client(
                    settings.require_gemini_key(),
                    settings.generation_model,
                    settings.embedding_model,
                    settings.embedding_dimensions,
                )
                store = make_store(settings, manifest["cohort_id"])
                store.verify_connectivity()
                try:
                    store.verify_cohort(corpus_ids)
                except RuntimeError as exc:
                    st.error(
                        "Neo4j does not contain exactly 5,000 cases for this cohort. "
                        f"{exc} Run scripts/ingest_neo4j.py and verify the database first."
                    )
                else:
                    with st.spinner("Retrieving evidence and generating an answer…"):
                        embedding = gemini.embed_query(question.strip())
                        retrieved = store.retrieve(embedding, top_k=top_k)
                        answer = gemini.answer(question.strip(), retrieved)
                    st.markdown("### Answer")
                    st.write(answer)
                    st.markdown("### Retrieved cases and evidence")
                    if not retrieved:
                        st.info("No cases matched this question in the selected cohort.")
                    for case in retrieved:
                        with st.container(border=True):
                            render_case_evidence(case)
            except (ValueError, Neo4jError, OSError, RuntimeError, TimeoutError) as exc:
                st.error(f"Request failed: {exc}")

    with eval_tab:
        st.markdown(
            "Upload rows with `question,ground_truth_ids` (IDs separated by `|`, "
            "`,` or `;`), or a `case_id` column referencing the supplied selected "
            "ground-truth CSV. For `case_id`, the app uses the source `canonical_issue` "
            "and `similar_case_ids`; it does not create labels."
        )
        template = pd.DataFrame(columns=["question", "ground_truth_ids"])
        st.download_button(
            "Download CSV header template",
            template.to_csv(index=False).encode("utf-8"),
            file_name="evaluation_template.csv",
            mime="text/csv",
        )
        upload = st.file_uploader("Upload evaluation questions", type=["csv"])
        eval_top_k = st.slider(
            "Vector matches per evaluation question (plus graph context)",
            1,
            10,
            5,
            key="eval_top_k",
        )
        if upload is not None:
            try:
                frame = pd.read_csv(upload, dtype=str, keep_default_na=False)
                records = evaluation_input(frame, truth_rows)
                if not records:
                    st.warning("The uploaded CSV contains no questions.")
                elif len(records) > 500:
                    st.error(
                        "Upload at most 500 questions per evaluation run to keep "
                        "Gemini usage bounded."
                    )
                elif st.button("Run bulk retrieval evaluation", type="primary"):
                    try:
                        gemini = get_gemini_client(
                            settings.require_gemini_key(),
                            settings.generation_model,
                            settings.embedding_model,
                            settings.embedding_dimensions,
                        )
                        store = make_store(settings, manifest["cohort_id"])
                        store.verify_connectivity()
                        try:
                            store.verify_cohort(corpus_ids)
                        except RuntimeError as exc:
                            st.error(
                                "Neo4j does not contain exactly the selected 5,000 "
                                f"cases; evaluation was not run. {exc}"
                            )
                        else:
                            results = run_evaluation(
                                records, gemini, store, corpus_ids, eval_top_k
                            )
                            st.session_state["evaluation_results"] = results
                    except (
                        ValueError,
                        Neo4jError,
                        OSError,
                        RuntimeError,
                        TimeoutError,
                    ) as exc:
                        st.error(f"Evaluation failed: {exc}")
            except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as exc:
                st.error(f"Invalid evaluation CSV: {exc}")

        results = st.session_state.get("evaluation_results")
        if results:
            summary = aggregate_micro(results)
            metric_columns = st.columns(4)
            metric_columns[0].metric("Scored questions", summary["question_count"])
            metric_columns[1].metric(
                "Micro precision",
                "N/A" if summary["precision"] is None else f"{summary['precision']:.3f}",
            )
            metric_columns[2].metric(
                "Micro recall",
                "N/A" if summary["recall"] is None else f"{summary['recall']:.3f}",
            )
            metric_columns[3].metric(
                "Micro F1",
                "N/A" if summary["f1"] is None else f"{summary['f1']:.3f}",
            )
            st.caption(
                "Ground-truth IDs outside the selected cohort are excluded from the "
                "relevance denominator and listed per row. Rows with no available "
                "ground-truth IDs are marked unscored (N/A), not treated as misses."
            )
            st.dataframe(results_frame(results), use_container_width=True)
            output = results_frame(results)
            st.download_button(
                "Download evaluation CSV",
                output.to_csv(index=False).encode("utf-8"),
                file_name="evaluation_results.csv",
                mime="text/csv",
            )
            excel = io.BytesIO()
            with pd.ExcelWriter(excel, engine="openpyxl") as writer:
                output.to_excel(writer, index=False, sheet_name="Evaluation")
            st.download_button(
                "Download evaluation Excel",
                excel.getvalue(),
                file_name="evaluation_results.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )

    with dashboard_tab:
        show_data_and_neo4j(cases, report, manifest, settings)


if __name__ == "__main__":
    main()

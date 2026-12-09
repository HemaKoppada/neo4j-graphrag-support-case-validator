from __future__ import annotations

import re
import time
from typing import Any

from neo4j import GraphDatabase, Driver

from graphrag_support.config import Settings


class Neo4jStore:
    def __init__(self, settings: Settings, cohort_id: str):
        uri, username, password = settings.require_neo4j()
        if not re.fullmatch(r"[a-f0-9]{64}", cohort_id):
            raise ValueError("Invalid cohort ID.")
        self.driver: Driver = GraphDatabase.driver(
            uri, auth=(username, password)
        )
        self.database = settings.neo4j_database
        self.cohort_id = cohort_id
        self.case_label = f"SelectedCase_{cohort_id[:12]}"
        self.vector_index = f"selected_case_vector_{cohort_id[:12]}"
        self.dimensions = settings.embedding_dimensions

    def close(self) -> None:
        self.driver.close()

    def verify_connectivity(self) -> None:
        self.driver.verify_connectivity()

    def ensure_schema(self) -> None:
        constraint = (
            "CREATE CONSTRAINT support_case_cohort_case IF NOT EXISTS "
            "FOR (c:SupportCase) REQUIRE (c.cohort_id, c.case_id) IS UNIQUE"
        )
        vector_index = (
            f"CREATE VECTOR INDEX {self.vector_index} IF NOT EXISTS "
            f"FOR (c:{self.case_label}) ON (c.embedding) "
            "OPTIONS {indexConfig: {"
            f"`vector.dimensions`: {self.dimensions}, "
            "`vector.similarity_function`: 'cosine'}}"
        )
        with self.driver.session(database=self.database) as session:
            session.run(constraint).consume()
            session.run(vector_index).consume()

    def wait_for_vector_index(self, timeout_seconds: int = 90) -> None:
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            with self.driver.session(database=self.database) as session:
                record = session.run(
                    "SHOW INDEXES YIELD name, state "
                    "WHERE name = $index_name RETURN state",
                    index_name=self.vector_index,
                ).single()
            if record and record["state"] == "ONLINE":
                return
            time.sleep(2)
        raise TimeoutError(
            f"Neo4j vector index {self.vector_index} did not become ONLINE "
            f"within {timeout_seconds} seconds."
        )

    def upsert_cases(
        self,
        cases: list[dict[str, Any]],
        evidence_texts: list[str],
        embeddings: list[list[float]],
        batch_size: int = 100,
    ) -> None:
        if not (len(cases) == len(evidence_texts) == len(embeddings)):
            raise ValueError("Cases, evidence texts, and embeddings must have equal lengths.")
        query = (
            "UNWIND $rows AS row "
            "MERGE (c:SupportCase {cohort_id: $cohort_id, case_id: row.case_id}) "
            f"SET c:{self.case_label} "
            "SET c.case_number = row.case_number, "
            "c.subject = row.subject, c.issue = row.issue, "
            "c.description = row.description, c.root_cause = row.root_cause, "
            "c.resolution = row.resolution, c.status = row.status, "
            "c.product_family = row.product_family, "
            "c.product_model = row.product_model, "
            "c.issue_category = row.issue_category, "
            "c.evidence_text = row.evidence_text, c.embedding = row.embedding "
            "WITH c, row "
            "MERGE (p:ProductFamily {cohort_id: $cohort_id, name: row.product_family}) "
            "MERGE (c)-[:HAS_PRODUCT]->(p) "
            "MERGE (i:IssueCategory {cohort_id: $cohort_id, name: row.issue_category}) "
            "MERGE (c)-[:HAS_ISSUE]->(i)"
        )
        with self.driver.session(database=self.database) as session:
            for start in range(0, len(cases), batch_size):
                rows = []
                stop = min(start + batch_size, len(cases))
                for case, evidence, embedding in zip(
                    cases[start:stop],
                    evidence_texts[start:stop],
                    embeddings[start:stop],
                ):
                    rows.append(
                        {
                            "case_id": str(case["id"]),
                            "case_number": str(case["casenumber"]),
                            "subject": str(case.get("subject", "")),
                            "issue": str(case.get("issue_plain_text", "")),
                            "description": str(case.get("description", "")),
                            "root_cause": str(case.get("root_cause", "")),
                            "resolution": str(case.get("resolution_plain_text", "")),
                            "status": str(case.get("status", "")),
                            "product_family": str(
                                case.get("product_line")
                                or case.get("product_hierarchy")
                                or "Unknown"
                            ),
                            "product_model": str(
                                case.get("product_series")
                                or case.get("product_number")
                                or "Unknown"
                            ),
                            "issue_category": str(
                                case.get("issue_category")
                                or case.get("issue_type")
                                or "Uncategorized"
                            ),
                            "evidence_text": evidence,
                            "embedding": embedding,
                        }
                    )
                session.run(
                    query, cohort_id=self.cohort_id, rows=rows
                ).consume()

    def get_cohort_case_ids(self) -> list[str]:
        with self.driver.session(database=self.database) as session:
            result = session.run(
                "MATCH (c:SupportCase {cohort_id: $cohort_id}) "
                "RETURN c.case_id AS case_id ORDER BY case_id",
                cohort_id=self.cohort_id,
            )
            return [record["case_id"] for record in result]

    def verify_cohort(self, expected_ids: set[str]) -> int:
        actual_ids = set(self.get_cohort_case_ids())
        if actual_ids != expected_ids:
            missing = len(expected_ids - actual_ids)
            extra = len(actual_ids - expected_ids)
            raise RuntimeError(
                "Neo4j cohort verification failed: "
                f"expected {len(expected_ids)} IDs, found {len(actual_ids)}; "
                f"missing={missing}, unexpected={extra}."
            )
        return len(actual_ids)

    def retrieve(
        self, embedding: list[float], top_k: int = 5
    ) -> list[dict[str, Any]]:
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        query = (
            "CALL db.index.vector.queryNodes($index_name, $top_k, $embedding) "
            "YIELD node, score "
            "OPTIONAL MATCH (node)-[:HAS_ISSUE]->"
            "(issue:IssueCategory {cohort_id: $cohort_id})"
            "<-[:HAS_ISSUE]-(neighbor:SupportCase) "
            "WHERE neighbor.case_id <> node.case_id "
            "WITH node, score, "
            "collect(DISTINCT neighbor)[0..2] AS neighbors "
            "RETURN {case_id: node.case_id, case_number: node.case_number, "
            "subject: node.subject, issue: node.issue, description: node.description, "
            "root_cause: node.root_cause, resolution: node.resolution, "
            "evidence_text: node.evidence_text, product_family: node.product_family, "
            "product_model: node.product_model, issue_category: node.issue_category} "
            "AS seed, score, "
            "[n IN neighbors | {case_id: n.case_id, case_number: n.case_number, "
            "subject: n.subject, issue: n.issue, description: n.description, "
            "root_cause: n.root_cause, resolution: n.resolution, "
            "evidence_text: n.evidence_text, product_family: n.product_family, "
            "product_model: n.product_model, issue_category: n.issue_category}] "
            "AS neighbors "
            "ORDER BY score DESC"
        )
        with self.driver.session(database=self.database) as session:
            records = session.run(
                query,
                index_name=self.vector_index,
                top_k=top_k,
                embedding=embedding,
                cohort_id=self.cohort_id,
            )
            results: list[dict[str, Any]] = []
            result_positions: dict[str, int] = {}
            for record in records:
                seed = dict(record["seed"])
                seed_id = seed["case_id"]
                seed_result = self._result_case(seed, float(record["score"]), "vector")
                if seed_id in result_positions:
                    results[result_positions[seed_id]] = seed_result
                else:
                    result_positions[seed_id] = len(results)
                    results.append(seed_result)
                for neighbor in record["neighbors"]:
                    neighbor_id = neighbor["case_id"]
                    if neighbor_id not in result_positions:
                        result_positions[neighbor_id] = len(results)
                        results.append(
                            self._result_case(dict(neighbor), None, "same_issue_graph")
                        )
        return results

    def cohort_count(self) -> int:
        with self.driver.session(database=self.database) as session:
            record = session.run(
                "MATCH (c:SupportCase {cohort_id: $cohort_id}) "
                "RETURN count(c) AS count",
                cohort_id=self.cohort_id,
            ).single()
        return int(record["count"]) if record else 0

    @staticmethod
    def _result_case(
        case: dict[str, Any], score: float | None, method: str
    ) -> dict[str, Any]:
        return {
            "case_id": str(case["case_id"]),
            "case_number": str(case.get("case_number", "")),
            "score": score,
            "retrieval_method": method,
            "subject": str(case.get("subject", "")),
            "issue": str(case.get("issue", "")),
            "description": str(case.get("description", "")),
            "root_cause": str(case.get("root_cause", "")),
            "resolution": str(case.get("resolution", "")),
            "evidence_text": str(case.get("evidence_text", "")),
            "product_family": str(case.get("product_family", "")),
            "product_model": str(case.get("product_model", "")),
            "issue_category": str(case.get("issue_category", "")),
        }

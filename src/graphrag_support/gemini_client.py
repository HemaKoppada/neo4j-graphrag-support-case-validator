from __future__ import annotations

from typing import Any

from google import genai
from google.genai import types

from graphrag_support.config import Settings


class GeminiClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.client = genai.Client(api_key=settings.require_gemini_key())

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        vectors = self.embed_queries([text])
        return vectors[0]

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_QUERY")

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        if not texts:
            return []
        response = self.client.models.embed_content(
            model=self.settings.embedding_model,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=self.settings.embedding_dimensions,
            ),
        )
        embeddings = response.embeddings or []
        if len(embeddings) != len(texts):
            raise RuntimeError(
                f"Gemini returned {len(embeddings)} embeddings for {len(texts)} texts."
            )
        vectors = [embedding.values for embedding in embeddings]
        if any(vector is None for vector in vectors):
            raise RuntimeError("Gemini returned an embedding without vector values.")
        output = [list(vector) for vector in vectors if vector is not None]
        if any(len(vector) != self.settings.embedding_dimensions for vector in output):
            raise RuntimeError("Gemini returned vectors with an unexpected dimension.")
        return output

    def answer(self, question: str, retrieved_cases: list[dict[str, Any]]) -> str:
        if not retrieved_cases:
            return "No matching cases were retrieved from the selected 5,000-case cohort."
        evidence_blocks = []
        for case in retrieved_cases:
            similarity = (
                f"{case['score']:.4f}"
                if case["score"] is not None
                else "not applicable (graph-linked case)"
            )
            evidence_blocks.append(
                f"Case ID: {case['case_id']}\n"
                f"Retrieval: {case['retrieval_method']}; "
                f"vector similarity: {similarity}\n"
                f"Evidence: {case['evidence_text']}\n"
                f"Root cause: {case['root_cause']}\n"
                f"Resolution: {case['resolution']}"
            )
        evidence = "\n\n".join(evidence_blocks)
        prompt = (
            "Answer the support question using only the supplied case evidence. "
            "Do not invent facts, IDs, causes, or resolutions. If the evidence is "
            "insufficient, say so. Cite supporting case IDs in square brackets.\n\n"
            f"Question:\n{question}\n\nRetrieved case evidence:\n{evidence}"
        )
        response = self.client.models.generate_content(
            model=self.settings.generation_model,
            contents=prompt,
        )
        if not response.text:
            raise RuntimeError("Gemini returned an empty answer.")
        return response.text

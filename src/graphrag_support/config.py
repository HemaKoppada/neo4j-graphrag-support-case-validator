from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str | None
    generation_model: str
    embedding_model: str
    embedding_dimensions: int
    neo4j_uri: str | None
    neo4j_username: str | None
    neo4j_password: str | None
    neo4j_database: str

    @classmethod
    def from_env(cls) -> "Settings":
        dimensions = int(os.getenv("GEMINI_EMBEDDING_DIMENSIONS", "768"))
        if dimensions < 1:
            raise ValueError("GEMINI_EMBEDDING_DIMENSIONS must be a positive integer.")
        return cls(
            gemini_api_key=os.getenv("GEMINI_API_KEY") or None,
            generation_model=os.getenv("GEMINI_GENERATION_MODEL", "gemini-2.5-flash"),
            embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"),
            embedding_dimensions=dimensions,
            neo4j_uri=os.getenv("NEO4J_URI") or None,
            neo4j_username=os.getenv("NEO4J_USERNAME") or None,
            neo4j_password=os.getenv("NEO4J_PASSWORD") or None,
            neo4j_database=os.getenv("NEO4J_DATABASE", "neo4j"),
        )

    def require_gemini_key(self) -> str:
        if not self.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is missing. Add it to the project .env file.")
        return self.gemini_api_key

    def require_neo4j(self) -> tuple[str, str, str]:
        if not self.neo4j_uri or not self.neo4j_username or not self.neo4j_password:
            raise ValueError(
                "Neo4j is not configured. Set NEO4J_URI, NEO4J_USERNAME, and "
                "NEO4J_PASSWORD in the project .env file."
            )
        return self.neo4j_uri, self.neo4j_username, self.neo4j_password

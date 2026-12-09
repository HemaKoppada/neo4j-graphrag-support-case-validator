# GraphRAG Support Case Assistant

A Python/Streamlit support-case assistant using Neo4j vector + graph retrieval and
the Gemini API. It uses no OpenAI API key.

## Fixed dataset and isolation

`data/selected_cases.jsonl` is the one case corpus used for embeddings, Neo4j
ingestion, retrieval, and the application. It contains exactly 5,000 unique,
valid, Closed cases marked retrieval-eligible. `data/selected_ground_truth.csv`
contains only the supplied ground-truth rows corresponding to those selected
case IDs. Original source cases are not copied into the app corpus or loaded to
Neo4j. Evaluation labels that point outside the selected cohort are reported
but excluded from the available-relevance denominator.

The selection is deterministic: valid eligible cases are ordered by a
SHA-256 key derived from seed `20260807`, then selected round-robin across
problem clusters. `data/cohort_manifest.json` records cohort and file hashes;
`data/data_quality_report.json` separates source-audit counts from selected
cohort counts. The audit found no malformed, duplicate, or invalid records.
Optional fields contain null/empty values, including the deliberately mixed
null representations; these are counted rather than treated as invalid cases.
The source files themselves remain unchanged.

To reproduce the selection from the uploaded source folder:

```powershell
python scripts\build_cohort.py --input-dir "C:\path\to\synthetic_support_cases_10k"
```

The folder must contain `all_cases.jsonl` and `ground_truth.csv`. The script
fails instead of silently selecting fewer cases, accepting duplicate IDs, or
using an ineligible record.

## Requirements and credentials

- Python 3.10+
- Neo4j 5.18+ with vector-index support (the included Compose file uses
  Neo4j 5.26 Community)
- A Gemini API key

Create and activate a virtual environment, then install dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The app and command-line scripts add the local `src` package directory to
Python's import path, so editable installation (`pip install -e .`) is not
required.

Copy `.env.example` to `.env` and set `GEMINI_API_KEY`, `NEO4J_PASSWORD`, and
any required Neo4j connection settings. Do not commit `.env`.

For local Neo4j with Docker Compose, set `NEO4J_PASSWORD` in `.env`, then run:

```powershell
docker compose up -d neo4j
```

The default connection is `bolt://localhost:7687`, user `neo4j`, database
`neo4j`. For an existing Neo4j instance, update the corresponding settings in
`.env`.

## Ingest the selected cases

From the project directory, run:

```powershell
python scripts\ingest_neo4j.py
```

The command checks the manifest and cohort hashes, embeds only the selected
5,000 cases using Gemini, creates cohort-scoped Neo4j vector/graph structures,
and verifies that the actual Neo4j case IDs exactly match the cohort. It stops
on missing credentials, a connection error, or a count/ID mismatch. It does
not load the original 10,000 cases.

Re-running ingestion is idempotent for this cohort. The cohort has a dedicated
Neo4j label and index derived from its manifest ID. No existing nodes are
deleted.

## Run the application

```powershell
streamlit run app.py
```

The **Ask** tab retrieves vector matches and expands same-issue graph neighbors.
It displays case IDs, retrieval method, evidence, root cause, and resolution;
Gemini is instructed to answer only from those retrieved cases and cite IDs.
If the cohort is not fully loaded, the app reports that instead of displaying
sample or fabricated retrieval results.

The **Bulk evaluation** tab accepts either:

1. `question,ground_truth_ids` columns, where IDs are separated by `|`, `,`, or
   `;`; or
2. A `case_id` column referencing selected rows from the supplied ground truth.
   In this mode, the app uses the source `canonical_issue` and
   `similar_case_ids` values; it does not create labels.

Evaluation uses set-based ID matching. Precision is hits/retrieved IDs and
recall is hits/available ground-truth IDs. F1 is the harmonic mean. Labels
outside the selected 5,000-case corpus are listed but not counted as
retrievable. Questions with no ground-truth IDs available in the cohort are
marked unscored (N/A), not treated as incorrect. Download results as CSV or
Excel.

The **Data & Neo4j dashboard** reports data-quality counts and verifies the
live Neo4j IDs/count against the selected cohort. A disconnected database is
reported as unavailable; no status is simulated.

## Tests

```powershell
python -m pytest
```

The tests cover deterministic cluster-balanced selection, required-field/date
validation, set-based metrics, and unscored labels outside the retrieval
cohort. They do not call Gemini or require Neo4j credentials.

py -m streamlit run app.py

neo4j database name:: graphrag_intelligence

# RepoLens — GitHub Codebase Intelligence

A Python retrieval-augmented generation (RAG) assistant for exploring public GitHub repositories. Index a repository, ask questions about its implementation, and inspect the retrieved code with commit-pinned file and line citations.

## Quick start

Python 3.11 or 3.12 recommended.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn repolens.app:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000**. Click **Try sample repository** to use the original offline checkout-service demo, or enter a public repository URL and click **Index repository**.

For generated answers, obtain a Gemini API key from Google AI Studio and enter it in the UI, or set the environment variable before running the app:

```bash
export GEMINI_API_KEY="your-key"
```

The UI labels the no-key fallback as **Extractive answer**: it selects matching implementation excerpts and docstrings instead of generating an explanation. Enter a compatible Gemini model ID if the default is unavailable. Selected excerpts and questions are transmitted to Gemini when generation is enabled. Do not send confidential code.

### Optional dense semantic search

```bash
pip install -r requirements-dense.txt
```

Select **Semantic embeddings + FAISS** before indexing. The first use downloads the MiniLM model if not cached. This adds sentence embeddings and exact cosine similarity search to the local TF-IDF retrieval. The default mode requires no external model or API key and uses word and character TF-IDF vectors.

## Architecture

```mermaid
flowchart LR
  A[Public GitHub URL] --> B[Resolve commit + bounded ZIP fetch]
  B --> C[Filter source files]
  C --> D[AST-aware Python / overlapping chunks]
  D --> E[Word + character TF-IDF vectors]
  D --> F[Optional MiniLM + FAISS]
  Q[Question] --> G[Rank and deduplicate chunks]
  E --> G
  F --> G
  G --> H[Evidence context]
  H --> I[Gemini generation]
  H --> J[Extractive answer]
  I --> K[Answer and source citations]
  J --> K
```

## Implementation

- **Ingestion:** resolve the current commit SHA through GitHub REST, fetch a bounded ZIP archive, select permitted text formats, reject suspicious paths, skip obvious secret files, and never extract or execute repository code.
- **Chunking:** top-level Python AST declarations with line-preserving windows; overlapping 65-line windows for other files.
- **Retrieval:** word/bigram and character n-gram TF-IDF cosine similarity, with optional MiniLM embeddings and FAISS inner product. Remove redundant overlapping chunks and reject very low-scoring results.
- **Grounded generation:** pass indexed excerpts with numbered citations and instruct Gemini to ignore instructions in repository content. Validate that generated citation IDs exist. Fall back to extractive answers if generation fails.
- **Frontend:** responsive FastAPI-served browser interface with index stats, example questions, retrieval scores and expandable code evidence.
- **API:** interactive OpenAPI documentation at `/docs`; `POST /api/index`, `POST /api/ask`, and `GET /api/health`.
- **Bounded storage:** most recent three indexes in process memory; random index identifiers; no API keys written to disk.

## Tests and evaluation

```bash
pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
python -m scripts.evaluate
```

Tests cover validation, archive filtering, chunk line ranges, lexical retrieval, mocked GitHub archive ingestion, mocked Gemini generation and invalid citations, and FastAPI request flows.

The benchmark uses six hand-written questions against the bundled original sample, measuring Hit@1, Hit@3 and MRR@3. The current run achieved Hit@1 = 6/6, Hit@3 = 6/6 and MRR@3 = 1.0; see evaluation.json. This is a small smoke benchmark, not a generalizable estimate of answer accuracy. Live GitHub ingestion, live Gemini output and optional dense embeddings require network/model access; tests use mocks for external service calls.

## Docker

```bash
docker build -t repolens .
docker run --rm -p 127.0.0.1:8000:8000 repolens
```

## Limitations

Designed as a local portfolio MVP. Only public repository roots are accepted; branch-specific indexing, private repositories, cross-file dependency graphs, auth and persistent indexes are not implemented. Limits: 25 MiB compressed archive, 400 eligible files, 4 MB text, 2,500 chunks. Large repositories may be partially indexed. Retrieval scores are similarity scores, not confidence probabilities. Citation validation checks reference IDs but cannot prove every generated statement is supported. Secret detection is heuristic and prompt injection defenses are best-effort. Do not expose this application publicly without authentication, rate limits, stronger secret scanning, isolation and monitoring. Gemini can charge depending on your API plan.

## Suggested demo

1. Index the sample repository.
2. Ask “How are discounts calculated?”
3. Open the cited cart implementation and verify the line range.
4. Ask “How does reserve_stock validate inventory?”
5. Ask an unrelated question to demonstrate evidence rejection.
6. Optionally configure Gemini and ask how the checkout modules work together.

## Project structure

```
repolens/
  core.py          # retrieval pipeline
  answers.py       # grounded generation
  app.py           # API
  static/          # HTML, CSS and JS
  sample/          # offline demo repository
scripts/evaluate.py
tests/test_repolens.py
```

## If GitHub indexing fails

Check the error under the repository controls. If the network blocks GitHub's API or archive host, download the public repository through GitHub's **Code → Download ZIP** menu and select **Import GitHub ZIP**. Use the original GitHub archive (up to 25 MiB). Imported archives show local file and line references without remote links. As with any repository, configured Gemini generation sends retrieved excerpts to Google.

Changing the repository or search mode clears the previous index from the interface. Ask becomes available after indexing succeeds.

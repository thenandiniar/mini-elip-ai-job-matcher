# Mini-Elip

Mini-Elip recommends jobs to a job seeker based on the work they want to do and the skills they list. Enter a search in the web app or call the FastAPI API directly. The bundled catalog contains fictional jobs.

## Live demo

[Open Mini-Elip](https://thenandiniar.github.io/mini-elip-ai-job-matcher/) to search the fictional catalog using BM25, browser-hosted MiniLM embeddings, and skill overlap. The first search downloads the model files, and the browser computes matches locally. If model loading fails, search switches to BM25 and labels the result. Run the FastAPI app locally for PostgreSQL imports, Ollama reranking, and the assistant.

GitHub Actions publishes the browser demo on pushes to main. After changing the bundled jobs, run `python -m demo.generate_vectors` to refresh their browser embeddings.

## Run locally

Python 3.12 or 3.13 is recommended. The first startup downloads the MiniLM embedding model. The sample catalog works without a database or an LLM.

```sh
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn app.main:app
```

Open [Mini-Elip](http://127.0.0.1:8000/) or [the OpenAPI docs](http://127.0.0.1:8000/docs).

### PostgreSQL and live catalog updates

Run `docker compose up --build` for the app and PostgreSQL with named volumes. The app seeds the demo catalog and refreshes its search snapshot every 30 seconds. Importing a file upserts by job ID in one transaction. Edits, additions, and PostgreSQL deletions become visible after a successful refresh. The service reuses unchanged embeddings and keeps the previous complete snapshot if refresh fails.

```sh
docker compose cp app/jobs.json app:/tmp/jobs.json
docker compose exec app python -m app.ingest /tmp/jobs.json
```

Use the demo JSON as the import format. For an existing PostgreSQL server, set `DATABASE_URL` before starting the app. Set `SEED_DEMO_JOBS=0` with an empty database to start without sample jobs. Use `CATALOG_REFRESH_SECONDS` to adjust refresh frequency.

### Ollama reranking and job assistant

Start Ollama and pull a chat model that supports tool calling and structured outputs. Set `OLLAMA_MODEL` to the model tag before starting Mini-Elip. Set `OLLAMA_URL` if Ollama listens at a different address. Compose defaults to the host's Ollama service through `host.docker.internal`.

```sh
ollama pull qwen2.5:7b
# PowerShell: $env:OLLAMA_MODEL = 'qwen2.5:7b'
# macOS/Linux: export OLLAMA_MODEL=qwen2.5:7b
```

The match endpoint can run with or without Ollama. The assistant requires Ollama. Each assistant request includes up to six previous question-and-answer turns, supplied by the web client, plus the user's current skill list. The web client holds chat history in memory for the open page.

## How a recommendation is made

1. **Retrieve candidates.** An inverted BM25 index finds lexical matches. Unit-normalized MiniLM embeddings retrieve roles by cosine similarity. Reciprocal rank fusion pools the two lists into a shortlist.
2. **Rerank and explain.** Ollama scores each shortlisted ID with a relevance rating and rationale. Mini-Elip validates the output schema and requires every shortlisted ID exactly once. When Ollama is disabled or returns an invalid result, a formula combines retrieval strength and declared skill coverage. Skill gaps are computed independently of the LLM from the posting and the skills the user entered. A skill marked for review is absent from the user's supplied list.

The assistant can call two read-only tools, `search_jobs` and `inspect_job`. FastAPI validates tool arguments and limits tool calls. Search calls reuse the retrieval pipeline with the local reranker. The assistant's final response is validated against a schema, and any cited job IDs must come from the tools used in that turn.

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Readiness and indexed job count |
| `GET /api/jobs?offset=0&limit=25` | Paginated catalog |
| `POST /api/matches` | Ranked recommendations and structured skill gaps |
| `POST /api/agent` | Context-aware chat with job-search and inspection tools |

Example request body for `POST /api/matches`

```json
{
  "preferences": "Build database-backed REST APIs",
  "skills": ["Python", "FastAPI", "PostgreSQL"],
  "limit": 3
}
```

Example request body for `POST /api/agent`

```json
{
  "message": "Find backend roles and compare the skills they ask for.",
  "skills": ["Python", "FastAPI"],
  "history": []
}
```

## Verify and evaluate

```sh
python -m unittest discover -s tests -v
python -m app.evaluate
python -m app.evaluate --llm
```

The evaluation compares BM25 and hybrid retrieval with skill reranking, with optional Ollama reranking. It reports nDCG@5, MRR@5, median request compute time, and LLM fallback counts. The ten hand-labeled synthetic queries form a development set, so their scores describe behavior on the demo catalog.

### Demo evaluation results

| Ranking | nDCG@5 | MRR@5 |
| --- | ---: | ---: |
| BM25 | 0.897 | 0.883 |
| Hybrid with skill reranking | 0.982 | 1.000 |

These figures come from the bundled development set and MiniLM. Use the evaluation command to measure your configured Ollama model.

## Scale and deployment

The reference deployment binds to localhost. BM25 uses an inverted index. Dense search is exact below 1,000 jobs and uses the in-memory USearch approximate nearest-neighbor index at 1,000 jobs and above. Each worker periodically reads a PostgreSQL catalog snapshot, reuses unchanged embeddings, and atomically swaps in a refreshed index. A production rollout would need traffic and latency measurements, persistent or shared indexes, authentication and operational monitoring. The job assistant shares user-provided text with the configured Ollama service. Use local Ollama to keep the model calls on your machine.

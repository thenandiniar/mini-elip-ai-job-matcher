import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Annotated

import httpx
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, StringConstraints

from .agent import AgentRequest, JobAgent
from .catalog import demo_jobs, load_jobs, write_jobs
from .matching import Matcher, OllamaRanker, skill_key


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app):
    os.environ.setdefault("USE_TF", "0")
    from sentence_transformers import SentenceTransformer

    dsn = os.getenv("DATABASE_URL")
    refresh_seconds = max(1, int(os.getenv("CATALOG_REFRESH_SECONDS", "30")))
    if dsn:
        seed = demo_jobs() if os.getenv("SEED_DEMO_JOBS", "1") == "1" else []
        await asyncio.to_thread(write_jobs, dsn, seed)

    jobs = await asyncio.to_thread(load_jobs)
    model = await asyncio.to_thread(SentenceTransformer, os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    ))
    url = os.getenv("OLLAMA_URL", "http://localhost:11434")
    llm = os.getenv("OLLAMA_MODEL")
    ranker = OllamaRanker(url, llm) if llm else None
    app.state.agent = JobAgent(url, llm) if llm else None

    encode_lock = Lock()

    def encode(texts):
        with encode_lock:
            return model.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()

    app.state.matcher = await asyncio.to_thread(Matcher, jobs, encode, ranker)

    async def refresh_catalog():
        while True:
            await asyncio.sleep(refresh_seconds)
            try:
                updated = await asyncio.to_thread(load_jobs)
                previous = app.state.matcher
                if updated != previous.jobs:
                    cache = dict(zip(
                        (job.search_text for job in previous.jobs), previous.vectors, strict=True
                    ))
                    app.state.matcher = await asyncio.to_thread(Matcher, updated, encode, ranker, cache)
            except Exception:
                logger.exception("Catalog refresh failed. Serving the previous snapshot.")

    task = asyncio.create_task(refresh_catalog()) if dsn else None
    try:
        yield
    finally:
        if task:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


Skill = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
Preferences = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=240)]


class MatchRequest(BaseModel):
    preferences: Preferences
    skills: list[Skill] = Field(default_factory=list, max_length=40)
    limit: int = Field(default=5, ge=1, le=20)


app = FastAPI(title="Mini-Elip Job Matcher", version="1.0.0", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/health")
def health(request: Request):
    return {"status": "ready", "jobs": len(request.app.state.matcher.jobs)}


@app.get("/api/jobs")
def jobs(request: Request, offset: int = Query(0, ge=0), limit: int = Query(25, ge=1, le=100)):
    return request.app.state.matcher.jobs[offset:offset + limit]


@app.post("/api/matches")
def match(body: MatchRequest, request: Request):
    skills = list({skill_key(skill): skill for skill in body.skills if skill_key(skill)}.values())
    return request.app.state.matcher.recommend(body.preferences, skills, body.limit)


@app.post("/api/agent")
def agent(body: AgentRequest, request: Request):
    assistant = request.app.state.agent
    if assistant is None:
        raise HTTPException(503, "Configure an Ollama model to use the job assistant.")
    try:
        return assistant.respond(body, request.app.state.matcher)
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        logger.warning("Job assistant unavailable (%s)", type(exc).__name__)
        raise HTTPException(502, "The job assistant returned an unexpected result. Try rephrasing.") from exc

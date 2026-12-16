"""Regenerate the browser demo's catalog embeddings after editing app/jobs.json."""
import json
import os
from pathlib import Path

from app.catalog import demo_jobs


def main():
    os.environ.setdefault("USE_TF", "0")
    from sentence_transformers import SentenceTransformer

    jobs = demo_jobs()
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    vectors = model.encode([job.search_text for job in jobs], normalize_embeddings=True)
    index = {
        job.id: [round(float(value), 6) for value in vector]
        for job, vector in zip(jobs, vectors, strict=True)
    }
    Path(__file__).with_name("vectors.json").write_text(
        json.dumps(index, separators=(",", ":")) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()

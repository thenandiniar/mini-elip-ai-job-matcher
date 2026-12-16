"""Measure ranking quality on a small development set of synthetic queries."""
import argparse
import json
import math
import os
from statistics import median
from time import perf_counter

from .catalog import demo_jobs
from .matching import Matcher, OllamaRanker


CASES = [
    ("Build web service endpoints and maintain APIs", ["Python", "FastAPI"], {"backend": 3}),
    ("Improve search results for long, natural-language queries", [], {"search": 3, "llm": 1}),
    ("Build predictive models and put them into production", ["PyTorch"], {"ml": 3}),
    ("Publish trusted product metrics in a warehouse", ["SQL"], {"data": 3, "engineering": 1}),
    ("Make application screens accessible and responsive", ["TypeScript"], {"frontend": 3, "product": 1}),
    ("Operate container clusters and automate releases", ["Docker"], {"platform": 3}),
    ("Interview customers and prototype onboarding flows", [], {"product": 3}),
    ("Build document-grounded question answering", ["Python"], {"llm": 3, "search": 1}),
    ("Automate browser regressions for a web app", ["Playwright"], {"qa": 3}),
    ("Schedule data ingestion and warehouse transformations", ["SQL"], {"engineering": 3, "data": 1}),
]


def metrics(order, labels):
    gains = [labels.get(job_id, 0) for job_id in order[:5]]
    ideal = sorted(labels.values(), reverse=True)[:5]

    def dcg(grades):
        return sum((2**grade - 1) / math.log2(index + 2) for index, grade in enumerate(grades))

    reciprocal_rank = next((1 / index for index, grade in enumerate(gains, 1) if grade == 3), 0)
    return dcg(gains) / dcg(ideal), reciprocal_rank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm", action="store_true", help="Also evaluate the configured Ollama reranker")
    args = parser.parse_args()
    if args.llm and not os.getenv("OLLAMA_MODEL"):
        parser.error("--llm requires OLLAMA_MODEL")
    os.environ.setdefault("USE_TF", "0")
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
    ranker = OllamaRanker(os.getenv("OLLAMA_URL", "http://localhost:11434"), os.environ["OLLAMA_MODEL"]) if args.llm else None
    jobs = demo_jobs()

    def encode(texts):
        return encoder.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()

    matcher = Matcher(jobs, encode, ranker)
    report = {}
    for mode in ["bm25", "hybrid", *(["llm"] if args.llm else [])]:
        times, ndcg, reciprocal = [], [], []
        fallback_count = 0
        for query, skills, labels in CASES:
            start = perf_counter()
            if mode == "bm25":
                scores = matcher.bm25(" ".join([query, *skills]))
                order = [jobs[i].id for i in sorted(
                    range(len(jobs)), key=lambda i: (-scores[i], jobs[i].id)
                )[:5] if scores[i] > 0]
            else:
                result = matcher.recommend(query, skills, 5, use_llm=mode == "llm")
                order = [match["job"].id for match in result["matches"]]
                fallback_count += result["ranking"] == "skills_and_retrieval_fallback"
            times.append((perf_counter() - start) * 1000)
            ndcg_at_5, rr_at_5 = metrics(order, labels)
            ndcg.append(ndcg_at_5)
            reciprocal.append(rr_at_5)
        report[mode] = {
            "ndcg_at_5": round(sum(ndcg) / len(CASES), 3),
            "mrr_at_5": round(sum(reciprocal) / len(CASES), 3),
            "median_ms": round(median(times), 1),
            "llm_fallbacks": fallback_count,
            "queries": len(CASES),
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

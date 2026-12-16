import unittest
from unittest.mock import Mock, patch

import httpx
from fastapi.testclient import TestClient

from app.agent import AgentRequest, JobAgent
from app.catalog import Job
from app.main import app
from app.matching import Matcher, OllamaRanker, Rating


JOBS = [
    Job("api", "API Engineer", "Example", "Implement web services", ["Python", "C++"]),
    Job("design", "Product Designer", "Example", "Prototype user interfaces", ["Figma"]),
]


def encode(texts):
    return [[0, 1] if "figma" in text.lower() else [1, 0] for text in texts]


class MatchingTests(unittest.TestCase):
    def test_skill_gaps_preserve_source_and_punctuation(self):
        result = Matcher(JOBS, encode).recommend("API Engineer", ["python", "C"], 1)
        match = result["matches"][0]
        self.assertEqual(match["job"].id, "api")
        self.assertEqual(match["matched_skills"], ["Python"])
        self.assertEqual(match["skills_to_review"], ["C++"])

    def test_dense_retrieves_with_zero_bm25(self):
        matcher = Matcher(JOBS, encode)
        self.assertEqual(matcher.bm25("backend"), [0, 0])
        self.assertEqual(matcher.recommend("backend", [], 1)["matches"][0]["job"].id, "api")

    def test_approximate_vector_index_returns_catalog_keys(self):
        matcher = Matcher(JOBS, encode, ann_threshold=1)
        self.assertEqual(matcher.dense_top([0, 1], 1), [1])
        self.assertEqual(set(matcher.dense_top([0, 1], 10)), {0, 1})

    def test_invalid_model_output_falls_back(self):
        response = httpx.Response(200, json={"message": {"content": '{"ratings": []}'}},
                                  request=httpx.Request("POST", "http://localhost"))
        with patch("app.matching.httpx.post", return_value=response):
            ranker = OllamaRanker("http://localhost", "test")
            result = Matcher(JOBS, encode, ranker).recommend("API Engineer", [], 1)
        self.assertEqual(result["ranking"], "skills_and_retrieval_fallback")

    def test_llm_reorders_and_cannot_replace_skill_gaps(self):
        ranker = Mock(return_value={
            "api": Rating(id="api", relevance=0, rationale="Low fit"),
            "design": Rating(id="design", relevance=100, rationale="Relevant role"),
        })
        result = Matcher(JOBS, encode, ranker).recommend("API Engineer", ["python"], 1)
        self.assertEqual(result["ranking"], "llm")
        self.assertEqual(result["matches"][0]["job"].id, "design")
        self.assertEqual(result["matches"][0]["skills_to_review"], ["Figma"])

    def test_refresh_only_embeds_changed_search_text(self):
        before = Matcher(JOBS, encode)
        cache = {job.search_text: vector for job, vector in zip(JOBS, before.vectors, strict=True)}
        new_role = Job("cloud", "Cloud Engineer", "Example", "Manage Kubernetes", ["Docker"])
        encoder = Mock(side_effect=encode)
        after = Matcher([*JOBS, new_role], encoder, embedding_cache=cache)
        encoder.assert_called_once_with([new_role.search_text])
        self.assertEqual(len(after.vectors), 3)

    def test_agent_tool_execution_and_context(self):
        def response(message):
            return httpx.Response(200, json={"message": message},
                                  request=httpx.Request("POST", "http://localhost"))

        exchange = Mock(side_effect=[
            response({"role": "assistant", "tool_calls": [{"function": {
                "name": "inspect_job", "arguments": {"job_id": "api"}
            }}]}),
            response({"role": "assistant", "content": "Ready"}),
            response({"role": "assistant", "content": '{"answer":"API role uses Python.","job_ids":["api"]}'}),
        ])
        body = AgentRequest(message="What skills does it need?", history=[
            {"question": "Which role builds APIs?", "answer": "The API Engineer role (api)."}
        ])
        with patch("app.agent.httpx.Client") as client:
            client.return_value.__enter__.return_value.post = exchange
            result = JobAgent("http://localhost", "test").respond(body, Matcher(JOBS, encode))
        self.assertEqual(result["tools_used"], ["inspect_job"])
        self.assertEqual(result["jobs"][0].id, "api")
        messages = exchange.call_args.kwargs["json"]["messages"]
        self.assertTrue(any("Which role builds APIs" in message.get("content", "") for message in messages))

    def test_api_validation_and_result(self):
        app.state.matcher = Matcher(JOBS, encode)
        client = TestClient(app)
        self.assertEqual(client.post("/api/matches", json={"preferences": " "}).status_code, 422)
        response = client.post("/api/matches", json={"preferences": "API", "skills": ["Python"]})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["matches"][0]["matched_skills"], ["Python"])
        self.assertEqual(client.get("/health").json(), {"status": "ready", "jobs": 2})
        self.assertEqual(len(client.get("/api/jobs?limit=1").json()), 1)


if __name__ == "__main__":
    unittest.main()

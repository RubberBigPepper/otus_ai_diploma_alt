import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

import app


class Tests(unittest.TestCase):
    def test_long(self):
        self.assertEqual(
            app.extract("Текст. " * 20000 + "Когда старт? " + "Текст. " * 20000),
            "Когда старт?",
        )

    def test_restart(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "test.csv"
            for value in ["первый", "второй"]:
                path.write_text(value, encoding="utf8")
                self.assertEqual(list(app.chunks(root)), [("test.csv", value)])

    def test_api(self):
        with patch("builtins.open", unittest.mock.mock_open()):
            response = TestClient(app.app).post(
                "/ask", content="???", headers={"Content-Type": "text/plain"}
            )
        self.assertEqual(response.text, app.missing)
        self.assertTrue(response.headers["content-type"].startswith("text/plain"))
        self.assertEqual(response.headers["x-rag-total-tokens"], "0")

    def test_home(self):
        response = TestClient(app.app).get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn('id="question-form"', response.text)

    def test_model_metrics(self):
        result = {
            "choices": [{"message": {"content": "Ответ [1]"}}],
            "usage": {"prompt_tokens": 40, "completion_tokens": 10},
        }
        found = [{"file": "test.md", "text": "Данные", "score": 1}]
        with (
            patch.object(app, "search", return_value=found),
            patch.object(app, "complete", return_value=result),
            patch.object(app, "perf_counter", side_effect=[0, 0.1, 1, 3]),
            patch("builtins.open", unittest.mock.mock_open()) as log,
        ):
            response = TestClient(app.app).post("/ask", content="Вопрос")
        self.assertEqual(response.text, "Ответ [1]\n\nИсточники:\ntest.md")
        self.assertEqual(response.headers["x-rag-search-seconds"], "0.1")
        self.assertEqual(response.headers["x-rag-total-tokens"], "50")
        self.assertEqual(response.headers["x-rag-tokens-per-second"], "5.0")
        entry = json.loads(log.return_value.write.call_args.args[0])
        self.assertEqual(entry["metrics"]["completion_tokens"], 10)

    def test_retry_reuses_hits_and_logs_each_attempt(self):
        found = [
            {"file": f"{i}.md", "text": f"Фрагмент {i}", "score": 8 - i}
            for i in range(8)
        ]
        responses = [
            {
                "choices": [{"message": {"content": text}}],
                "usage": {"prompt_tokens": 40, "completion_tokens": 10},
            }
            for text in (app.missing, "Ответ [3]")
        ]
        with (
            patch.object(app, "max_attempts", 3),
            patch.object(app, "search", return_value=found),
            patch.object(app, "complete", side_effect=responses) as complete,
            patch.object(app, "record") as record,
        ):
            response = TestClient(app.app).post("/ask", content="Вопрос")
        context = found[:2] + found[5:8]
        self.assertEqual(complete.await_args_list[1].args[1], context)
        self.assertEqual(response.text, "Ответ [3]\n\nИсточники:\n5.md")
        self.assertEqual(response.headers["x-rag-attempts"], "2")
        self.assertEqual(response.headers["x-rag-total-tokens"], "100")
        self.assertEqual(record.call_args.args[3][:5], context)
        self.assertEqual(record.call_args.args[-1][0]["answer"], app.missing)

    def test_correct_typo_without_changing_known_words_or_ids(self):
        self.assertEqual(
            app.correct("Где телескпо ИПК, Отрезок-3?"),
            "Где телескоп ИПК, Отрезок-3?",
        )

    def test_compound_query_retrieves_evidence_from_each_part(self):
        query = "Кто основал институт и когда его открыли?"
        queries = app.search_queries(query)
        self.assertEqual(queries, [query, "Кто основал институт", "когда его открыли?"])
        hits = [{"file": f"{i}.md", "text": str(i), "score": 1} for i in range(3)]
        with patch.object(
            app, "search", side_effect=[[hits[0]], [hits[0], hits[1]], [hits[2]]]
        ):
            self.assertEqual(app.retrieve(queries), [hits[0], hits[2], hits[1]])

    def test_model_receives_grounding_in_system_message(self):
        with (
            patch.object(app, "original_prompt", False),
            patch.object(
                app,
                "search",
                return_value=[{"file": "a.md", "text": "Факт", "score": 1}],
            ),
            patch("app.httpx.AsyncClient") as client,
            patch.object(app, "record"),
        ):
            post = client.return_value.__aenter__.return_value.post
            post.return_value = httpx.Response(
                200,
                request=httpx.Request("POST", "http://localhost/chat/completions"),
                json={"choices": [{"message": {"content": app.missing}}]},
            )
            response = TestClient(app.app).post("/ask", content="Вопрос")
        messages = post.await_args.kwargs["json"]["messages"]
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("Не придумывай", messages[0]["content"])
        self.assertIn(app.missing, messages[0]["content"])
        self.assertIn("Факт", messages[1]["content"])
        self.assertEqual(response.text, app.missing)

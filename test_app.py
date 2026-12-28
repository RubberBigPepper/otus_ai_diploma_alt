import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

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

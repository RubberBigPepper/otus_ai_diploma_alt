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

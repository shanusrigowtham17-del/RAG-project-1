import io
import json
import unittest
import zipfile
from unittest.mock import patch
from fastapi.testclient import TestClient
from repolens.core import (
    parse_repo,
    read_archive,
    chunk_files,
    Index,
    source_dict,
    load_github,
)
from repolens.answers import answer
from repolens.app import app


class CoreTests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_repo("https://github.com/a/b.git"), ("a", "b"))
        self.assertEqual(parse_repo("a/b"), ("a", "b"))
        for s in [
            "http://github.com/a/b",
            "https://evil.test/a/b",
            "https://github.com/a/b/tree/main",
            "https://github.com:443/a/b",
            "https://github.com/a/..",
        ]:
            with self.assertRaises(ValueError):
                parse_repo(s)

    def test_archive_safety(self):
        b = io.BytesIO()
        with zipfile.ZipFile(b, "w") as z:
            z.writestr("root/main.py", "print('hi')")
            z.writestr("root/.env", "secret")
            z.writestr("root/../escape.py", "no")
            z.writestr("root/node_modules/file.js", "no")
            z.writestr("root/config.py", 'password = "1234567890123456"')
        self.assertEqual(read_archive(b.getvalue()), {"main.py": "print('hi')"})

    def test_chunk_citations(self):
        chunks = chunk_files(
            {"main.py": "# note\n\ndef greet():\n    return 'hello'\n"}
        )
        self.assertEqual(chunks[-1].start, 3)
        self.assertEqual(chunks[-1].end, 4)
        self.assertEqual(chunks[-1].symbol, "greet")
        self.assertTrue(
            source_dict(chunks[-1], 0.5, "a/b", "abc")["url"].endswith("#L3-L4")
        )

    def test_retrieval(self):
        chunks = chunk_files(
            {
                "auth.py": "def validate_token(token):\n    return token is not None",
                "cart.py": "def calculate_price(cart):\n    return sum(cart)",
            }
        )
        idx = Index(chunks)
        self.assertEqual(idx.search("validate token")[0][0].path, "auth.py")
        self.assertEqual(idx.search("zzzzzzzzzz"), [])

    def test_github_ingestion_mock(self):
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("repo-hash/README.md", "Example")
        with patch(
            "repolens.core.fetch_bytes",
            side_effect=[json.dumps({"sha": "a" * 40}).encode(), archive.getvalue()],
        ) as mock:
            slug, sha, files = load_github("a/b")
            self.assertEqual(
                (slug, sha, files), ("a/b", "a" * 40, {"README.md": "Example"})
            )
            self.assertIn(
                "codeload.github.com/a/b/zip/", mock.call_args_list[1].args[0]
            )

    def test_generation_mock(self):
        s = [
            {
                "path": "app.py",
                "start": 1,
                "end": 1,
                "text": "def hello(): pass",
                "symbol": "hello",
            }
        ]
        with patch("repolens.answers.urlopen") as mock:
            mock.return_value.__enter__.return_value.read.return_value = json.dumps(
                {
                    "candidates": [
                        {"content": {"parts": [{"text": "The function is hello [1]."}]}}
                    ]
                }
            ).encode()
            self.assertEqual(
                answer("function?", s, "dummy")["mode"], "Gemini · grounded"
            )
            mock.return_value.__enter__.return_value.read.return_value = json.dumps(
                {"candidates": [{"content": {"parts": [{"text": "Bad [9]"}]}}]}
            ).encode()
            with self.assertRaises(ValueError):
                answer("function?", s, "dummy")


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_end_to_end(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/api/health").json()["status"], "ok")
        response = self.client.post("/api/index", json={"demo": True})
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        with patch(
            "repolens.answers.complete",
            return_value="The discount is deducted from the total.",
        ):
            result = self.client.post(
                "/api/ask",
                json={
                    "index_id": data["index_id"],
                    "question": "How are discounts calculated?",
                },
            ).json()
        self.assertEqual(result["sources"][0]["path"], "shop/cart.py")
        self.assertEqual(result["mode"], "Local Qwen")
        self.assertNotIn("def ", result["answer"])
        self.assertIn("discount", result["answer"])
        self.assertEqual(
            self.client.post(
                "/api/ask", json={"index_id": "z" * 24, "question": "test"}
            ).status_code,
            404,
        )

    def test_no_evidence(self):
        data = self.client.post("/api/index", json={"demo": True}).json()
        response = self.client.post(
            "/api/ask",
            json={"index_id": data["index_id"], "question": "zzzzzzzzzzzzzz"},
        ).json()
        self.assertEqual(response["mode"], "no evidence")
        self.assertEqual(response["sources"], [])

    def test_generation_failure_keeps_sources(self):
        data = self.client.post("/api/index", json={"demo": True}).json()
        with patch("repolens.answers.urlopen", side_effect=TimeoutError):
            response = self.client.post(
                "/api/ask",
                json={
                    "index_id": data["index_id"],
                    "question": "How are discounts calculated?",
                    "api_key": "fake-key",
                },
            ).json()
        self.assertEqual(response["mode"], "Documentation")
        self.assertTrue(response["warning"])
        self.assertTrue(response["sources"])

    @patch("repolens.answers.complete", side_effect=OSError)
    def test_archive_overview(self, mock_complete):
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("example-main/README.md", "Processes shipping orders.")
        response = self.client.post(
            "/api/archive", files={"archive": ("example.zip", archive.getvalue())}
        )
        self.assertEqual(response.status_code, 200)
        result = self.client.post(
            "/api/ask",
            json={
                "index_id": response.json()["index_id"],
                "question": "whats this about",
            },
        ).json()
        self.assertEqual(result["sources"][0]["path"], "README.md")
        self.assertIsNone(result["sources"][0]["url"])

    def test_bad_repo(self):
        self.assertEqual(
            self.client.post(
                "/api/index", json={"repo": "https://evil.test/a/b"}
            ).status_code,
            400,
        )


if __name__ == "__main__":
    unittest.main()

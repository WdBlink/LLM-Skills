import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import query


class QueryTest(unittest.TestCase):
    def test_semantic_routes_are_private_and_bounded(self):
        for route, extra in (("domains/search", ["evidence=0"]), ("search/semantic", ["sort=relevance", "unit=x"])):
            url, body = query.request_parts(route, ["q=语义 & 位置", *extra])
            self.assertTrue(url.startswith(query.BASE + route + "?"))
            self.assertEqual(parse_qs(urlsplit(url).query)["q"], ["语义 & 位置"])
            self.assertIsNone(body)
            for args in ([], ["q=x", "lang=zh"], ["q=x", "limit=21"], ["q=x", "offset=1"]):
                with self.assertRaises(ValueError):
                    query.request_parts(route, args)
        with self.assertRaises(ValueError):
            query.request_parts("domains/search", ["q=x", "evidence=6"])

    def test_routing_encoding_and_limits(self):
        url, body = query.request_parts("search", ["q=A&B + 蒸馏", "kind=insight"])
        self.assertEqual(parse_qs(urlsplit(url).query), {"q": ["A&B + 蒸馏"], "kind": ["insight"], "limit": ["5"]})
        self.assertIsNone(body)
        url, body = query.request_parts("papers/batch", ["1", "22"])
        self.assertEqual(url, query.BASE + "papers/batch")
        self.assertEqual(json.loads(body)["ids"], ["1", "22"])
        for route, args in [
            ("https://example.org", []), ("../stats", []), ("domains/..", []),
            ("domains", ["limit=21"]), ("domains", ["limit=0"]), ("domains", ["lang=zh"]),
            ("domains", ["q=a", "q=b"]), ("papers/batch", []), ("papers/batch", ["1"] * 6),
        ]:
            with self.subTest(route=route, args=args), self.assertRaises(ValueError):
                query.request_parts(route, args)

    def test_token_file_is_private_and_one_header_only(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "client.json"
            with patch.object(query, "CREDENTIALS", path):
                path.write_text(json.dumps({"token": "fixture-123"}))
                path.chmod(0o600)
                self.assertEqual(query.read_token(), "fixture-123")
                path.chmod(0o644)
                with self.assertRaises(ValueError):
                    query.read_token()
                path.chmod(0o600)
                path.write_text(json.dumps({"token": "two\nheaders"}))
                with self.assertRaises(ValueError):
                    query.read_token()

    def test_redirect_is_rejected_without_sending_the_secret_again(self):
        reply = subprocess.CompletedProcess([], 0, stdout=b"redirect\n302")
        with patch.object(query, "read_token", return_value="fixture-token"):
            with patch.object(subprocess, "run", return_value=reply) as run:
                with self.assertRaisesRegex(ValueError, "302"):
                    query.fetch(*query.request_parts("stats", []))
        run.assert_called_once()
        argv = run.call_args.args[0]
        self.assertNotIn("fixture-token", " ".join(argv))
        self.assertTrue({"-L", "--location", "--location-trusted"}.isdisjoint(argv))
        self.assertEqual(run.call_args.kwargs["input"], b"Authorization: Bearer fixture-token\n")


if __name__ == "__main__":
    unittest.main()

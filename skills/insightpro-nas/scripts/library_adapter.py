"""Run-folder entry point for the upstream library CLI; only NAS loads private transport."""

import argparse
import json
from pathlib import Path
import sys

import _library as lib


WORK = Path(__file__).resolve().parent.parent
NAS = "https://pbtmcloud.cn:9445"


class NASClient(lib.LibraryClient):
    def request(self, path, params=None, body=None):
        import query

        if not path.startswith("/api/v1/"):
            raise ValueError("Expected a relative library resource")
        route = path[len("/api/v1/"):]
        if body is not None and route != "papers/batch":
            raise ValueError("Only a paper batch accepts a body")
        params = {k: v for k, v in (params or {}).items() if v is not None}
        if sys.argv[1:2] == ["domain-context"] and params.get("limit") == 100:
            params["limit"] = 20
        args = [str(n) for n in body["ids"]] if body is not None else [f"{k}={v}" for k, v in params.items()]
        url, data = query.request_parts(route, args)
        method = "GET" if data is None else "POST"
        try:
            raw = query.fetch(url, data, raw=True)
        except (OSError, ValueError) as error:
            self._log(method, url, "unavailable", error=str(error))
            raise
        self._log(method, url, 200, raw)
        return json.loads(raw)


def main():
    mode = json.loads((WORK / "library_api.json").read_text())["mode"]
    if mode not in ("single-nas", "demo-web") or "--base-url" in [a.split("=")[0] for a in sys.argv]:
        raise ValueError("Run mode fixes the library host")
    base = NAS if mode == "single-nas" else lib.PUBLIC_API
    lib.configured_url = lambda: base
    lib.run_config = lambda: {"request_log": "out/api_requests.jsonl"}
    if mode == "single-nas":
        lib.LibraryClient = NASClient
    if sys.argv[1:2] in (["semantic-domains"], ["semantic-entries"]):
        domain = sys.argv[1] == "semantic-domains"
        ap = argparse.ArgumentParser()
        ap.add_argument("query")
        ap.add_argument("--limit", type=int, default=10)
        if domain:
            ap.add_argument("--evidence", type=int, choices=range(6))
        else:
            ap.add_argument("--kind", choices=("problem", "insight"))
            ap.add_argument("--unit")
            ap.add_argument("--sort", choices=("relevance", "paper_count"))
        params = vars(ap.parse_args(sys.argv[2:]))
        params["q"] = params.pop("query")
        route = "domains/search" if domain else "search/semantic"
        print(json.dumps(lib.LibraryClient().request("/api/v1/" + route, params), ensure_ascii=False))
    else:
        lib.main()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, lib.LibraryAPIError) as exc:
        sys.exit(str(exc))

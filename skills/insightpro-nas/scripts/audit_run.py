"""Portable checks for one Top1 delivery. Native isolation and judgments are not inferred."""

from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import parse_qs, urlsplit


ENTRY = re.compile(r"(?<![\w-])[A-Za-z0-9_-]+-[IP]\d+(?:-s\d+)?")
SECRET = re.compile(rb"\bsk-[A-Za-z0-9_-]{12,}|authorization\s*[:=]\s*[\"']?bearer\s+\S+", re.I)
REF = "title url read_depth source_location overlap difference".split()
NOVELTY = "search_queries closest_work already_done_test remaining_contribution unresolved_risks".split()


def need(ok, why):
    if not ok:
        raise ValueError(why)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def present(obj, names):
    return isinstance(obj, dict) and all(obj.get(k) and str(obj[k]).strip() for k in names)


def relative_file(root, name):
    path = Path(name)
    need(not path.is_absolute() and ".." not in path.parts, "Unsafe path: " + str(name))
    file = root / path
    need(file.is_file() and file.resolve() == root.resolve() / path, "Missing or symlinked file: " + str(name))
    return file


def values(obj):
    if isinstance(obj, dict):
        yield obj
        for x in obj.values():
            yield from values(x)
    elif isinstance(obj, list):
        for x in obj:
            yield from values(x)


def db_evidence(out, base):
    entries, papers, times, queries = {}, {}, [], set()
    for row in rows(relative_file(out, "api_requests.jsonl")):
        if row["status"] != 200:
            continue
        url = row["url"]
        need(url.startswith(base + "/api/v1/"), "Unexpected library host or route")
        h = row["sha256"]
        need(re.fullmatch("[0-9a-f]{64}", h), "Invalid response hash")
        raw = relative_file(out, f"api_responses/{h}.json").read_bytes()
        need(digest(raw) == h, "Library response changed")
        data = json.loads(raw)
        need(data.get("ok") is True, "Unsuccessful library response")
        parsed = urlsplit(url)
        path = parsed.path
        if path == "/api/v1/" + "domains/search":
            continue  # Discovery snippets are not inspected entry records.
        if path.endswith(("/search", "/search/semantic", "/insights", "/problems", "/papers")):
            queries.update(q.casefold().strip() for q in parse_qs(parsed.query).get("q", []) if q.strip())
        if "/entries/" in path or path.endswith(("/problems", "/insights")) or "/search" in path:
            times.append(datetime.fromisoformat(row["at"]))
        for item in values(data["data"]):
            if item.get("kind") in ("problem", "insight") and isinstance(item.get("id"), str):
                entries[item["id"]] = item
        if path.startswith("/api/v1/papers/"):
            cards = data["data"]["papers"] if path.endswith("/batch") else [data["data"]]
            for item in cards:
                if item.get("title") and str(item.get("paper_id", item.get("id"))).isdigit():
                    papers[str(item.get("paper_id", item.get("id")))] = item["title"]
    return entries, papers, times, queries


def public_checks(out, refs, novelty, library_times):
    need(present(novelty, ["closest_outside_library", "library_web_crosscheck", "final_search"])
         and isinstance(novelty["final_search"], list) and len(novelty["final_search"]) >= 6,
         "Demo needs final_search (6+), outside-library comparison and library/web crosschecks")
    hosts = {"export.arxiv.org": "search_query", "api.openalex.org": "search",
             "api.crossref.org": "query.bibliographic", "api.datacite.org": "query"}
    # Separate upstream request receipts by phase, not retrospective headings in prose.
    times = []
    for stage, count, recent in [("opening", 4, 2), ("crosscheck", 3, 1), ("final", 6, 1)]:
        queries, sources, dated, dates, failed = set(), set(), set(), [], set()
        for row in rows(relative_file(out, stage + "/web_requests.jsonl")):
            parsed = urlsplit(row["url"])
            params = parse_qs(parsed.query)
            host = parsed.hostname
            key = hosts.get(host)
            if not key or key not in params:
                continue
            if row.get("status") != 200 or row.get("error"):
                failed.add(host)
                continue
            query = params[key][0].casefold().strip()
            queries.add(query)
            sources.add(host)
            dates.append(datetime.fromisoformat(row["at"]))
            if host == "export.arxiv.org" and params.get("sortBy") == ["submittedDate"]:
                dated.add(query)
        need(len(queries) >= count and len(sources) >= 2 and len(dated) >= recent, "Incomplete public searches: " + stage)
        if stage == "final":
            need("api.openalex.org" in sources | failed, "Final search has no OpenAlex attempt")
        times.append((min(dates), max(dates)))
    need(library_times and times[0][1] <= min(library_times) <= times[1][0]
         and times[1][1] <= times[2][0], "Public/library searches out of order")
    urls = {ref["url"] for ref in refs}
    read_urls, documents = set(), set()
    for folder in [out, *(out / s for s in ("opening", "crosscheck", "final"))]:
        receipt = folder / "reading_receipts.jsonl"
        if not receipt.exists():
            continue
        for row in rows(relative_file(out, receipt.relative_to(out))):
            url = row["url"]
            matching = urls & {url, row.get("final_url")}
            if not matching:
                continue
            cache = folder / "reading_cache" / (digest(url.encode()) + ".txt")
            txt = relative_file(out, cache.relative_to(out)).read_text()
            start, end = row["start_char"], row["end_char"]
            need(0 <= start < end <= len(txt) and digest(txt.encode()) == row["source_text_sha256"]
                 and digest(txt[start:end].encode()) == row["returned_text_sha256"], "Invalid reading receipt")
            read_urls.add(next(ref["url"] for ref in refs if ref["url"] in matching))
            documents.add(row["source_text_sha256"])
    need(min(len(read_urls), len(documents)) >= 3, "Demo needs readable text receipts for three different cited works")


def validate_card(out, mode, base, domain):
    cards = read(relative_file(out, "IDEAS.json"))
    need(isinstance(cards, list) and len(cards) == 1, "Exactly one idea required")
    card = cards[0]
    need(present(card, "title problem mechanism previous_work novelty_check experiment failure_conditions scientific_potential".split()),
         "Incomplete idea card")
    refs, novelty = card["previous_work"], card["novelty_check"]
    need(isinstance(refs, list) and len(refs) >= 3 and all(present(r, REF) and
         isinstance(r["title"], str) and isinstance(r["url"], str) and urlsplit(r["url"]).scheme in ("http", "https")
         and urlsplit(r["url"]).hostname for r in refs)
         and len({r["title"].strip().casefold() for r in refs}) >= 3, "Three distinct, documented nearest works required")
    need(isinstance(novelty, dict) and all(k in novelty for k in NOVELTY), "Incomplete novelty_check")
    for name in ("IDEA.md", "SEARCH_LOG.md"):
        need(relative_file(out, name).stat().st_size >= 200, "Missing/short " + name)
    entries, papers, times, queries = db_evidence(out, base)
    if mode == "single-nas":
        need(len(queries) >= 3, "Need three distinct library search queries in this session")
    for key, kind in [("problem", "problem"), ("mechanism", "insight")]:
        ids = set(ENTRY.findall(json.dumps(card[key], ensure_ascii=False)))
        need(ids and ids <= entries.keys(), "Missing retrieved entry evidence for " + key)
        need(any(entries[k]["kind"] == kind and (kind == "insight" or
                 entries[k].get("unit", entries[k].get("domain_id")) == domain) for k in ids),
             "No retrieved " + kind + " for the selected domain/mechanism")
    prose = " ".join((out / "IDEA.md").read_text().split()).casefold()
    for ref in refs:
        if mode == "single-nas" or "paper_id" in ref:
            pid = str(ref.get("paper_id"))
            need(papers.get(pid) == ref["title"], "No retrieved paper card matching " + ref["title"])
            need(" ".join(ref["title"].split()).casefold() in prose and re.search(r"(?<!\d)" + re.escape(pid) + r"(?!\d)", prose),
                 "IDEA.md lacks the cited paper ID or full title: " + ref["title"])
    if mode == "demo-web":
        public_checks(out, refs, novelty, times)
    return card

"""All papers, responses and timings here are fixtures, not a research run."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import workflow as w
from audit_run import NOVELTY, digest


def line(path, row):
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def fixture(run, mode):
    out = run / "work/out"
    (out / "api_responses").mkdir()
    refs = [dict(paper_id=i, title=f"Fixture {i}", url=f"https://example.org/{i}",
                 read_depth="abstract", source_location="abstract", overlap="input", difference="control") for i in (1, 2, 3)]
    items = [{"id": "test-P0001", "unit": "test", "kind": "problem"}, {"id": "test-I0001", "kind": "insight"}]
    for suffix, data in [(f"search?q={q}", items) for q in ("one", "two", "three")] + [("papers/batch", {"papers": refs})]:
        raw = json.dumps({"ok": True, "data": data}).encode()
        h = digest(raw)
        (out / "api_responses" / (h + ".json")).write_bytes(raw)
        line(out / "api_requests.jsonl", dict(url=w.BASE[mode] + "/api/v1/" + suffix, status=200,
             at="2026-12-02T02:00:00+00:00", sha256=h))
    card = dict(title="Fixture", problem="test-P0001", mechanism="test-I0001", previous_work=refs,
                novelty_check=dict.fromkeys(NOVELTY, "example"), experiment="compare controls",
                failure_conditions="no difference", scientific_potential="conditional")
    for name in ("IDEA.md", "SEARCH_LOG.md"):
        (out / name).write_text("This is a synthetic fixture, not an actual research output.\n" * 5)
    with (out / "IDEA.md").open("a") as f:
        for r in refs:
            f.write(f"paper_id {r['paper_id']}: {r['title']}\n")
    if mode == "demo-web":
        card["novelty_check"].update(final_search=["fixture"] * 6, closest_outside_library="example",
                                    library_web_crosscheck=["fixture"])
        for stage, count, hour in [("opening", 4, 1), ("crosscheck", 3, 3), ("final", 6, 4)]:
            folder = out / stage
            folder.mkdir()
            for i in range(count):
                url = (f"https://export.arxiv.org/api/query?search_query={stage}{i}&sortBy=submittedDate"
                       if i < count - 1 else f"https://api.openalex.org/works?search={stage}{i}")
                line(folder / "web_requests.jsonl", dict(url=url, status=200, at=f"2026-12-02T0{hour}:00:00+00:00"))
        folder = out / "final"
        (folder / "reading_cache").mkdir()
        for ref in refs:
            url, content = ref["url"], ref["title"]
            (folder / "reading_cache" / (digest(url.encode()) + ".txt")).write_text(content)
            line(folder / "reading_receipts.jsonl", dict(url=url, start_char=0, end_char=len(content),
                 source_text_sha256=digest(content.encode()), returned_text_sha256=digest(content.encode())))
    w.save(out / "IDEAS.json", [card])
    return card


class WorkflowTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.run = self.root / "run"

    def start(self, mode="single-nas"):
        if mode == "single-nas":
            w.prepare(self.run, mode, "fixture", "test", "Test domain")
        else:
            w.prepare(self.run, mode, "fixture")
        return fixture(self.run, mode)

    def test_official_demo_snapshots_unchanged_outside_input_slots(self):
        for lang in ("zh", "en"):
            run = self.root / lang
            w.prepare(run, "demo-web", "__INSIGHTPRO_USER_QUESTION__", lang=lang, today="2026-12-02")
            self.assertEqual((run / "initial_prompt.md").read_bytes(), (w.ASSETS / f"demo-{lang}.txt").read_bytes())
            self.assertFalse((run / "work/tools/query.py").exists())
        with self.assertRaises(ValueError):
            w.prepare(self.root / "zh", "demo-web", "replacement")

    def test_nas_never_runs_public_semantic_fallback(self):
        self.start()
        work = self.run / "work"
        self.assertFalse((work / "tools/web_search.py").exists())
        script = """
import json, runpy, sys
from unittest.mock import patch
sys.path.insert(0, "tools")
import query, _library
flag, *cli = sys.argv[1:]
sys.argv = ["tools/library_client.py", *cli]
def fake(url, body, *, raw):
    assert url.startswith(query.BASE) and body is None and raw
    if flag == "fail":
        raise ValueError("fixture NAS down")
    return b'{"ok":true,"data":[]}'
with patch.object(_library, "urlopen", side_effect=AssertionError("Public call")), patch.object(query,"fetch", fake):
    runpy.run_path(sys.argv[0], run_name="__main__")
"""
        for cmd, suffix in (("semantic-domains","domains/search"),("semantic-entries","search/semantic")):
            for state in ("ok","fail"):
                r=subprocess.run([sys.executable,"-B","-c",script,state,cmd,"private"],cwd=work,capture_output=True,text=True)
                self.assertEqual(r.returncode==0,state=="ok",r.stderr)
                if state=="fail":
                    self.assertIn("fixture NAS down",r.stderr)
                log=json.loads((work/"out/api_requests.jsonl").read_text().splitlines()[-1])
                self.assertTrue(log["url"].startswith(w.BASE["single-nas"]+"/api/v1/"+suffix+"?"))
                self.assertEqual(log["status"],200 if state=="ok" else "unavailable")

    def test_semantic_entry_queries_count_but_discovery_snippets_do_not(self):
        self.start()
        out=self.run/"work/out"
        log=out/"api_requests.jsonl"
        changed=log.read_text().replace("/search?", "/search/semantic?")
        log.write_text(changed)
        from audit_run import db_evidence
        self.assertEqual(len(db_evidence(out,w.BASE["single-nas"])[3]),3)
        log.write_text(changed.replace("/search/semantic?", "/domains/search?"))
        entries,_,times,queries=db_evidence(out,w.BASE["single-nas"])
        self.assertFalse(entries or queries or times)

    def test_card_freeze_and_blueprint_delivery(self):
        card = self.start()
        w.freeze(self.run)
        work = self.run / "blueprint/work"
        obj = dict(title="Fixture", sections=[{"number": i, "content": "Test section evidence. " * 4} for i in range(9, 0, -1)],
                   sources=[{"path": "evidence/SEARCH_LOG.md", "reading_depth": "record", "used_for": "comparison"}],
                   writer_additions=[], unresolved=["not research"], core_mechanism_status="uncertain")
        out = work / "out/RESEARCH_BLUEPRINT.json"
        obj["sources"][0]["path"] = "../run.json"
        w.save(out, obj)
        with self.assertRaises(ValueError):
            w.finish(self.run)
        obj["sources"][0]["path"] = "evidence/SEARCH_LOG.md"
        obj["sections"][0]["number"] = 1
        w.save(out, obj)
        with self.assertRaisesRegex(ValueError, "sections"):
            w.finish(self.run)
        obj["sections"][0]["number"] = 9
        w.save(out, obj)
        w.finish(self.run)
        dest = self.run / "delivery"
        self.assertEqual(w.read(dest / "IDEA_CARD.json"), card)
        self.assertEqual(w.read(dest / "completion.json")["mechanism"], "uncertain")
        md = (dest / "RESEARCH_BLUEPRINT.md").read_text()
        self.assertLess(md.index("## 1."), md.index("## 9."))
        (work / "original_idea.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "File changed"):
            w.finish(self.run)

    def test_wrong_domain_title_or_unretrieved_entry_fails(self):
        card = self.start()
        for k, value in (("problem", "wrong-P0001"), ("mechanism", "other-I0099"),
                         ("previous_work", [{**r, "title": r["title"] + "?"} for r in card["previous_work"]])):
            with self.subTest(k=k):
                w.save(self.run / "work/out/IDEAS.json", [{**card, k: value}])
                with self.assertRaises(ValueError):
                    w.freeze(self.run)
                self.assertFalse((self.run / "blueprint").exists())

    def test_nas_needs_actual_distinct_queries_and_intact_responses(self):
        self.start()
        out = self.run / "work/out"
        log = out / "api_requests.jsonl"
        saved = log.read_text()
        log.write_text("".join(s + "\n" for s in saved.splitlines() if "q=two" not in s))
        with self.assertRaisesRegex(ValueError, "distinct library"):
            w.freeze(self.run)
        log.write_text(saved)
        next((out / "api_responses").iterdir()).write_text("{}")
        with self.assertRaisesRegex(ValueError, "response changed"):
            w.freeze(self.run)

    def test_all_three_demo_stages_and_read_ranges_are_required(self):
        self.start("demo-web")
        out = self.run / "work/out"
        log = out / "opening/web_requests.jsonl"
        raw = log.read_text()
        log.write_text(raw.replace("01:00", "05:00"))
        with self.assertRaisesRegex(ValueError, "out of order"):
            w.freeze(self.run, "test")
        log.write_text(raw)
        final = out / "final/web_requests.jsonl"
        saved = final.read_text()
        final.write_text("\n".join(saved.splitlines()[:-1]))
        with self.assertRaisesRegex(ValueError, "public searches"):
            w.freeze(self.run, "test")
        final.write_text(saved)
        cache = next((out / "final/reading_cache").iterdir())
        saved = cache.read_text()
        cache.write_text("tamper")
        with self.assertRaisesRegex(ValueError, "reading receipt"):
            w.freeze(self.run, "test")
        cache.write_text(saved)
        w.freeze(self.run, "test")
        self.assertEqual(w.read(self.run / "blueprint/acceptance.json")["mode"], "demo-web")

    def test_symlink_and_secret_evidence_rejected(self):
        self.start()
        file = self.run / "work/out/unsafe.md"
        file.symlink_to(self.run / "run.json")
        with self.assertRaisesRegex(ValueError, "linked evidence"):
            w.freeze(self.run)
        file.unlink()
        file.write_text("Authorization: Bearer fixture")
        with self.assertRaisesRegex(ValueError, "credential"):
            w.freeze(self.run)


if __name__ == "__main__":
    unittest.main()

"""Prepare an official Top1 prompt, bind its real evidence, and render its paired Blueprint."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile

from audit_run import SECRET, digest, need, present, read, relative_file, validate_card


HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent / "references/upstream"
REV = "4dd79077d5bda7c8b88e2f15f1848ea10024d3f3"
BASE = {"single-nas": "https://pbtmcloud.cn:9445", "demo-web": "https://insightpro-api.einsia.ai"}
TEXT = {".md", ".txt", ".json", ".jsonl", ".html", ".htm", ".csv", ".xml"}


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def hashes(folder):
    result = {}
    for p in sorted(folder.rglob("*")):
        need(not p.is_symlink(), "Symlink not accepted: " + str(p))
        if p.is_file() and "__pycache__" not in p.parts:
            result[p.relative_to(folder).as_posix()] = digest(p.read_bytes())
    return result


def verify(folder, files):
    for key, h in files.items():
        need(digest(relative_file(folder, key).read_bytes()) == h, "File changed: " + key)


def check_assets():
    verify(ASSETS, {p: h for h, p in (line.split() for line in (ASSETS / "SHA256SUMS").read_text().splitlines())})


@contextmanager
def new_stage(path):
    need(not path.exists() and not path.is_symlink(), "Choose a fresh directory: " + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".insightpro-", dir=path.parent) as tmp:
        staged = Path(tmp) / "stage"
        staged.mkdir(mode=0o700)
        yield staged
        need(not path.exists() and not path.is_symlink(), "Destination appeared: " + str(path))
        staged.rename(path)


def setup_tools(work, mode):
    tools = work / "tools"
    tools.mkdir(parents=True)
    (work / "out").mkdir()
    save(work / "library_api.json", {"mode": mode, "base_url": BASE[mode], "request_log": "out/api_requests.jsonl"})
    shutil.copyfile(ASSETS / "library_client.py", tools / "_library.py")
    shutil.copyfile(HERE / "library_adapter.py", tools / "library_client.py")
    if mode == "single-nas":
        shutil.copyfile(HERE / "query.py", tools / "query.py")
    else:
        shutil.copyfile(ASSETS / "web_search.py", tools / "web_search.py")


def prepare(run, mode, question, domain=None, name=None, lang=None, today=None, model=None, effort=None):
    check_assets()
    today = today or datetime.now(timezone.utc).date().isoformat()
    need(question.strip(), "A research question is required")
    if mode == "single-nas":
        need(domain and re.fullmatch(r"[A-Za-z0-9_-]+", domain) and name and name.strip() and lang in (None, "en"),
             "single-nas needs the discovered --domain and --name; its upstream template is English")
        template = "generation.md"
        prompt = (ASSETS / template).read_text()
        for key, value in dict(current_date=today, domain_name=name, domain_id=domain, api_base=BASE[mode]).items():
            prompt = prompt.replace("{" + key + "}", value)
        lang = "en"
    else:
        need(domain is None and name is None, "Demo must discover its domain from the question")
        lang = lang or "zh"
        template = f"demo-{lang}.txt"
        prompt = (ASSETS / template).read_text().replace("2026-12-02", today, 1).replace("__INSIGHTPRO_USER_QUESTION__", question, 1)
    with new_stage(run) as stage:
        setup_tools(stage / "work", mode)
        (stage / "initial_prompt.md").write_text(prompt)
        save(stage / "run.json", dict(mode=mode, domain=domain, question=question, date=today, language=lang,
             upstream_commit=REV, template=template, template_sha256=digest((ASSETS / template).read_bytes()),
             inputs=hashes(stage), native_runtime=False, model=model, effort=effort))


def generation(run):
    state = read(relative_file(run, "run.json"))
    verify(run, state["inputs"])
    return state


def freeze(run, selected=None):
    check_assets()
    state = generation(run)
    mode, out = state["mode"], run / "work/out"
    domain = state["domain"] or selected
    need(domain and re.fullmatch(r"[A-Za-z0-9_-]+", domain) and selected in (None, domain), "Missing or conflicting primary domain")
    need(out.is_dir() and out.resolve() == run.resolve() / "work/out", "Invalid output directory")
    card = validate_card(out, mode, BASE[mode], domain)
    with new_stage(run / "blueprint") as stage:
        work = stage / "work"
        setup_tools(work, mode)
        evidence = work / "evidence"
        evidence.mkdir()
        for p in out.rglob("*"):
            need(not p.is_symlink(), "Refusing linked evidence: " + str(p))
            if p.is_file() and p.suffix.lower() in TEXT:
                raw = p.read_bytes()
                need(not SECRET.search(raw), "Remove credential-like evidence before sealing: " + p.name)
                dest = evidence / p.relative_to(out)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(raw)
        need(not (evidence / "index.json").exists(), "Evidence name index.json is reserved")
        save(evidence / "index.json", hashes(evidence))
        save(work / "original_idea.json", card)
        original = digest((work / "original_idea.json").read_bytes())
        save(work / "research_record.json", dict(source_domain=domain, original_sha256=original,
             source_index="evidence/index.json", original_fields=card, actual_access=mode,
             provenance="Saved outputs only. Unrecorded rationale must be labelled as a writer addition."))
        template = (ASSETS / "blueprint.md").read_text().replace("{api_base}", BASE[mode])
        (stage / "initial_prompt.md").write_text(template + (ASSETS / "blueprint-delivery.txt").read_text())
        save(stage / "acceptance.json", dict(mode=mode, domain=domain, original_sha256=original,
             generation_state_sha256=digest((run / "run.json").read_bytes()), files=hashes(stage),
             checks="Local source binding and artifact checks; not a native sandbox or a novelty judgment."))


def finish(run):
    check_assets()
    generation(run)
    stage = run / "blueprint"
    receipt = read(relative_file(stage, "acceptance.json"))
    need(digest((run / "run.json").read_bytes()) == receipt["generation_state_sha256"], "Run metadata changed")
    verify(stage, receipt["files"])
    verify(run / "work/out", {n: receipt["files"]["work/evidence/" + n] for n in ("IDEAS.json", "IDEA.md", "SEARCH_LOG.md")})
    work = stage / "work"
    value = read(relative_file(work, "out/RESEARCH_BLUEPRINT.json"))
    need(not SECRET.search(json.dumps(value).encode()) and isinstance(value, dict) and
         isinstance(value.get("title"), str) and value["title"].strip(), "Invalid Blueprint title or credential-like content")
    sections = value.get("sections")
    need(isinstance(sections, list) and len(sections) == 9 and all(isinstance(s, dict)
         and type(s.get("number")) is int and isinstance(s.get("content"), str) and len(s["content"].strip()) >= 80 for s in sections)
         and {s["number"] for s in sections} == set(range(1, 10)), "Need sections 1..9, each at least 80 characters")
    need(value.get("core_mechanism_status") in ("preserved", "uncertain", "needs_revision"), "Missing mechanism judgment")
    for key in ("writer_additions", "unresolved"):
        need(isinstance(value.get(key), list) and all(isinstance(x, str) for x in value[key]), "Invalid " + key)
    need(isinstance(value.get("sources"), list) and value["sources"], "Blueprint needs real sources")
    cited = {}
    for s in value["sources"]:
        need(present(s, ["path", "reading_depth", "used_for"]) and
             all(isinstance(s[k], str) for k in ("path", "reading_depth", "used_for")), "Incomplete source attribution")
        key = s["path"]
        need(key in ("original_idea.json", "research_record.json") or key.startswith(("evidence/", "out/")), "Unknown source: " + key)
        path = relative_file(work, key)
        need(key != "out/RESEARCH_BLUEPRINT.json" and (key.startswith("out/") or "work/" + key in receipt["files"]),
             "Self citation or source not in snapshot: " + key)
        cited[key] = digest(path.read_bytes())
    headings = dict(re.findall(r"^### ([1-9])\. (.+)$", (ASSETS / "blueprint.md").read_text(), re.M))
    body = ["# " + value["title"]]
    for s in sorted(sections, key=lambda s: s["number"]):
        n = str(s["number"])
        body.extend(["## " + n + ". " + headings[n], s["content"]])
    body.extend(["## Sources and reading depth", "\n".join("- {path}: {reading_depth}; {used_for}".format(**s) for s in value["sources"])])
    with new_stage(run / "delivery") as dest:
        shutil.copyfile(work / "original_idea.json", dest / "IDEA_CARD.json")
        shutil.copyfile(work / "out/RESEARCH_BLUEPRINT.json", dest / "RESEARCH_BLUEPRINT.json")
        (dest / "RESEARCH_BLUEPRINT.md").write_text("\n\n".join(body) + "\n")
        record = read(work / "research_record.json")
        record["writing_stage"] = {k: value[k] for k in ("sources", "writer_additions", "unresolved", "core_mechanism_status")}
        save(dest / "research_record.json", record)
        save(dest / "completion.json", dict(mode=receipt["mode"], original_sha256=receipt["original_sha256"],
             acceptance_sha256=digest((stage / "acceptance.json").read_bytes()), files=hashes(dest),
             cited_files=cited, mechanism=value["core_mechanism_status"], checks=receipt["checks"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    start = sub.add_parser("start")
    start.add_argument("run", type=Path)
    start.add_argument("mode", choices=BASE)
    start.add_argument("--question", required=True)
    start.add_argument("--domain")
    start.add_argument("--name")
    start.add_argument("--lang", choices=("en", "zh"))
    start.add_argument("--model", help="Actual host-reported author model, when known")
    start.add_argument("--effort", help="Actual host-reported reasoning setting, when known")
    seal = sub.add_parser("freeze")
    seal.add_argument("run", type=Path)
    seal.add_argument("--domain")
    sub.add_parser("finish").add_argument("run", type=Path)
    args = ap.parse_args()
    try:
        if args.cmd == "start":
            prepare(args.run, args.mode, args.question, args.domain, args.name, args.lang, model=args.model, effort=args.effort)
            print(args.run / "initial_prompt.md")
        elif args.cmd == "freeze":
            freeze(args.run, args.domain)
            print(args.run / "blueprint/acceptance.json")
        else:
            finish(args.run)
            print(args.run / "delivery/completion.json")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        ap.exit(1, f"InsightPro: {exc}\n")


if __name__ == "__main__":
    main()

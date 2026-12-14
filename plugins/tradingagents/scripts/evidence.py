from datetime import date
from urllib.parse import urlsplit

DESKS = ("market", "sentiment", "news", "fundamentals")

def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_object(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def day(value):
    require(nonempty(value) and date.fromisoformat(value).isoformat() == value, "use YYYY-MM-DD")
    return value


def check_case(case, mode):
    fields = {"kind", "subject", "question", "as_of", "evidence", "debate_rounds", "risk_rounds"}
    if mode == 'reflect':
        fields |= {'decision', 'outcome'}
    require(isinstance(case, dict) and set(case) == fields, f"expected case fields {sorted(fields)}")
    require(case["kind"] in ("synthetic", "public"), "use synthetic or public evidence")
    require(nonempty(case["subject"]) and nonempty(case["question"]), "missing subject or question")
    cutoff = day(case["as_of"])
    for key in ("debate_rounds", "risk_rounds"):
        require(type(case[key]) is int and 1 <= case[key] <= 5, f"{key} must be 1..5")
    evidence = case["evidence"]
    require(isinstance(evidence, dict) and evidence, "expected evidence by ID")
    for ref, item in evidence.items():
        require(nonempty(ref) and isinstance(item, dict) and
                set(item) == {"desk", "source", "date", "fact"} and all(map(nonempty, item.values())),
                f"invalid evidence {ref}")
        require(item["desk"] in DESKS, f"{ref} has unknown desk")
        require(day(item["date"]) <= cutoff, f"{ref} is after as_of")
        if case["kind"] == "public":
            url = urlsplit(item["source"])
            require(url.scheme in ("http", "https") and url.hostname, f"{ref} needs a source URL")
    missing = set(DESKS) - {item["desk"] for item in evidence.values()}
    if mode == 'review':
        require(not missing, f"missing evidence for {sorted(missing)}")
    if mode == 'reflect':
        require(nonempty(case['decision']), 'missing original decision')
        outcome = case['outcome']
        require(isinstance(outcome, dict) and set(outcome) == {'date', 'fact', 'source'}
                and all(map(nonempty, outcome.values())), 'missing dated outcome')
        require(day(outcome['date']) > cutoff, 'outcome must follow as_of')
        if case['kind'] == 'public':
            url = urlsplit(outcome['source'])
            require(url.scheme in ('http', 'https') and url.hostname, 'outcome needs a source URL')

import re

from evidence import nonempty, require


def substantive(value):
    return nonempty(value) and len(re.findall(r'\w', value)) >= 4 and value.strip() not in {
        '已阅', '已回应', '同意', '收到', '无可奉告', 'noted', 'agreed', 'N/A'
    }

ACTIONS = {"Buy": "Buy", "Overweight": "Buy", "Hold": "Hold",
           "Underweight": "Sell", "Sell": "Sell"}


def check_turn(row, expected, allowed):
    step = expected["step"]
    require(isinstance(row, dict) and row.get("step") == step, f"expected {step}")
    require(set(row) == set(expected), f"{step} expects {sorted(expected)}")
    for key, value in expected.items():
        if key == "refs":
            refs = row[key]
            require(isinstance(refs, list) and refs and all(map(nonempty, refs)) and
                    len(refs) == len(set(refs)) and set(refs) <= allowed, f"{step} invalid refs")
        elif key in ('answers', 'scenarios'):
            entries = row[key]
            label = 'must answer' if key == 'answers' else 'must supply scenarios'
            require(isinstance(entries, dict) and entries.keys() == value.keys() and
                    all(map(substantive, entries.values())), f'{step} {label} {list(value)}')
            if key == 'scenarios':
                require(len(set(entries.values())) == 3, 'scenarios must differ')
        elif key == 'text':
            require(substantive(row[key]), f'{step} missing rationale')
        else:
            require(nonempty(row[key]) and (not value or row[key] == value), f"{step} invalid {key}")
    if step == "research_manager":
        require(row["recommendation"] in ACTIONS, "invalid recommendation")
    if step == "portfolio_manager":
        require(row["rating"] in ACTIONS or row["rating"] == "REVIEW", "invalid rating")
        require(not re.search(r'(?<![a-z])(?:buy|hold|sell|overweight|underweight|review)(?![a-z])',
                              row['text'], re.I), 'use only the rating field for a verdict')

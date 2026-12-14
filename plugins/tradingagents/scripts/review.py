"""Replay local evidence and issue only the next role's packet. No model or network calls."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence import DESKS, check_case, require, unique_object
from validate import ACTIONS, check_turn

ROLES = {
    'bull': 'bull-researcher', 'bear': 'bear-researcher',
    'challenge': 'bear-researcher', 'synthesis': 'research-manager',
    'research_manager': 'research-manager', 'trader': 'proposal-reviewer',
    'aggressive': 'aggressive-reviewer', 'conservative': 'conservative-reviewer',
    'neutral': 'neutral-reviewer', 'portfolio_manager': 'portfolio-manager',
    'before': 'research-manager', 'after': 'portfolio-manager',
}
RESEARCH = ('bull', 'bear')
RISK = ('aggressive', 'conservative', 'neutral')


def debate(roles, rounds, inputs, standing=()):
    history, latest = [], {}
    for number in range(1, rounds + 1):
        for role in roles:
            step = f'{role}.{number}'
            opponents = tuple(latest[r] for r in roles if r != role and r in latest)
            yield step, inputs + tuple(history), standing + opponents
            history.append(step)
            latest[role] = step
    return tuple(history), tuple(latest.values())


def route(case, mode, methods):
    if mode == 'reflect':
        yield 'before', (), ()
        yield 'after', ('before',), ('before',)
    elif mode == 'challenge':
        history = last = ()
        if 'debate' in methods:
            history, last = yield from debate(RESEARCH, case['debate_rounds'], ())
        else:
            yield 'challenge', (), ()
            history = last = ('challenge',)
        if 'risk' in methods:
            risks, latest = yield from debate(RISK, case['risk_rounds'], history)
            history += risks
            last += latest
        yield 'synthesis', history, last
    else:
        for desk in DESKS:
            yield desk, (), ()
        history, last = yield from debate(RESEARCH, case['debate_rounds'], DESKS)
        yield 'research_manager', history, last
        yield 'trader', ('research_manager', 'market'), ()
        history, last = yield from debate(RISK, case['risk_rounds'], DESKS + ('trader',), ('trader',))
        yield 'portfolio_manager', ('research_manager', 'trader') + history, ('trader',) + last


def template(step, replies, prior, fingerprint, methods):
    row = {'step': step, 'refs': [], 'text': ''}
    if fingerprint:
        row['case_sha256'] = fingerprint
    if replies:
        row['answers'] = dict.fromkeys(replies, '')
    if step == 'research_manager':
        row.update(recommendation='', strategy='')
    elif step == 'trader':
        row.update(action=ACTIONS[prior['research_manager']['recommendation']], condition='')
    elif step == 'portfolio_manager':
        row.update(rating='', revisit='')
    elif step == 'synthesis':
        row.update(falsifier='', unresolved='')
    elif step == 'before':
        row.update(process='', prediction='')
    elif step == 'after':
        row.update(attribution='', lesson='')
    if step == 'neutral.1' or (step == 'synthesis' and 'scenario' in methods and 'risk' not in methods):
        row['scenarios'] = dict.fromkeys(('bull', 'base', 'bear'), '')
    return row


def review(case, lines, mode='review', methods=()):
    check_case(case, mode)
    require(mode == 'challenge' or not methods, 'optional methods only apply to challenge')
    methods = sorted(set(methods))
    context = {k: case[k] for k in ('kind', 'subject', 'as_of', 'question')}
    if mode == 'reflect':
        context['decision'] = case['decision']
    binding = case if mode == 'review' else [mode, methods, case]
    fingerprint = hashlib.sha256(json.dumps(binding, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    records = {}
    evidence = case['evidence']
    for step, reads, replies in route(case, mode, methods):
        prior = {name: records[name] for name in reads}
        allowed = set(evidence)
        if step in DESKS:
            allowed = {ref for ref, item in evidence.items() if item['desk'] == step}
        elif mode == 'review':
            allowed = {ref for row in prior.values() for ref in row['refs']}
        expected = template(step, replies, prior, fingerprint if not records else None, methods)
        line = next(lines, None)
        if line is None:
            packet = {**context, 'mode': mode, 'methods': methods, 'status': 'next', 'next': step,
                      'role': ROLES.get(step.split('.')[0], 'host'), 'inputs': prior,
                      'evidence': {k: evidence[k] for k in sorted(allowed)}, 'template': expected}
            if step == 'after':
                packet['outcome'] = case['outcome']
            return packet
        row = json.loads(line, object_pairs_hook=unique_object)
        check_turn(row, expected, allowed)
        records[step] = row
    require(next(lines, None) is None, f'no turns allowed after {step}')
    result = {**context, 'mode': mode, 'methods': methods, 'steps': list(records), 'status': 'complete'}
    if mode == 'reflect':
        return {**result, 'before': records['before'], 'outcome': case['outcome'], 'after': records['after']}
    if mode == 'challenge':
        return {**result, 'challenge': records['synthesis'], 'arguments': list(records.values())[:-1]}
    decision = records['portfolio_manager']
    if decision['rating'] == 'REVIEW':
        result['status'] = 'review'
    return {**result, 'investment_plan': records['research_manager'], 'scenarios': records['neutral.1']['scenarios'],
            'trader_investment_plan': records['trader'], 'final_trade_decision': decision,
            'final_rating': decision['rating']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('review', 'challenge', 'reflect'), default='review')
    parser.add_argument('--method', action='append', choices=('debate', 'risk', 'scenario'), default=[])
    parser.add_argument('case', type=Path)
    parser.add_argument('turns', type=Path, nargs='?', help='JSONL transcript, or - for stdin')
    args = parser.parse_args()
    try:
        case = json.loads(args.case.read_text(encoding='utf-8'), object_pairs_hook=unique_object)
        if args.turns == Path('-'):
            lines = sys.stdin
        else:
            lines = iter(args.turns.read_text(encoding='utf-8').splitlines() if args.turns else ())
        result = review(case, lines, args.mode, args.method)
    except (OSError, ValueError) as error:
        print(f'Invalid review: {error}', file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())

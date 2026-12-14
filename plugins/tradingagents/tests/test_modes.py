import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / 'examples/case.json'
REFLECT = ROOT / 'examples/reflection.json'
LOG = ROOT / 'examples/turns.jsonl'


def run(case, rows, *options, reject=None):
    r = subprocess.run([sys.executable, '-IB', str(ROOT / 'scripts/review.py'), *options, str(case), '-'],
                       input=''.join(json.dumps(row) + '\n' for row in rows),
                       capture_output=True, text=True, timeout=10)
    if reject is not None:
        if r.returncode != 2 or r.stdout or reject not in r.stderr:
            raise AssertionError((r.returncode, r.stdout, r.stderr))
        return
    r.check_returncode()
    return json.loads(r.stdout)


class ModeTest(unittest.TestCase):
    def test_challenge_routes(self):
        scenarios = {'bull': '单量落实，交货提速', 'base': '验收后仍需谈判', 'bear': '验收推迟至年底'}
        for methods, steps in [([], ['challenge']), (['scenario'], ['challenge']),
                               (['debate'], ['bull.1', 'bear.1']),
                               (['risk'], ['challenge', 'aggressive.1', 'conservative.1', 'neutral.1']),
                               (['debate', 'risk'], ['bull.1', 'bear.1', 'aggressive.1', 'conservative.1', 'neutral.1'])]:
            with self.subTest(methods=methods):
                args = ['--mode', 'challenge']
                for name in methods:
                    args.extend(['--method', name])
                rows = []
                for step in steps + ['synthesis']:
                    packet = run(CASE, rows, *args)
                    self.assertEqual(packet['next'], step)
                    self.assertTrue((ROOT / 'agents' / (packet['role'] + '.md')).exists())
                    row = packet['template']
                    row.update(refs=['N1'], text='尚未承诺最低采购量。')
                    if 'answers' in row:
                        row['answers'] = dict.fromkeys(row['answers'], 'N1 未约定交货时间，不能确认收入。')
                    if step == 'neutral.1' or (step == 'synthesis' and 'scenario' in methods):
                        self.assertEqual(set(row['scenarios']), set(scenarios))
                        row['scenarios'] = scenarios
                    if step == 'synthesis':
                        row.update(falsifier='签约并披露交货时间', unresolved='订单金额仍未知')
                    rows.append(row)
                result = run(CASE, rows, *args)
                self.assertEqual(result['status'], 'complete')
                self.assertNotIn('final_rating', result)
                run(CASE, rows + rows[-1:], *args, reject='after synthesis')
                if methods == ['scenario']:
                    run(CASE, rows[:1], '--mode', 'challenge', reject='case_sha256')

    def test_no_hindsight_in_first_packet(self):
        args = ['--mode', 'reflect']
        before = run(REFLECT, [], *args)
        outcome = json.loads(REFLECT.read_text(encoding='utf-8'))['outcome']
        self.assertNotIn('outcome', before)
        self.assertNotIn(outcome['fact'], json.dumps(before, ensure_ascii=False))
        row = dict(before['template'], refs=['N1'], text='转单不保证按期交货。',
                   process='缺少交货时间', prediction='三季度确认收入')
        after = run(REFLECT, [row], *args)
        self.assertEqual(after['outcome'], outcome)
        self.assertEqual(after['inputs']['before'], row)
        end = dict(after['template'], refs=['N1'], text='交货时间晚于预期。',
                   answers={'before': 'N1 当时已缺交货条款。'}, attribution='误把订单当作交货', lesson='先查交货条款')
        result = run(REFLECT, [row, end], *args)
        self.assertEqual(result['status'], 'complete')
        self.assertNotIn('final_rating', result)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'case.json'
            case = json.loads(REFLECT.read_text(encoding='utf-8'))
            case['outcome']['date'] = case['as_of']
            path.write_text(json.dumps(case), encoding='utf-8')
            run(path, [], *args, reject='outcome must follow')
        run(CASE, [], *args, reject='expected case fields')
        run(CASE, [], '--method', 'risk', reject='only apply to challenge')

    def test_hollow_answer_and_duplicate_verdict(self):
        rows = [json.loads(line) for line in LOG.read_text(encoding='utf-8').splitlines()]
        run(CASE, rows[:5] + [dict(rows[5], answers={'bull.1': '已阅'})], reject='must answer')
        run(CASE, rows[:-1] + [dict(rows[-1], text='模拟终裁为 Hold。', rating='Buy')], reject='rating field')
        run(CASE, rows[:10] + [dict(rows[10], scenarios={})], reject='scenarios')

    def test_archives_have_one_core(self):
        with tempfile.TemporaryDirectory() as tmp:
            zip_path = Path(tmp) / 'plugin.zip'
            codex = Path(tmp) / 'tradingagents'
            for extra in [[], ['--codex']]:
                cmd = [sys.executable, '-IB', str(ROOT / 'build.py'), *extra, '--output', str(codex if extra else zip_path)]
                subprocess.run(cmd, check=True, capture_output=True)
                subprocess.run(cmd, check=True, capture_output=True)
            with zipfile.ZipFile(zip_path) as archive:
                names = set(archive.namelist())
                skills = {f'skills/{key}/SKILL.md' for key in ('help', 'auto-mode', 'challenge', 'review', 'reflect')}
                self.assertEqual({n for n in names if n.endswith('SKILL.md')}, skills)
                self.assertEqual(len([n for n in names if n.startswith('agents/')]), 8)
                for name in names:
                    data = archive.read(name)
                    if name in skills:
                        self.assertIn('disable-model-invocation: true', data.decode().split('\n---\n')[0])
                    elif not name.startswith('.claude-plugin/'):
                        self.assertEqual(data, (codex / name).read_bytes())
                    if name.endswith('.md'):
                        for target in re.findall(r'(?:methods|references|playbooks)/[a-z-]+\.md', data.decode()):
                            self.assertIn(target, names)
                extracted = Path(tmp) / 'loaded'
                archive.extractall(extracted)
                result = subprocess.run([sys.executable, '-IB', str(extracted / 'scripts/review.py'),
                                         str(extracted / 'examples/case.json'), str(extracted / 'examples/turns.jsonl')],
                                        cwd=tmp, text=True, capture_output=True, check=True)
                self.assertEqual(json.loads(result.stdout)['final_rating'], 'Hold')


if __name__ == '__main__':
    unittest.main()

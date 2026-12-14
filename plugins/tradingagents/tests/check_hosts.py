"""Optional CLI discovery smoke test. No model turn, installation or account required."""
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
COMMANDS = {'help', 'auto-mode', 'challenge', 'review', 'reflect'}
ROLES = {'bull-researcher', 'bear-researcher', 'research-manager', 'proposal-reviewer',
         'aggressive-reviewer', 'conservative-reviewer', 'neutral-reviewer', 'portfolio-manager'}


def claude(work, env, plugin):
    cmd = ['claude', '-p', '--strict-mcp-config', '--setting-sources', 'project',
           '--no-session-persistence', '--verbose', '--input-format', 'stream-json',
           '--output-format', 'stream-json']
    if plugin:
        cmd.extend(['--plugin-dir', str(plugin)])
    request = {'type': 'control_request', 'request_id': '1', 'request': {'subtype': 'initialize'}}
    r = subprocess.run(cmd, input=json.dumps(request) + '\n', env=env, cwd=work,
                       text=True, capture_output=True, check=True, timeout=25)
    frames = map(json.loads, r.stdout.splitlines())
    info = next(f['response']['response'] for f in frames if f['type'] == 'control_response')
    if 'review' not in [c['name'] for c in info['commands']]:
        raise RuntimeError('project review command missing')
    for key, names in [('commands', COMMANDS), ('agents', ROLES)]:
        actual = sorted(x['name'] for x in info[key] if x['name'].startswith('tradingagents:'))
        expected = sorted('tradingagents:' + name for name in names) if plugin else []
        if actual != expected:
            raise RuntimeError((key, actual, expected))
    print('Claude', info['claude_code_version'], plugin.name if plugin else 'no plugin', 'OK')


async def codex(work, env):
    proc = await asyncio.create_subprocess_exec('codex', 'app-server', '--listen', 'stdio://',
        cwd=work, env=env, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, limit=2**22)
    try:
        for msg in [{'id': 1, 'method': 'initialize', 'params': {'clientInfo': {'name': 'probe', 'version': '1.0'}}},
                    {'method': 'initialized'}, {'id': 2, 'method': 'skills/list', 'params': {'cwds': [str(work)]}}]:
            proc.stdin.write((json.dumps(msg) + '\n').encode())
            if 'id' not in msg:
                continue
            while True:
                frame = json.loads(await proc.stdout.readline())
                if frame.get('id') == msg['id']:
                    break
            if 'error' in frame:
                raise RuntimeError(frame['error'])
        data = frame['result']['data'][0]
        found = [(s['scope'], s['enabled']) for s in data['skills'] if s['name'] == 'tradingagents']
        if found != [('repo', True)]:
            raise RuntimeError((found, data['errors']))
        print('Codex skills/list: tradingagents repo enabled')
    finally:
        proc.stdin.close()
        try:
            await asyncio.wait_for(proc.wait(), 4)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()


def verify(tmp):
    home = tmp / 'home'
    work = tmp / 'work'
    (work / '.git').mkdir(parents=True)
    (home / '.codex').mkdir(parents=True)
    env = dict(PATH=os.environ['PATH'], HOME=str(home), LANG='en_US.UTF-8',
               CLAUDE_CONFIG_DIR=str(home / '.claude'), CODEX_HOME=str(home / '.codex'),
               CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC='1', ANTHROPIC_API_KEY='offline-placeholder',
               ANTHROPIC_BASE_URL='http://127.0.0.1:1', OPENAI_BASE_URL='http://127.0.0.1:1')
    existing = work / '.claude/skills/review'
    existing.mkdir(parents=True)
    (existing / 'SKILL.md').write_text('---\nname: review\ndescription: Project stub\n---\nDo nothing.\n')
    build = [sys.executable, '-IB', str(ROOT / 'build.py')]
    archive = tmp / 'tradingagents.zip'
    subprocess.run(build + ['--output', archive], check=True)
    subprocess.run(build + ['--codex', '--output', work / '.agents/skills/tradingagents'], check=True)
    subprocess.run(['claude', 'plugin', 'validate', str(ROOT), '--strict', '--json'], cwd=work,
                   env=env, text=True, capture_output=True, check=True, timeout=25)
    for plugin in (None, ROOT, archive, None):
        claude(work, env, plugin)
    asyncio.run(asyncio.wait_for(codex(work, env), 25))


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(dir=ROOT.parent) as scratch:
        verify(Path(scratch))

"""Build a deterministic Claude plugin or a standalone Codex skill from the same sources."""
import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parent
MANIFEST = '.claude-plugin/plugin.json'
VERSION = json.loads((ROOT / MANIFEST).read_text(encoding='utf-8'))['version']
CODEX = '''---
name: tradingagents
description: 手动选择 TradingAgents 投研质询、投委会评审或历史复盘。仅使用用户指定的公开或合成材料。
---

ROOT 为本 SKILL.md 所在目录。按 references/routing.md 选择，help 只解释，auto-mode 选择后直接执行。
显式 challenge、review、reflect 直接按表中 playbook 执行。用户没指定模式时按 auto-mode 处理。
给 Codex 用户展示命令时，将 /tradingagents:模式 改为 $tradingagents 模式。不要尝试调用 Claude 插件。
'''


def files(codex):
    if codex:
        yield 'SKILL.md', CODEX.encode()
        yield 'agents/openai.yaml', b'policy:\n  allow_implicit_invocation: false\n'
    else:
        yield MANIFEST, (ROOT / MANIFEST).read_bytes()
        for path in sorted(ROOT.glob('skills/*/SKILL.md')):
            yield path.relative_to(ROOT).as_posix(), path.read_bytes()
    patterns = ['agents/*.md', 'methods/*.md', 'references/*.md', 'playbooks/*.md',
                'scripts/*.py', 'examples/case.json', 'examples/turns.jsonl', 'examples/reflection.json']
    for pattern in patterns:
        for path in sorted(ROOT.glob(pattern)):
            yield path.relative_to(ROOT).as_posix(), path.read_bytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--codex', action='store_true', help='Export one skill directory, not a plugin ZIP')
    parser.add_argument('--output', type=Path, help='New ZIP path or new Codex skill directory')
    args = parser.parse_args()
    output = args.output or ROOT.parents[1] / 'generated' / (
        'tradingagents' if args.codex else f'tradingagents-{VERSION}.zip')
    payload = dict(files(args.codex))
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.codex:
        if output.exists():
            if not all((output / name).is_file() and (output / name).read_bytes() == data
                       for name, data in payload.items()):
                parser.error('existing skill differs; choose another --output')
        else:
            output.mkdir()
            for name, data in payload.items():
                target = output / name
                target.parent.mkdir(exist_ok=True)
                target.write_bytes(data)
    elif output.exists():
        with ZipFile(output) as archive:
            if archive.namelist() != list(payload) or any(archive.read(k) != v for k, v in payload.items()):
                parser.error('existing archive differs; choose another --output')
    else:
        with ZipFile(output, 'x') as archive:
            for name, data in payload.items():
                archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    print(output.resolve())


if __name__ == '__main__':
    main()

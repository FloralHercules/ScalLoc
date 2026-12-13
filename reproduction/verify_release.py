"""Verify the frozen reproduction inventory without importing model libraries."""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
IGNORED = {'__pycache__', '.pytest_cache', '.ruff_cache'}
SECRET_PATTERNS = (r'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----',
                   r'\bhf_[A-Za-z0-9]{25,}\b', r'\bgh[pousr]_[A-Za-z0-9]{30,}\b',
                   r'\bgithub_pat_[A-Za-z0-9_]{30,}\b')


def inventory(root):
    files = []
    for p in sorted(root.rglob('*'), key=lambda p: p.relative_to(root).as_posix()):
        rel = p.relative_to(root)
        if any(x in IGNORED for x in rel.parts) or p.suffix in {'.pyc', '.pyo'}:
            continue
        if p.name == 'config.local.json' or (p.name.startswith('local-') and p.suffix == '.json'):
            continue
        if p.is_symlink():
            raise ValueError(f'Symlink in source inventory: {rel.as_posix()}')
        if p.is_file() and rel.as_posix() != 'release_manifest.json':
            raw = p.read_bytes()
            files.append({'path': rel.as_posix(), 'bytes': len(raw),
                          'sha256': hashlib.sha256(raw).hexdigest()})
    return files


def verify(root=HERE):
    expected = json.loads((root/'release_manifest.json').read_text(encoding='utf-8'))
    actual = inventory(root)
    a = {x['path']: x for x in actual}
    b = {x['path']: x for x in expected['files']}
    if len(b) != len(expected['files']):
        raise ValueError('Duplicate path in release inventory')
    if a != b:
        changed = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
        raise ValueError('Release inventory mismatch: ' + ', '.join(changed))
    scripts = 0
    for row in actual:
        path = root/row['path']
        raw = path.read_bytes()
        text = raw.decode('utf-8-sig')
        if any(re.search(pattern, text) for pattern in SECRET_PATTERNS):
            raise ValueError(f'Potential credential in {row["path"]}; value suppressed')
        if path.suffix == '.py':
            ast.parse(text, filename=row['path'])
            scripts += 1
    return {'passed': True, 'files': len(actual), 'python_sources': scripts,
            'bytes': sum(x['bytes'] for x in actual), 'model_inference': False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=HERE)
    args = p.parse_args()
    print(json.dumps(verify(args.root), indent=2))


if __name__ == '__main__':
    main()

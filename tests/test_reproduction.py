"""Portable release checks with real archived numerical evidence, no GPU."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_reproduction_inventory():
    path = ROOT/'reproduction/verify_release.py'
    spec = importlib.util.spec_from_file_location('reproduction_inventory', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.verify()
    assert result['passed'] and result['python_sources'] > 30


def test_archived_numerical_consistency(tmp_path):
    subprocess.run([sys.executable, str(ROOT/'reproduction/statistics/reproduce_tables.py'),
                    '--output', str(tmp_path/'tables')], cwd=tmp_path, check=True)
    result = json.loads((tmp_path/'tables/validation.json').read_text(encoding='utf-8'))
    assert result['status'] == 'passed'
    assert result['methods'] == 12
    assert result['trajectories_per_method'] == 216
    assert result['frames_per_method'] == 28112
    assert result['inference_run'] is False


def test_inventory_order_is_platform_independent(tmp_path):
    spec = importlib.util.spec_from_file_location('inventory_portability', ROOT/'reproduction/verify_release.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path/'Z.py').write_text('x = 1\n', encoding='utf-8')
    (tmp_path/'a.py').write_text('x = 2\n', encoding='utf-8')
    rows = module.inventory(tmp_path)
    assert [row['path'] for row in rows] == ['Z.py', 'a.py']
    (tmp_path/'release_manifest.json').write_text(json.dumps({'files': rows[::-1]}), encoding='utf-8')
    assert module.verify(tmp_path)['passed']

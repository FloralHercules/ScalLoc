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

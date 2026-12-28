"""Runs tools/validate_repo.py so a local `pytest` covers the static CI checks too."""
import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_static_repository_checks(capsys):
    spec = importlib.util.spec_from_file_location("validate_repo", REPO_ROOT / "tools" / "validate_repo.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    code = module.main()
    out = capsys.readouterr().out
    assert code == 0, out

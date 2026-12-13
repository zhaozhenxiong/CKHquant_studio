"""Exercise the package launcher without user data or a listening socket."""
import os
from pathlib import Path
import subprocess
import sys


def test_clean_demo(tmp_path):
    code = """
import os
from pathlib import Path
import khquant_studio as studio

def verify(port, preview):
    from my_strategy.model_registry.registry import ModelRegistry, read_only_registry
    from my_strategy.research_workbench import cli, expert_api
    assert port == 8126 and preview
    db = Path(os.environ['KHQUANT_RAW_DB'])
    assert db.is_file() and db.name != 'private.db'
    assert cli._market()['latest_stocks'] == 8
    assert '只读演示' in cli._release_snapshot(read_only=True)[0]['/'][0].decode()
    ModelRegistry()
    with read_only_registry():
        assert expert_api._market_runs({})['runs'] == []
        assert expert_api._study_defaults()['date_limits']['first_possible_evaluation'] is None
    return 0

studio._serve = verify
assert studio.main() == 0
assert not Path(os.environ['KHQUANT_RAW_DB']).exists()
"""
    env = {**os.environ, "KHQUANT_RAW_DB": str(tmp_path / "private.db")}
    result = subprocess.run([sys.executable, "-B", "-c", code, "demo"], env=env, cwd=Path(__file__).resolve().parents[1],
                            capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "private.db").exists()


def test_serve_requires_real_inputs(tmp_path):
    env = {key: value for key, value in os.environ.items() if not key.startswith("KHQUANT_")}
    env["KHQUANT_STUDIO_HOME"] = str(tmp_path)
    result = subprocess.run([sys.executable, "-B", "-m", "khquant_studio", "serve", "--no-scheduler"],
                            env=env, cwd=Path(__file__).resolve().parents[1], capture_output=True, timeout=15)
    assert result.returncode == 2 and b"KHQUANT_RAW_DB" in result.stderr
    assert not list(tmp_path.iterdir())

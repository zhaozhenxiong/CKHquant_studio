"""Exercise the package launcher without user data or a listening socket."""
import os
import subprocess
import sys
from pathlib import Path


def test_archive_history_run_names(tmp_path, monkeypatch):
    from my_strategy.core import paths, run_context

    monkeypatch.setattr(paths, "ARTIFACT_RUNS_ROOT", tmp_path)
    monkeypatch.setattr(run_context, "_git_output", lambda *args: "")
    for task in ("v3-history", "v3-history-replay"):
        ctx = run_context.create_run_context(task=task, as_of_date="2026-01-05")
        assert ctx.run_id.endswith(f"-{task}-studio300")
        assert ctx.git_commit == "NO_GIT"
        assert run_context.make_run_id(task=task, commit="abcdef123456").endswith("-abcdef123456")
    assert run_context.make_run_id(task="other").endswith("-NO_GIT")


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
    import khquant_studio_demo as demo
    assert '只读演示' in demo.assets()['/'][0].decode()
    app = demo.Demo()
    assert app.read("/api/health", {})["read_only"]
    assert app.read("/api/health", {})["schedulers"] == {}
    results = app.read("/api/v3/recap", {})
    assert len(results["daily"]) == 112
    assert results["daily"][0]["equity"] == demo.CASH
    assert all(t["date"] > t["signal_date"] for t in results["trades"])
    assert all(r["cash"] >= 0 for r in results["daily"])
    picks = app.read("/api/v3/recap-day", {})["stocks"]
    assert len(picks) == 8 and picks[0]["rank"] == 1
    chart = app.read("/api/v3/stock", {"stock": picks[0]["stock"]})
    assert chart["history"][-1]["score"] == picks[0]["score"]
    assert chart["structure"]["bars"][-1]["close"] == picks[0]["price"]
    assert all(abs(r["score"] - sum(r["contributions"].values())) < 1e-9 for r in chart["history"])
    groups = app.read("/api/v3/recap-outcomes", {})["groups"]
    assert all(g["return_pct"] is None for g in groups)
    try:
        app.read("/api/v3/stock", {"stock": "../private.db"})
    except ValueError:
        pass
    else:
        raise AssertionError("accepted unknown stock")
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
                            check=False, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "private.db").exists()


def test_serve_requires_real_inputs(tmp_path):
    env = {key: value for key, value in os.environ.items() if not key.startswith("KHQUANT_")}
    env["KHQUANT_STUDIO_HOME"] = str(tmp_path)
    result = subprocess.run([sys.executable, "-B", "-m", "khquant_studio", "serve", "--no-scheduler"],
                            env=env, cwd=Path(__file__).resolve().parents[1], check=False, capture_output=True, timeout=15)
    assert result.returncode == 2 and b"KHQUANT_RAW_DB" in result.stderr
    assert not list(tmp_path.iterdir())


def test_demo_refuses_workbench_port(tmp_path):
    env = {**os.environ, "KHQUANT_RAW_DB": str(tmp_path / "private.db")}
    result = subprocess.run([sys.executable, "-B", "-m", "khquant_studio", "demo", "--port", "8124"],
                            env=env, cwd=Path(__file__).resolve().parents[1], check=False, capture_output=True, timeout=15)
    assert result.returncode == 2 and b"8124" in result.stderr
    assert not list(tmp_path.iterdir())

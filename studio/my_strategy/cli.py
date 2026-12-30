#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Unified KHQuant command line entrypoint.

The CLI keeps local Python and Docker workflows aligned. It delegates to the
existing project scripts so behavior stays consistent with the established
entrypoints.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


SCRIPT_COMMANDS = {
    "update-data": ["my_strategy/scripts/update_daily_data.py"],
    "train-models": ["my_strategy/train_and_select_models.py"],
    "train-backtest-fast": ["my_strategy/scripts/train_backtest_fast.py"],
    "train-ml": ["my_strategy/train_ml_model.py"],
    "train-dl": ["my_strategy/train_deep_model.py"],
    "train-rl": ["my_strategy/train_rl_agent.py"],
    "screen-fast": ["my_strategy/scripts/fast_market_screen.py"],
    "factor-snapshots": ["my_strategy/scripts/build_factor_snapshots.py"],
    "backtest": ["my_strategy/run_multi_agent_backtest.py"],
    "backtest-batch": ["my_strategy/scripts/batch_multi_agent_backtest.py"],
    "backtest-fast": ["my_strategy/scripts/batch_multi_agent_backtest.py", "--fast", "--workers", "auto"],
    "verify-db": ["my_strategy/scripts/migrate_db_first_storage.py", "--verify-db-first", "--cleanup-dry-run"],
    "model-db-sync": ["my_strategy/scripts/migrate_db_first_storage.py", "--migrate-model-artifacts"],
    "maintenance": ["my_strategy/maintenance.py"],
    "benchmark": ["my_strategy/scripts/benchmark_runtime.py"],
    "benchmark-train-data": ["my_strategy/scripts/benchmark_training_dataset.py"],
    "implementation-run": ["my_strategy/scripts/implementation_run.py"],
    "parity-diagnostics": ["my_strategy/scripts/parity_diagnostics.py"],
    "research-workbench": ["-m", "my_strategy.research_workbench.cli", "serve"],
    "research-run": ["-m", "my_strategy.research_workbench.cli", "run"],
    "research-evidence-index": ["-m", "my_strategy.research_workbench.evidence_store"],
    "research-evidence-evaluate": ["-m", "my_strategy.research_workbench.evidence_evaluate"],
    "research-rag-training": ["-m", "my_strategy.research_workbench.rag_training"],
    "research-rag-optimization": ["-m", "my_strategy.research_workbench.rag_optimization"],
    "research-rag-shadow": ["-m", "my_strategy.research_workbench.rag_shadow"],
    "research-rag-expert-fusion": ["-m", "my_strategy.research_workbench.rag_expert_fusion_cli"],
    "latent-quant": ["-m", "my_strategy.latent_quant.runner"],
    "latent-quant-overseas": ["-m", "my_strategy.latent_quant.overseas_runner"],
    "latent-quant-forward": ["-m", "my_strategy.latent_quant.forward"],
    "latent-quant-forward-prepare": ["-m", "my_strategy.latent_quant.forward_prepare"],
    "latent-quant-forward-accept": ["-m", "my_strategy.latent_quant.forward_accept"],
    "doctor": ["my_strategy/scripts/docker_runtime_doctor.py"],
}


def require_legacy_command() -> None:
    """Fail closed when a legacy writer or worker is invoked outside this CLI."""
    from my_strategy.research_workbench import v3_runtime

    if v3_runtime.enabled():
        raise SystemExit("V3 已接管，旧版研究、训练、选优及更新入口已停用。")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="KHQuant unified CLI")
    parser.add_argument("command", choices=sorted(SCRIPT_COMMANDS))
    parser.add_argument("args", nargs=argparse.REMAINDER, help="Arguments passed through to the selected command.")
    return parser


def main(argv: list[str] | None = None) -> int:
    ns = build_parser().parse_args(argv)
    entry = SCRIPT_COMMANDS[ns.command]
    if ns.command not in {"doctor", "verify-db", "research-workbench", "package", "maintenance"}:
        if not __package__ and str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))
        from my_strategy.research_workbench import v3_runtime

        if v3_runtime.enabled():
            if ns.command != "update-data":
                print("V3 已接管，请使用 V3 工作台的原生训练、评分和回放入口。", file=sys.stderr)
                return 2
            if not v3_runtime.settings()["market"]:
                print("V3 行情更新已暂停，禁止补采和核验。", file=sys.stderr)
                return 2
            entry = ["-B", "-m", "my_strategy.research_workbench.market_update"]
    command = [sys.executable, *entry, *ns.args]
    completed = subprocess.run(command, cwd=PROJECT_ROOT)
    return int(completed.returncode)


if __name__ == "__main__":
    raise SystemExit(main())

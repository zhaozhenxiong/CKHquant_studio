"""CLI and read-only workbench routes for the separate 120-stock fusion strategy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3
from urllib.parse import parse_qs

from my_strategy.core.paths import artifact_run_dir
from my_strategy.model_registry import rag_expert_fusion_release as release
from . import rag_expert_fusion_study as study, rag_shadow


PREFIX = "/api/rag-expert-fusion/"


def handle_get(handler, path: str, query: str) -> bool:
    if not path.startswith(PREFIX):
        return False
    action = path.removeprefix(PREFIX)
    try:
        params = parse_qs(query, keep_blank_values=True, max_num_fields=2)
        if action == "status" and not params:
            handler._json(200, release.status())
        elif action == "signal" and (not params or set(params) == {"as_of"} and len(params["as_of"]) == 1):
            as_of = rag_shadow._day(params["as_of"][0]) if params else None
            handler._json(200, release.signal(as_of))
        elif action == "report" and set(params) == {"run_id"} and len(params["run_id"]) == 1:
            report = study.load_development_report(params["run_id"][0], verify_artifacts=False)
            keys = ("run_id", "sessions", "decision", "baseline", "development", "regimes", "accounting",
                    "prior_holdout_opened", "qualified_forward_sessions")
            handler._json(200, {**{name: report[name] for name in keys if name in report},
                                "promotion": release.compare_returns(report)})
        else:
            handler._json(404 if action not in {"status", "report", "signal"} else 400,
                          {"message": "融合策略接口或参数无效。"})
    except FileNotFoundError:
        handler._json(404, {"message": "指定版本没有融合报告。"})
    except (OSError, RuntimeError, sqlite3.Error):
        handler._json(503, {"message": "融合策略证据暂时无法核验。"})
    except ValueError as error:
        handler._json(400, {"message": str(error)})
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for command in ("prepare", "status", "rollback"):
        commands.add_parser(command)
    commands.add_parser("accept").add_argument("--action-evidence", type=Path)
    commands.add_parser("signal").add_argument("--date", type=rag_shadow._day)
    for command in ("run", "lock", "publish"):
        commands.add_parser(command).add_argument("--run-id", required=True)
    commands.add_parser("capture").add_argument("--date", required=True, type=rag_shadow._day)
    config = parser.parse_args()
    try:
        result = _command(config)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    blocked = {"accept": {"blocked"}, "capture": {"abstain", "not_locked"}}
    return 2 if result.get("status") in blocked.get(config.action, ()) else 0


def _command(config) -> dict:
    if config.action == "prepare":
        return study.prepare()
    if config.action == "run":
        result = study.run(config.run_id)
        candidate = release.register_development(config.run_id)
        return {"run_id": config.run_id, "model_id": candidate.model_id, "decision": result["decision"],
                "report": str(artifact_run_dir(config.run_id, create=False) / "reports" / study.REPORT)}
    if config.action == "status":
        return release.status()
    if config.action == "publish":
        return release.publish(config.run_id)
    if config.action == "rollback":
        return release.rollback()
    if config.action == "signal":
        return release.signal(config.date)
    from . import rag_expert_fusion_live as live

    if config.action == "lock":
        study.load_development_report(config.run_id)
        folder = artifact_run_dir(config.run_id, create=False)
        return live.lock(folder / "reports" / study.REPORT)
    if config.action == "capture":
        return live.capture(config.date)
    return live.accept(action_evidence=config.action_evidence)


if __name__ == "__main__":
    raise SystemExit(main())

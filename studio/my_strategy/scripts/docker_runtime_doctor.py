#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Diagnose KHQuant native/Docker runtime integration."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_strategy.core.paths import AI_AGENT_SCREEN_ROOT, ARTIFACT_ROOT, DATA_ROOT, PROJECT_ROOT as KH_PROJECT_ROOT  # noqa: E402
from my_strategy.storage.db_paths import processed_db_path, raw_db_path, storage_mode  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose KHQuant Docker/native runtime wiring.")
    parser.add_argument("--json", action="store_true", help="print the full JSON payload")
    parser.add_argument("--strict", action="store_true", help="return non-zero when required runtime checks fail")
    parser.add_argument("--expect-docker", action="store_true", help="fail strict mode unless running inside Docker")
    parser.add_argument("--expect-native", action="store_true", help="fail strict mode when running inside Docker")
    parser.add_argument("--check-write", action="store_true", help="create and remove tiny probe files in runtime directories")
    return parser.parse_args()


def inside_docker() -> bool:
    if Path("/.dockerenv").exists():
        return True
    text = ""
    try:
        text = Path("/proc/1/cgroup").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        pass
    return "docker" in text.lower() or "containerd" in text.lower()


def module_version(module_name: str) -> dict[str, Any]:
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        return {"name": module_name, "ok": False, "version": "", "error": str(exc)}
    version = getattr(module, "__version__", "")
    return {"name": module_name, "ok": True, "version": str(version), "error": ""}


def torch_report() -> dict[str, Any]:
    report = module_version("torch")
    if not report["ok"]:
        return report
    try:
        import torch  # type: ignore

        report.update(
            {
                "cuda_available": bool(torch.cuda.is_available()),
                "cuda_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
                "mps_available": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
            }
        )
    except Exception as exc:
        report["error"] = str(exc)
    return report


def path_report(name: str, path: Path, *, expect_dir: bool, check_write: bool) -> dict[str, Any]:
    exists = path.exists()
    kind_ok = path.is_dir() if expect_dir else path.is_file()
    parent_exists = path.parent.exists()
    writable = None
    write_error = ""
    if check_write:
        probe_dir = path if expect_dir else path.parent
        try:
            probe_dir.mkdir(parents=True, exist_ok=True)
            probe = probe_dir / ".khquant_doctor_write_test"
            probe.write_text("ok\n", encoding="utf-8")
            probe.unlink(missing_ok=True)
            writable = True
        except Exception as exc:
            writable = False
            write_error = str(exc)
    return {
        "name": name,
        "path": str(path),
        "exists": bool(exists),
        "parent_exists": bool(parent_exists),
        "kind_ok": bool(kind_ok),
        "expect": "dir" if expect_dir else "file",
        "writable": writable,
        "write_error": write_error,
    }


def env_report() -> dict[str, str]:
    keys = [
        "KHQUANT_DATA_ROOT",
        "KHQUANT_RAW_DB",
        "KHQUANT_PROCESSED_DB",
        "KHQUANT_STORAGE_MODE",
        "KHQUANT_ARTIFACT_ROOT",
        "KHQUANT_OUTPUT_ROOT",
        "PYTHONPATH",
        "TZ",
    ]
    return {key: os.environ.get(key, "") for key in keys}


def build_payload(args: argparse.Namespace) -> dict[str, Any]:
    path_checks = [
        path_report("project_root", KH_PROJECT_ROOT, expect_dir=True, check_write=False),
        path_report("data_root", DATA_ROOT, expect_dir=True, check_write=args.check_write),
        path_report("raw_db_parent", raw_db_path().parent, expect_dir=True, check_write=args.check_write),
        path_report("processed_db_parent", processed_db_path().parent, expect_dir=True, check_write=args.check_write),
        path_report("artifact_root", ARTIFACT_ROOT, expect_dir=True, check_write=args.check_write),
        path_report("output_root", AI_AGENT_SCREEN_ROOT, expect_dir=True, check_write=args.check_write),
        path_report("raw_db", raw_db_path(), expect_dir=False, check_write=False),
        path_report("processed_db", processed_db_path(), expect_dir=False, check_write=False),
    ]
    dependencies = [
        module_version("numpy"),
        module_version("pandas"),
        module_version("sklearn"),
        module_version("yaml"),
        torch_report(),
    ]
    runtime = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "inside_docker": inside_docker(),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "storage_mode": storage_mode(),
        "cwd": str(Path.cwd()),
    }
    failures: list[str] = []
    if args.expect_docker and not runtime["inside_docker"]:
        failures.append("expected Docker runtime but current process is native")
    if args.expect_native and runtime["inside_docker"]:
        failures.append("expected native runtime but current process is Docker")
    for item in path_checks:
        if item["name"] in {"project_root", "data_root", "raw_db_parent", "processed_db_parent", "artifact_root", "output_root"}:
            if not item["exists"]:
                failures.append(f"{item['name']} missing: {item['path']}")
            if item["writable"] is False:
                failures.append(f"{item['name']} not writable: {item['write_error']}")
    for item in dependencies:
        if item["name"] in {"numpy", "pandas", "sklearn", "yaml"} and not item["ok"]:
            failures.append(f"required dependency missing: {item['name']} ({item['error']})")
    return {
        "status": "failed" if failures else "success",
        "runtime": runtime,
        "environment": env_report(),
        "paths": path_checks,
        "dependencies": dependencies,
        "failures": failures,
    }


def print_human(payload: dict[str, Any]) -> None:
    runtime = payload["runtime"]
    print(f"KHQuant runtime doctor: {payload['status']}")
    print(f"runtime: {'docker' if runtime['inside_docker'] else 'native'} python={runtime['python']} storage={runtime['storage_mode']}")
    for item in payload["paths"]:
        marker = "OK" if item["exists"] else "MISS"
        if item["writable"] is False:
            marker = "NO-WRITE"
        print(f"{marker:8} {item['name']}: {item['path']}")
    versions = ", ".join(f"{item['name']}={item.get('version') or 'missing'}" for item in payload["dependencies"])
    print(f"deps: {versions}")
    for failure in payload["failures"]:
        print(f"FAIL: {failure}")


def main() -> int:
    args = parse_args()
    if args.expect_docker and args.expect_native:
        raise SystemExit("--expect-docker and --expect-native are mutually exclusive")
    payload = build_payload(args)
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print_human(payload)
    return 1 if args.strict and payload["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

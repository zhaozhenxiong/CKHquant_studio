"""Manage the current user's opt-in KHQuant 8124 login shortcut on Windows.

Status is read-only. Install captures only the documented workbench paths, pins
a clean detached release and uses its own pythonw entry at the next login.
"""

from __future__ import annotations

import argparse
import ctypes
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory


TITLE = "KHQuant Workbench 8124"
SCRIPT = Path("my_strategy/scripts/workbench_autostart.py")
WATCHDOG = "my_strategy.research_workbench.workbench_watchdog"
FILES = {"universe": "roster.csv", "classification": "industries/capco-industries.csv",
         "benchmark": "csi300.csv", "adjusted": "hfq-market/verified_market_hfq.parquet",
         "execution-reference": "hfq-market/sina_klc_market_reference.parquet"}
ENV = ("DATA_ROOT", "ARTIFACT_ROOT", "OUTPUT_ROOT", "RAW_DB", "PROCESSED_DB",
       "MODEL_REGISTRY", "MODEL_REGISTRY_SNAPSHOT")
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# Pass all paths as data. WScript.Shell ships with Windows and supports Unicode
# shortcuts without adding pywin32 or relying on the Run key command length.
_SHORTCUT = r"""
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$request = $env:KHQUANT_SHORTCUT_REQUEST | ConvertFrom-Json
$shell = New-Object -ComObject WScript.Shell
$link = $shell.CreateShortcut($request.path)
if ($request.write) {
    $link.TargetPath = $request.write.target
    $link.Arguments = $request.write.arguments
    $link.WorkingDirectory = $request.write.root
    $link.Description = $request.write.description
    $link.Save()
    $link = $shell.CreateShortcut($request.path)
}
[Console]::WriteLine((@{target=$link.TargetPath; root=$link.WorkingDirectory;
    arguments=$link.Arguments; description=$link.Description} | ConvertTo-Json -Compress))
"""


def _startup() -> Path:
    if os.name != "nt":
        raise OSError("登录启动设置仅支持 Windows。")
    path = ctypes.create_unicode_buffer(260)
    if ctypes.windll.shell32.SHGetFolderPathW(None, 7, None, 0, path) or not path.value:  # CSIDL_STARTUP
        raise OSError("无法定位当前用户的启动文件夹。")
    return Path(path.value)


def _shortcut(path: Path, write: dict | None = None) -> dict:
    shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    request = json.dumps({"path": str(path), "write": write})
    result = subprocess.run([str(shell), "-NoProfile", "-NonInteractive", "-Command", _SHORTCUT],
                            env={**os.environ, "KHQUANT_SHORTCUT_REQUEST": request}, capture_output=True,
                            timeout=20, creationflags=HIDDEN, check=True)
    return json.loads(result.stdout.decode("utf-8-sig"))


def _stamp(link: dict) -> str:
    fields = [os.path.normcase(link["target"]), os.path.normcase(link["root"]), link["arguments"]]
    return f"{TITLE} / managed v1 / " + hashlib.sha256(json.dumps(fields).encode()).hexdigest()


def _profile_path(digest: str) -> Path:
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("启动配置标识无效。")
    return Path(os.environ["LOCALAPPDATA"]) / "KHQuant" / f"workbench-8124-{digest}.json"


def _profile(digest: str) -> dict:
    data = _profile_path(digest).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("启动配置已变化，拒绝使用或删除。")
    return json.loads(data)


def _save(profile: dict, digest: str) -> None:
    data = json.dumps(profile, sort_keys=True).encode()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("快捷方式与启动配置不一致。")
    target = _profile_path(digest)
    if target.exists():
        _profile(digest)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        staged = Path(temp) / target.name
        staged.write_bytes(data)
        staged.rename(target)


def _manage(folder: Path, action: str, desired: dict | None = None, *, dry_run: bool = False) -> dict:
    """Install, replace or remove only a shortcut whose ownership stamp still matches."""
    path = folder / f"{TITLE}.lnk"
    existing = prior = None
    if path.is_symlink() or path.is_dir():
        raise ValueError("同名启动项不是常规快捷方式。")
    if path.exists():
        existing = _shortcut(path)
        if existing["description"] != _stamp(existing):
            raise ValueError("同名启动项不属于此命令或已被修改，保留原文件。")
        digest = existing["arguments"].split()[-1]
        prior = _profile_path(digest)
        if prior.exists():
            existing["profile"] = _profile(digest)
    status = "installed" if existing else "absent"
    if existing and "profile" not in existing:
        status = "profile_missing"
    if action == "install":
        if not desired:
            raise ValueError("缺少启动参数。")
        desired = dict(desired, description=_stamp(desired))
        if status != "installed" or existing["description"] != desired["description"]:
            digest = desired["arguments"].split()[-1]
            status = "update" if existing else "install"
            if not dry_run:
                with TemporaryDirectory(dir=folder) as temp:
                    staged = Path(temp) / path.name
                    saved = _shortcut(staged, desired)
                    if saved["description"] != desired["description"] or _stamp(saved) != desired["description"]:
                        raise ValueError("快捷方式保存后参数不一致，未替换原启动项。")
                    _save(desired["profile"], digest)
                    staged.replace(path)
                if prior and prior != _profile_path(digest):
                    prior.unlink(missing_ok=True)
                status = "installed"
    elif action == "remove" and existing:
        status = "remove"
        if not dry_run:
            path.unlink()
            prior.unlink(missing_ok=True)
            status = "absent"
    return {"status": status, "dry_run": dry_run, "path": str(path), "shortcut": desired or existing}


def _revision(root: Path) -> str:
    """Require a detached, clean revision before installing or running the service."""
    def git(*args: str) -> str:
        return subprocess.check_output(["git", "--no-optional-locks", "-C", str(root), *args], text=True, encoding="utf-8",
                                       creationflags=HIDDEN, timeout=20).strip()

    if (not (root / SCRIPT).is_file()
            or not (root / "my_strategy/research_workbench/workbench_watchdog.py").is_file()):
        raise ValueError("指定发布目录缺少登录入口或工作台守护进程。")
    if git("rev-parse", "--abbrev-ref", "HEAD") != "HEAD" or git("status", "--porcelain", "--", "my_strategy"):
        raise ValueError("需要固定提交、无未提交代码的独立发布工作树。")
    return git("rev-parse", "HEAD")


def _config(args: argparse.Namespace) -> tuple[dict, list[str]]:
    """Resolve only allowlisted input paths, never copy the caller's entire environment."""
    values = {}
    for key in ENV:
        value = getattr(args, key.lower())
        if not value:
            raise ValueError(f"缺少 KHQUANT_{key}。")
        path = Path(value).resolve(strict=True)
        if not (path.is_dir() if key.endswith("_ROOT") else path.is_file()):
            raise ValueError(f"KHQUANT_{key} 类型不符。")
        values[f"KHQUANT_{key}"] = str(path)
    runtime = args.sqlite_runtime.resolve(strict=True)
    if not (runtime / "sitecustomize.py").is_file() or not (runtime / "sqlite3.dll").is_file():
        raise ValueError("SQLite 运行目录缺少 sitecustomize.py 或 sqlite3.dll。")
    values.update(PYTHONPATH=str(runtime), PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    options = ["--port", "8124", "--start", args.start, "--mode", "baseline", "--device", "auto",
               "--price-basis", "adjusted", "--universe-policy", "main_star"]
    for key, filename in FILES.items():
        path = (args.universe_dir / filename).resolve(strict=True)
        if not path.is_file():
            raise ValueError(f"{filename} 不是文件。")
        options.extend([f"--{key}-path", str(path)])
    return values, options


def _desired(args: argparse.Namespace) -> dict:
    root = args.worktree.resolve(strict=True)
    revision = _revision(root)
    target = args.pythonw.resolve(strict=True)
    if not target.is_file() or target.name.lower() != "pythonw.exe" or not target.with_name("python.exe").is_file():
        raise ValueError("请选择同一运行环境内的 pythonw.exe 和 python.exe。")
    values, _ = _config(args)
    # WScript.Shell truncates long argument lists. Keep paths in a content-addressed
    # data file and bind only its digest to the shortcut.
    profile = {key.lower(): values[f"KHQUANT_{key}"] for key in ENV}
    profile.update(commit=revision, start=args.start, root=str(root),
                   universe_dir=str(args.universe_dir.resolve()), sqlite_runtime=values["PYTHONPATH"])
    digest = hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest()
    command = ["-I", "-B", str(root / SCRIPT), "launch", "--profile", digest]
    return {"target": str(target), "root": str(root), "arguments": subprocess.list2cmdline(command),
            "profile": profile}


def _launch(digest: str) -> int:
    root = Path(__file__).resolve().parents[2]
    log = Path(os.environ["LOCALAPPDATA"]) / "KHQuant" / "workbench-8124.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as stream:
        try:
            args = argparse.Namespace(**_profile(digest))
            if Path(args.root) != root or _revision(root) != args.commit:
                raise ValueError("发布提交已变化，请更新登录启动项。")
            args.universe_dir = Path(args.universe_dir)
            args.sqlite_runtime = Path(args.sqlite_runtime)
            values, options = _config(args)
            interpreter = Path(sys.executable).with_name("python.exe")
            child = subprocess.Popen([str(interpreter), "-B", "-m", WATCHDOG, *options], cwd=root,
                                     env={**os.environ, **values}, stdin=subprocess.DEVNULL,
                                     stdout=stream, stderr=subprocess.STDOUT, creationflags=HIDDEN)
            stream.write(f"{date.today()} {args.commit} watchdog PID {child.pid}\n")
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            stream.write(f"{date.today()} {exc}\n")
            return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    """Check status by default. Explicit install/remove affect only the next login."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="action")
    commands.add_parser("status")
    commands.add_parser("remove").add_argument("--dry-run", action="store_true")
    install = commands.add_parser("install")
    install.add_argument("--worktree", type=Path, required=True)
    install.add_argument("--pythonw", type=Path, default=Path(sys.executable).with_name("pythonw.exe"))
    install.add_argument("--dry-run", action="store_true")
    commands.add_parser("launch").add_argument("--profile", required=True)
    install.add_argument("--start", type=lambda value: date.fromisoformat(value).isoformat(), default="2024-01-02")
    install.add_argument("--sqlite-runtime", type=Path, required=True)
    install.add_argument("--universe-dir", type=Path, required=True)
    for key in ENV:
        install.add_argument("--" + key.lower().replace("_", "-"), default=os.environ.get(f"KHQUANT_{key}"))
    args = parser.parse_args(argv)
    try:
        if args.action == "launch":
            return _launch(args.profile)
        desired = _desired(args) if args.action == "install" else None
        result = _manage(_startup(), args.action or "status", desired, dry_run=getattr(args, "dry_run", False))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())

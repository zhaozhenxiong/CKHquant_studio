"""Login shortcut tests never target the user's actual Startup directory."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from my_strategy.scripts import workbench_autostart as auto


@pytest.fixture()
def release(tmp_path, monkeypatch):
    startup = tmp_path / "Startup"
    startup.mkdir()
    root = tmp_path / "固定 版本"
    root.mkdir()
    for name in ("pythonw.exe", "python.exe", "sitecustomize.py", "sqlite3.dll", *auto.FILES.values()):
        path = root / name
        path.parent.mkdir(exist_ok=True)
        path.touch()
    for key in auto.ENV:
        path = root / key
        if key.endswith("_ROOT"):
            path.mkdir()
        else:
            path.touch()
        monkeypatch.setenv(f"KHQUANT_{key}", str(path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("IGNORED_SECRET", "do-not-save")
    monkeypatch.setattr(auto, "_startup", lambda: startup)
    monkeypatch.setattr(auto, "_revision", lambda worktree: "a" * 40)
    command = ["install", "--worktree", str(root), "--sqlite-runtime", str(root), "--universe-dir", str(root),
               "--pythonw", str(root / "pythonw.exe")]
    return startup, command


def test_default_status_and_install_preview_do_not_write(release, capsys):
    folder, command = release
    assert auto.main([]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "absent"
    assert auto.main(command + ["--dry-run"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["status"] == "install"
    args = preview["shortcut"]["arguments"]
    assert "do-not-save" not in json.dumps(preview) and "--profile" in args and len(args) < 1024
    assert str(Path(command[2]) / auto.SCRIPT) in args
    assert preview["shortcut"]["profile"]["commit"] == "a" * 40
    assert preview["shortcut"]["target"].endswith("pythonw.exe")
    assert not list(folder.iterdir())


@pytest.mark.skipif(os.name != "nt", reason="Windows Shell Link API")
def test_real_shortcut_update_and_removal_only_in_temporary_folder(release, capsys):
    folder, command = release
    assert auto.main(command) == 0
    installed = json.loads(capsys.readouterr().out)
    assert installed["status"] == "installed"
    link = Path(installed["path"])
    assert link.parent == folder and link.is_file()
    first = link.read_bytes()
    assert auto.main(command) == 0
    assert link.read_bytes() == first
    assert auto.main(command + ["--start", "2024-02-01"]) == 0
    digest = auto._shortcut(link)["arguments"].split()[-1]
    assert auto._profile(digest)["start"] == "2024-02-01"
    assert list(auto._profile_path(digest).parent.glob("*.json")) == [auto._profile_path(digest)]
    assert auto.main(["remove", "--dry-run"]) == 0
    assert link.exists()
    assert auto.main(["remove"]) == 0
    assert not list(folder.iterdir()) and not auto._profile_path(digest).exists()


def test_unrelated_shortcut_is_not_overwritten_or_removed(release, monkeypatch):
    folder, command = release
    link = folder / f"{auto.TITLE}.lnk"
    link.write_bytes(b"existing")
    monkeypatch.setattr(auto, "_shortcut", lambda path: dict(target="other", root="", arguments="", description=""))
    for args in (command, ["remove"]):
        with pytest.raises(SystemExit) as error:
            auto.main(args)
        assert error.value.code == 2 and link.read_bytes() == b"existing"


def test_launch_checks_revision_and_uses_frozen_paths_with_scheduler(release, monkeypatch, capsys):
    _, command = release
    root = Path(command[2])
    captured = []
    monkeypatch.setattr(auto, "__file__", str(root / auto.SCRIPT))
    monkeypatch.setattr(auto.sys, "executable", str(root / "pythonw.exe"))
    monkeypatch.setattr(auto.subprocess, "Popen", lambda cmd, **opts: captured.append((cmd, opts)) or SimpleNamespace(pid=7))
    assert auto.main(command + ["--dry-run"]) == 0
    desired = json.loads(capsys.readouterr().out)["shortcut"]
    digest = desired["arguments"].split()[-1]
    auto._save(desired["profile"], digest)
    args = ["launch", "--profile", digest]
    monkeypatch.setenv("KHQUANT_DATA_ROOT", "wrong")
    assert auto.main(args) == 0
    cmd, opts = captured[0]
    assert cmd[3:7] == [auto.WATCHDOG, "--port", "8124", "--start"]
    assert "--no-scheduler" not in cmd and "--execution-reference-path" in cmd
    assert opts["cwd"] == root and opts["creationflags"] == auto.HIDDEN
    assert opts["env"]["KHQUANT_DATA_ROOT"] == str(root / "DATA_ROOT")
    assert opts["env"]["PYTHONPATH"] == str(root)
    monkeypatch.setattr(auto, "_revision", lambda root: "b" * 40)
    assert auto.main(args) == 1 and len(captured) == 1
    auto._profile_path(digest).write_text("{}")
    assert auto.main(args) == 1 and len(captured) == 1

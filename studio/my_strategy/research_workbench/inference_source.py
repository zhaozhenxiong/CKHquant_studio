"""Content-addressed inference source archives and isolated archived KNN loading."""

from __future__ import annotations

import importlib.util
from hashlib import sha256
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
from types import ModuleType


_SOURCE_KEY = re.compile(r"(research_workbench/)?([A-Za-z_][A-Za-z0-9_]*\.py)")


def _sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def archive_sources(root: Path, code_sha256: dict[str, str]) -> dict[str, str]:
    """Preserve the exact bytes identified by a training configuration."""
    workbench = Path(__file__).parent
    search = (workbench, workbench.parent / "latent_quant")
    archive_root = root.resolve()
    files = {}
    for name, expected in sorted(code_sha256.items()):
        source_key = _SOURCE_KEY.fullmatch(name)
        if source_key is None:
            raise ValueError("推理源码归档键须为 Python 文件名或 research_workbench/ 下的模块。")
        if not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError(f"推理源码归档哈希无效：{name}")
        namespace, filename = source_key.groups()
        folders = (workbench,) if namespace else search
        candidates = [folder / filename for folder in folders]
        source = next((path for path in candidates if path.is_file() and _sha(path) == expected), None)
        if source is None:
            raise ValueError(f"找不到与训练哈希一致的推理源码：{name}")
        relative = Path("source") / expected / name
        destination = root / relative
        if not destination.resolve().is_relative_to(archive_root):
            raise ValueError(f"推理源码的归档路径超出运行目录：{name}")
        if destination.exists():
            if _sha(destination) != expected:
                raise ValueError(f"归档源码内容寻址冲突：{name}")
        else:
            content = source.read_bytes()
            if sha256(content).hexdigest() != expected:
                raise ValueError(f"推理源码在归档时发生变化：{name}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = NamedTemporaryFile(dir=destination.parent, delete=False)
            try:
                with temporary:
                    temporary.write(content)
                os.replace(temporary.name, destination)
            finally:
                Path(temporary.name).unlink(missing_ok=True)
        files[name] = relative.as_posix()
    return files


def archived_source(root: Path, config: dict, name: str) -> Path | None:
    relative = config.get("source_files", {}).get(name)
    expected = config.get("code_sha256", {}).get(name)
    if not relative or not expected:
        return None
    root = root.resolve()
    path = (root / relative).resolve(strict=True)
    path.relative_to(root)
    if _sha(path) != expected:
        raise ValueError(f"训练归档中的 {name} 源码哈希不匹配。")
    return path


def load_knn_forecaster(root: Path, config: dict):
    """Load signal_experts and its relative KNN backend from the same archive."""
    backend = archived_source(root, config, "knn_backend.py")
    experts = archived_source(root, config, "signal_experts.py")
    if backend is None and experts is None:
        from my_strategy.latent_quant.signal_experts import forecast_experts

        return forecast_experts, False
    if backend is None or experts is None:
        raise ValueError("归档 KNN 必须同时封存 signal_experts.py 和 knn_backend.py。")
    identity = sha256((str(backend) + str(experts)).encode()).hexdigest()[:20]
    package_name = f"_khquant_inference_{identity}"
    if package_name not in sys.modules:
        package = ModuleType(package_name)
        package.__path__ = [str(backend.parent)]
        package.__package__ = package_name
        sys.modules[package_name] = package
        for name, path in (("knn_backend", backend), ("signal_experts", experts)):
            fullname = f"{package_name}.{name}"
            spec = importlib.util.spec_from_file_location(fullname, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[fullname] = module
            spec.loader.exec_module(module)
    return sys.modules[f"{package_name}.signal_experts"].forecast_experts, True

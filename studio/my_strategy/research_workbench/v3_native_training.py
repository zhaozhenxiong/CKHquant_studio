"""Frozen native development input and model package with no account dependencies."""

from __future__ import annotations

import json
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import torch

from my_strategy.core.run_context import create_run_context, stable_hash

from . import factor_library, latent_api
from . import v3_native_data as data
from . import v3_native_experts as experts
from .runner import _write_table, write_json

TASK = "v3-native-train"
FILES = {
    **{
        k: "data_snapshots/" + k + ".parquet"
        for k in ("market", "benchmark", "status", "roster", "labels", "states")
    },
    "experts": "signals/experts.parquet",
    **{fold: "models/" + fold + "_network.json" for fold in experts.CUTOFF},
    **{fold + "_cases": "models/" + fold + "_cases.parquet" for fold in experts.CUTOFF},
}
SEED = 42


def code():
    scripts = [
        Path(__file__),
        *[Path(module.__file__) for module in (data, experts, factor_library, data.data, data.market)],
    ]
    return {
        "sources": {
            str(p.parent.name) + "/" + p.name: sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in scripts
        },
        "versions": {key: version(key) for key in ("numpy", "pandas", "torch", "scikit-learn", "pyarrow")},
        "windows": [data.WARM_START, data.TRAIN_START, data.DEV_START, data.VALID_START, data.DEV_END],
    }


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(run_id, task, files):
    if not isinstance(run_id, str) or not latent_api.ID.fullmatch(run_id) or "-" + task + "-" not in run_id:
        raise ValueError("独立运行编号无效。")
    root = latent_api._run_folder(run_id)
    meta = _read(root / "metadata.json")
    receipt = _read(root / "status.json")
    config = meta["config"]
    if (
        meta["task"] != task
        or meta["run_id"] != run_id
        or receipt["run_id"] != run_id
        or receipt["status"] != "completed"
        or receipt["config_hash"] != meta["config_hash"]
        or meta["config_hash"] != stable_hash(config)
        or config.get("research_only") is not True
        or set(receipt["files"]) != set(files)
    ):
        raise ValueError("独立研究版本与回执不一致。")
    paths = {}
    for name, rel in files.items():
        path = latent_api._safe(root, root / rel)
        if path != root / rel or data.sha(path) != receipt["files"][name]:
            raise ValueError("研究文件摘要不符。")
        paths[name] = path
    return receipt, paths, config


def read(run_id):
    receipt, paths, config = verify(run_id, TASK, FILES)
    if config["code"] != code() or receipt["model_id"] != stable_hash(receipt["files"]):
        raise ValueError("训练实现或模型摘要已变更，请使用同一实现复算。")
    return receipt, paths


def score(panel, paths, fold):
    network = _read(paths[fold])
    memory = pd.read_parquet(paths[fold + "_cases"])
    if network["cutoff"] != experts.CUTOFF[fold] or network["memory"] != len(memory):
        raise ValueError("原生模型训练窗不一致。")
    return experts.infer(panel, memory, network)


def train(as_of, *, seed=SEED, progress=print):
    """Fit one model per development fold, freeze both and keep only development signals."""
    config = {"research_only": True, "code": code(), "seed": seed, "cutoff": experts.CUTOFF}
    ctx = create_run_context(
        task=TASK, as_of_date=as_of, config=config, seed=seed, data_version=stable_hash(config)
    )
    root = ctx.run_dir()
    paths = {name: root / rel for name, rel in FILES.items()}
    progress("冻结开发训练 " + ctx.run_id)
    try:
        history, live, roster, evidence = data.read(as_of)
        del live
        bars, benchmark, status = history
        progress("核验开发行情与专家特征")
        panel, states = experts.features(bars, benchmark)
        targets = experts.labels(panel, bars, benchmark)
        keep = panel.fold.ne("train")
        keys = pd.MultiIndex.from_frame(panel.loc[keep, data.KEYS])
        bars["signal_eligible"] = pd.MultiIndex.from_frame(bars[data.KEYS]).isin(keys)
        bars["fold"] = "warmup"
        bars.loc[bars.date.ge(data.DEV_START), "fold"] = "oos_1"
        bars.loc[bars.date.ge(data.VALID_START), "fold"] = "oos_2"
        for key, table in [
            ("market", bars),
            ("status", status),
            ("roster", roster),
            ("benchmark", benchmark),
            ("labels", targets.loc[keep]),
            ("states", states.loc[states.date.ge(data.DEV_START)]),
        ]:
            _write_table(paths[key], table)
        del history, bars
        outputs, fits = [], {}
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            for fold in experts.CUTOFF:
                progress("原生三专家拟合与预测 " + fold)
                fits[fold] = experts.fit(panel, targets, fold, root / "models", seed)
                query = panel.loc[panel.fold.eq(fold)].reset_index(drop=True)
                outputs.append(score(query, paths, fold))
        output = pd.concat(outputs, ignore_index=True)
        if not output[data.KEYS].equals(targets.loc[keep, data.KEYS].reset_index(drop=True)):
            raise ValueError("开发面板和专家分数错位。")
        _write_table(paths["experts"], output)
        if config["code"] != code():
            raise ValueError("训练代码变动。")
        hashes = {k: data.sha(v) for k, v in paths.items()}
        receipt = {
            "run_id": ctx.run_id,
            "status": "completed",
            "config_hash": ctx.config_hash,
            "files": hashes,
            "model_id": stable_hash(hashes),
            "fits": fits,
            "seed": seed,
            "evidence": evidence,
            "research_only": True,
        }
        ctx.write_metadata({"config": config, "data_version": stable_hash(evidence)})
        write_json(root / "status.json", receipt)
        return receipt
    except Exception as exc:
        write_json(root / "status.json", {"run_id": ctx.run_id, "status": "failed", "error": str(exc)[:350]})
        raise

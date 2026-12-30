"""CLI and local HTTP entry points for the research workbench."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import sys
import traceback
from urllib.parse import urlsplit
from uuid import uuid4

from my_strategy.core.paths import ARTIFACT_RUNS_ROOT, artifact_run_dir
from my_strategy.core.run_context import current_git_commit, make_run_id
from my_strategy.model_registry.registry import DEFAULT_REGISTRY_PATH, read_only_registry
from my_strategy.research_workbench.data import WORKBENCH_FEATURE_COLUMNS
from my_strategy.research_workbench.runner import REPORT, TASK, factor_catalog, run, write_json
from my_strategy.storage.db_paths import raw_db_path
from my_strategy.research_workbench.universe import POLICIES, load_universe, target_coverage

import pandas as pd


WEB_ROOT = Path(__file__).with_name("web")
PRODUCTION_PORT = 8124
PREVIEW_POSTS = {"/api/expert/preflight", "/api/expert/bayesian/preflight", "/api/expert/replay-preflight"}
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/research-v2.css": ("research-v2.css", "text/css; charset=utf-8"),
    "/research-v2.js": ("research-v2.js", "text/javascript; charset=utf-8"),
    "/sector.css": ("sector.css", "text/css; charset=utf-8"),
    "/favicon.svg": ("favicon.svg", "image/svg+xml"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/research-jobs.js": ("research-jobs.js", "text/javascript; charset=utf-8"),
    "/close-diagnostics.js": ("close-diagnostics.js", "text/javascript; charset=utf-8"),
    "/daily.js": ("daily.js", "text/javascript; charset=utf-8"),
    "/daily.css": ("daily.css", "text/css; charset=utf-8"),
    "/expert4.js": ("expert4.js", "text/javascript; charset=utf-8"),
    "/ml-evolution.js": ("ml-evolution.js", "text/javascript; charset=utf-8"),
    "/adaptive.js": ("adaptive.js", "text/javascript; charset=utf-8"),
    "/adaptive.css": ("adaptive.css", "text/css; charset=utf-8"),
    "/adaptive-portal.js": ("adaptive-portal.js", "text/javascript; charset=utf-8"),
    "/adaptive-portal.css": ("adaptive-portal.css", "text/css; charset=utf-8"),
    "/adaptive-replay.js": ("adaptive-replay.js", "text/javascript; charset=utf-8"),
    "/adaptive-replay.css": ("adaptive-replay.css", "text/css; charset=utf-8"),
    "/adaptive-lab.js": ("adaptive-lab.js", "text/javascript; charset=utf-8"),
    "/expert4.css": ("expert4.css", "text/css; charset=utf-8"),
    "/recap.js": ("recap.js", "text/javascript; charset=utf-8"),
    "/recap.css": ("recap.css", "text/css; charset=utf-8"),
    "/stock4.js": ("stock4.js", "text/javascript; charset=utf-8"),
    "/score-context.js": ("score-context.js", "text/javascript; charset=utf-8"),
    "/score-context.css": ("score-context.css", "text/css; charset=utf-8"),
    "/intent.js": ("intent.js", "text/javascript; charset=utf-8"),
    "/intent.css": ("intent.css", "text/css; charset=utf-8"),
    "/quality.js": ("quality.js", "text/javascript; charset=utf-8"),
    "/allocation.js": ("allocation.js", "text/javascript; charset=utf-8"),
    "/allocation.css": ("allocation.css", "text/css; charset=utf-8"),
    "/expert.js": ("expert.js", "text/javascript; charset=utf-8"),
    "/sector-chart.js": ("sector-chart.js", "text/javascript; charset=utf-8"),
    "/market-page.js": ("market-page.js", "text/javascript; charset=utf-8"),
    "/strategy-backtest.js": ("strategy-backtest.js", "text/javascript; charset=utf-8"),
    "/stock-research-chart.js": ("stock-research-chart.js", "text/javascript; charset=utf-8"),
    "/research-evidence.js": ("research-evidence.js", "text/javascript; charset=utf-8"),
    "/rag-shadow.js": ("rag-shadow.js", "text/javascript; charset=utf-8"),
    "/stock-chart.js": ("stock-chart.js", "text/javascript; charset=utf-8"),
    "/lightweight-charts.js": ("vendor/lightweight-charts.standalone.production.js", "text/javascript; charset=utf-8"),
}
STATUS_FILE = "workbench-status.json"
ID_PATTERN = re.compile(r"[0-9A-Za-z][0-9A-Za-z_.-]{0,127}")
CHOICES = {
    "mode": {"baseline", "full", "seqlstm"}, "device": {"auto", "cpu", "cuda"},
    "price_basis": {"raw_research", "adjusted"}, "universe_policy": POLICIES,
}
LIMITS = {
    "max_stocks": (0, 10000), "top_n": (2, 100), "seed": (0, 2**31 - 1), "epochs": (1, 200),
    "rebalance_days": (1, 30), "score_threshold": (0, 1), "max_weight": (0.01, 1),
    "max_industry_weight": (0.01, 1), "lookback": (5, 120), "max_train_samples": (0, 2_000_000),
}
DEFAULTS = {
    "max_stocks": 40, "top_n": 8, "seed": 42, "epochs": 8,
    "mode": "baseline", "device": "auto", "price_basis": "raw_research",
    "universe_policy": "legacy", "lookback": 30, "max_train_samples": 200000, "holdout_start": "",
    "rebalance_days": 5, "score_threshold": 0.70, "max_weight": 0.15, "max_industry_weight": 0.35,
}
PATH_ARGS = ("classification_path", "benchmark_path", "adjusted_path", "execution_reference_path", "universe_path")
RETIRED_START_ROUTES = {
    "/api/runs", "/api/latent/runs", "/api/latent/paper/prepare", "/api/stock-chart/replay",
    "/api/expert/replays", "/api/expert/diagnostic-replays",
}


def _read_only(port: int, no_scheduler: bool) -> bool:
    return port != PRODUCTION_PORT or no_scheduler


def _release_snapshot(*, read_only: bool = False) -> tuple[dict[str, tuple[bytes, str]], dict]:
    """Bind the local HTTP asset set and release identity to this process."""
    from . import v3_runtime
    v3 = v3_runtime.enabled()
    routes = {
        "/": ("v3.html", STATIC["/"][1]),
        "/v3.js": ("v3.js", STATIC["/app.js"][1]),
        "/v3-intent.js": ("v3-intent.js", STATIC["/app.js"][1]),
        **{"/" + name: (name, STATIC["/app.js"][1]) for name in (
            "stock-research-chart.js", "v3-structure.js", "v3-stock.js", "v3-history.js", "v3-recap.js"
        )},
        "/v3-structure.css": ("v3-structure.css", STATIC["/style.css"][1]),
        "/v3-stock.css": ("v3-stock.css", STATIC["/style.css"][1]),
        "/v3-history.css": ("v3-history.css", STATIC["/style.css"][1]),
        "/v3-recap.css": ("v3-recap.css", STATIC["/style.css"][1]),
        "/v3.css": ("v3.css", STATIC["/style.css"][1]),
        "/favicon.svg": STATIC["/favicon.svg"],
    } if v3 else STATIC
    assets = {route: ((WEB_ROOT / name).read_bytes(), kind) for route, (name, kind) in routes.items()}
    if read_only:
        content, kind = assets["/"]
        assets["/"] = (content.replace(b"</head>", b'<meta name="khquant-read-only" content="true"></head>', 1), kind)
    if os.environ.get("KHQUANT_STUDIO_DEMO") == "1":
        content, kind = assets["/"]
        banner = '<div role="status" style="padding:8px;text-align:center;background:#fff1c7;color:#553800">只读演示 · 合成行情与模拟日历 · 无真实交易</div>'
        assets["/"] = (content.replace(b'<header class="topbar">', banner.encode() + b'<header class="topbar">', 1), kind)
    checksums = {route: sha256(content).hexdigest() for route, (content, _) in assets.items()}
    asset_manifest = json.dumps(checksums, sort_keys=True).encode("ascii")
    revision = current_git_commit()
    if revision == "NO_GIT":
        revision = "v3.0"
    release_id = sha256(revision.encode("ascii") + b":" + asset_manifest).hexdigest()
    index, index_type = assets["/"]
    index = index.replace(b"__KHQUANT_RELEASE__", release_id.encode("ascii"), 1)
    assets["/"] = (index, index_type)
    checksums["/"] = sha256(index).hexdigest()
    web_hash = sha256(json.dumps(checksums, sort_keys=True).encode("ascii")).hexdigest()
    raw = raw_db_path().resolve(strict=True)
    identity = [os.path.normcase(str(path.resolve())) for path in (raw, DEFAULT_REGISTRY_PATH, ARTIFACT_RUNS_ROOT)]
    return assets, {
        "status": "ready", "revision": revision, "release_id": release_id, "web_sha256": web_hash,
        "strategy_mode": "v3" if v3 else "legacy",
        "assets": checksums, "sqlite_version": sqlite3.sqlite_version,
        "role": "preview" if read_only else "production", "read_only": read_only,
        "pid": os.getpid(), "instance_id": os.environ.get("KHQUANT_WATCHDOG_INSTANCE") or uuid4().hex,
        "raw_db": str(raw), "storage_id": sha256(json.dumps(identity).encode()).hexdigest(),
        "archive_root": str(ARTIFACT_RUNS_ROOT.resolve()),
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }


def _market() -> dict:
    path = raw_db_path().resolve(strict=True)
    with sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True) as connection:
        first, last, count = connection.execute(
            """SELECT MIN(first_date), (SELECT MAX(date) FROM stock_daily_normalized),
                      COUNT(*) FROM securities WHERE raw_rows > 0"""
        ).fetchone()
        on_last = connection.execute(
            "SELECT COUNT(*) FROM stock_daily_normalized WHERE date=? AND has_trade_price=1", (last,)
        ).fetchone()[0]
    if not last:
        raise ValueError("本地日线仓没有可用行情。")
    return {"data_start": first, "latest_date": last, "total_stocks": count, "latest_stocks": on_last}


def _defaults(market: dict) -> dict:
    end = date.fromisoformat(market["latest_date"])
    preferred = date(end.year - 2, 1, 2)
    latest_start = end - timedelta(days=365)
    start = max(date.fromisoformat(market["data_start"]), min(preferred, latest_start))
    return {**DEFAULTS, "start": start.isoformat(), "end": end.isoformat()}


def _status(run_id: str, status: str, message: str, summary: dict | None = None) -> dict:
    payload = {
        "run_id": run_id, "status": status, "message": message,
        "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    if summary is not None:
        payload["summary"] = summary
    write_json(artifact_run_dir(run_id) / STATUS_FILE, payload)
    return payload


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _valid_id(run_id: str) -> str:
    if not ID_PATTERN.fullmatch(run_id):
        raise ValueError("运行标识格式无效。")
    return run_id


def _runs() -> list[dict]:
    statuses = sorted(ARTIFACT_RUNS_ROOT.glob(f"*/{STATUS_FILE}"), key=lambda path: path.stat().st_mtime, reverse=True)
    return [_read(path) for path in statuses[:50]]


def _config(values: dict, defaults: dict) -> dict:
    config = {**defaults, **{key: value for key, value in values.items() if value is not None}}
    for key, options in CHOICES.items():
        if not isinstance(config[key], str) or config[key] not in options:
            raise ValueError(f"{key} 的参数无效。")
    for key, (minimum, maximum) in LIMITS.items():
        kind = int if isinstance(DEFAULTS[key], int) else (int, float)
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, kind) or not minimum <= value <= maximum:
            raise ValueError(f"{key} 需要在 {minimum} 至 {maximum} 之间。")
    for key in ("start", "end"):
        value = config.get(key)
        if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            raise ValueError(f"{key} 需要 YYYY-MM-DD 日期。")
        date.fromisoformat(value)
    if config["start"] >= config["end"]:
        raise ValueError("开始日期必须早于结束日期。")
    if 0 < config["max_stocks"] < 5 or (not config["max_stocks"] and config["universe_policy"] == "legacy"):
        raise ValueError("股票上限至少为 5。只有有名录的股票池可用 0 跑全量。")
    if config["holdout_start"]:
        cutoff = config["holdout_start"]
        if not isinstance(cutoff, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", cutoff):
            raise ValueError("留出起始日需要 YYYY-MM-DD 日期。")
        date.fromisoformat(cutoff)
        if not (config["start"] < cutoff < config["end"]):
            raise ValueError("留出起始日须在研究区间内。")
    if config["universe_policy"] == "legacy":
        config.pop("universe_path", None)
    elif not config.get("universe_path"):
        raise ValueError("所选股票池缺少服务器配置的交易所名录。")
    for key in PATH_ARGS:
        if config.get(key):
            path = Path(config[key]).expanduser().resolve(strict=True)
            if not path.is_file():
                raise ValueError(f"{key} 必须是文件。")
            config[key] = str(path)
    return config


def _run_command(args: argparse.Namespace) -> int:
    from . import v3_runtime
    if v3_runtime.enabled():
        raise ValueError("旧回测入口已关闭。请从 V3 策略回测选择已核验路径。")
    market = _market() if not (args.start and args.end) else None
    defaults = _defaults(market) if market else DEFAULTS
    config = _config({key: getattr(args, key) for key in (*DEFAULTS, "start", "end", "stocks", *PATH_ARGS)}, defaults)
    run_id = _valid_id(args.run_id) if args.run_id else make_run_id(TASK, config["end"])
    folder = artifact_run_dir(run_id, create=False)
    if (folder / "reports" / REPORT).exists():
        raise ValueError(f"运行标识已有结果 {run_id}")
    try:
        result = run(config, run_id, lambda phase, message: _status(run_id, "running", message))
    except Exception as exc:
        _status(run_id, "failed", str(exc))
        traceback.print_exc()
        return 1
    _status(run_id, "completed", "研究运行完成", result["summary"])
    print(json.dumps({"run_id": run_id, "report": str(folder / "reports" / REPORT), **result["summary"]}, ensure_ascii=False))
    return 0


class WorkbenchHandler(BaseHTTPRequestHandler):
    server_version = "KHQuant"

    def handle_one_request(self) -> None:
        if getattr(self.server, "release", {}).get("read_only"):
            with read_only_registry():
                return super().handle_one_request()
        return super().handle_one_request()

    def _local_request(self) -> bool:
        host = self.headers.get("Host", "")
        allowed = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        if host not in allowed:
            self._json(403, {"message": "请从本机工作台地址访问。"})
            return False
        origin = self.headers.get("Origin")
        if origin and origin != f"http://{host}":
            self._json(403, {"message": "请求来源与工作台地址不同。"})
            return False
        return True

    def _send(self, status: int, content: bytes, content_type: str, *, filename: str | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-KHQuant-Release", self.server.release["release_id"])
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'")
        try:
            self.end_headers()
            self.wfile.write(content)
        except ConnectionError:
            # Browser navigation can cancel an in-flight response.
            self.close_connection = True

    def _json(self, status: int, value: dict) -> None:
        self._send(status, json.dumps(value, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def do_GET(self) -> None:
        if not self._local_request():
            return
        request = urlsplit(self.path)
        path = request.path
        try:
            if getattr(getattr(self, "server", None), "release", {}).get("strategy_mode") == "v3" and path not in self.server.assets:
                from . import v3_http
                v3_http.handle(self, request)
                return
            if path in {"/api/adaptive/summary", "/api/adaptive/diagnostics",
                        "/api/adaptive/history", "/api/adaptive/detail", "/api/adaptive/extensions"}:
                from . import adaptive_portal
                adaptive_portal.handle_get(self, request.query, path.rsplit("/", 1)[1])
                return
            if path == "/api/adaptive/replay":
                from . import adaptive_replay
                adaptive_replay.handle_get(self, request.query)
                return
            if path == "/api/adaptive/lab":
                from . import adaptive_lab
                adaptive_lab.handle_get(self, request.query)
                return
            if path == "/api/adaptive":
                from . import adaptive_evolution
                adaptive_evolution.handle_get(self, request.query)
                return
            if path == "/api/ml-evolution":
                from . import ml_evolution
                ml_evolution.handle_get(self, request.query)
                return
            if path == "/api/rotation":
                from . import rotation_control
                if request.query not in ("", "summary=1"):
                    raise ValueError("调仓研究只提供当前已核验的策略版本。")
                try:
                    with read_only_registry():
                        self._json(200, rotation_control.overview(summary=bool(request.query)))
                except (KeyError, OSError, TypeError, RuntimeError, ValueError):
                    logging.exception("Cannot read flexible rotation status")
                    self._json(503, {"message": "灵活调仓记录暂时无法核验，原账户保持独立。"})
                return
            if path == "/api/allocation":
                from . import allocation_api
                if request.query:
                    raise ValueError("组合研究只提供当前已核验的开发结果。")
                with read_only_registry():
                    self._json(200, allocation_api.overview())
                return
            if path in {"/api/intent", "/api/intent/export", "/api/quality", "/api/recap-periods"}:
                from . import intent_api
                with read_only_registry():
                    intent_api.handle_get(self, path, request.query)
                return
            if path == "/api/daily/stock":
                from . import daily_stock

                with read_only_registry():
                    daily_stock.handle_get(self, request.query)
                return
            if path in {"/api/daily", "/api/daily/export"}:
                from . import daily_report

                daily_report.handle_get(self, path, request.query)
                return
            if path.startswith("/api/data/"):
                from my_strategy.research_workbench.data_api import handle_get

                if handle_get(self, path):
                    return
            if path.startswith("/api/expert/"):
                from my_strategy.research_workbench.expert_api import handle_get

                if handle_get(self, path, request.query):
                    return
            if path.startswith("/api/rag-shadow/"):
                from my_strategy.research_workbench.rag_shadow import handle_get

                if handle_get(self, path, request.query):
                    return
            if path.startswith("/api/rag-expert-fusion/"):
                from my_strategy.research_workbench.rag_expert_fusion_cli import handle_get

                if handle_get(self, path, request.query):
                    return
            if path.startswith("/api/research-evidence/"):
                from my_strategy.research_workbench.evidence_api import handle_get

                if handle_get(self, path, request.query):
                    return
            if path.startswith("/api/stock-chart/"):
                from my_strategy.research_workbench.stock_chart_api import handle_get

                if handle_get(self, path, request.query):
                    return
            if path.startswith("/api/latent/"):
                from my_strategy.research_workbench.latent_api import handle_get

                if handle_get(self, path):
                    return
            if path in self.server.assets:
                content, kind = self.server.assets[path]
                self._send(200, content, kind)
            elif path in {"/api/health", "/api/health/ready"}:
                health = {**self.server.release, "port": self.server.server_port,
                          "schedulers": getattr(self.server, "schedulers", {})}
                if path.endswith("/ready"):
                    from .data_api import RouteError, runtime_readiness

                    try:
                        health["readiness"] = runtime_readiness()
                    except (OSError, ValueError, RuntimeError, sqlite3.Error, RouteError) as error:
                        self._json(503, {**health, "status": "unavailable", "message": str(error)})
                        return
                self._json(200, health)
            elif path == "/api/overview":
                defaults = dict(self.server.defaults)
                for key in PATH_ARGS:
                    defaults.pop(key, None)
                classes = [{"id": "configured", "label": "历史行业与概念资料"}] if self.server.defaults.get("classification_path") else []
                market = _market()
                overview = {
                    "data": market, "defaults": defaults,
                    "classification_options": classes, "classifications": classes,
                    "factors": factor_catalog(WORKBENCH_FEATURE_COLUMNS),
                    "runs": _runs(),
                }
                if self.server.roster is not None:
                    raw = raw_db_path().resolve(strict=True)
                    with sqlite3.connect(raw.as_uri() + "?mode=ro", uri=True) as connection:
                        coverage = target_coverage(connection, self.server.roster, pd.Timestamp(market["latest_date"]))
                    overview["universe"] = {"configured": True, **coverage}
                from . import direct_release
                overview["direct"] = direct_release.context()
                self._json(200, overview)
            elif path.startswith("/api/runs/"):
                run_id = _valid_id(path.removeprefix("/api/runs/"))
                folder = artifact_run_dir(run_id, create=False)
                result = _read(folder / STATUS_FILE)
                if result["status"] == "completed":
                    result = _read(folder / "reports" / REPORT)
                self._json(200, result)
            else:
                self._json(404, {"message": "页面不存在。"})
        except FileNotFoundError:
            self._json(404, {"message": "运行记录或文件不存在。"})
        except ValueError as exc:
            self._json(400, {"message": str(exc)})

    def do_POST(self) -> None:
        if not self._local_request():
            return
        client_release = self.headers.get("X-KHQuant-Release")
        if client_release and client_release != self.server.release["release_id"]:
            self._json(409, {"code": "stale_release", "message": "工作台已更新，请重新载入页面。"})
            return
        path = urlsplit(self.path).path
        if self.server.release.get("read_only") and path not in PREVIEW_POSTS:
            self._json(403, {"code": "preview_read_only", "message": "当前为只读预览，请在 8124 正式入口提交任务。"})
            return
        if self.server.release.get("strategy_mode") == "v3":
            from . import v3_http
            v3_http.handle(self, urlsplit(self.path), post=True)
            return
        if path in RETIRED_START_ROUTES:
            self._json(410, {"message": "旧版启动入口已退役。请通过多模态专家或策略回测运行。", "code": "retired_entry"})
            return
        if path in ("/api/adaptive/lab", "/api/adaptive/settings"):
            if urlsplit(self.path).query or client_release != self.server.release["release_id"]:
                self._json(409, {"message": "请刷新当前工作台后再提交。"})
                return
            from . import adaptive_lab, adaptive_settings
            (adaptive_lab if path.endswith("/lab") else adaptive_settings).handle_post(self)
            return
        if path == "/api/adaptive/run":
            from . import adaptive_evolution
            adaptive_evolution.handle_post(self)
            return
        if path == "/api/ml-evolution":
            from . import ml_evolution
            ml_evolution.handle_post(self)
            return
        if path == "/api/rotation":
            from . import rotation_control
            rotation_control.handle_post(self)
            return
        if path == "/api/intent":
            from . import intent_api
            intent_api.handle_post(self)
            return
        if path == "/api/stock-chart/forecast":
            from .stock_chart_api import handle_post

            handle_post(self, path)
            return
        if path.startswith("/api/data/"):
            from my_strategy.research_workbench.data_api import handle_post

            if handle_post(self, path):
                return
        if path.startswith("/api/expert/"):
            from my_strategy.research_workbench.expert_api import handle_post

            if handle_post(self, path):
                return
        self._json(404, {"message": "页面不存在。"})


class WorkbenchHTTPServer(ThreadingHTTPServer):
    # Browsers request the page assets in parallel while the initial APIs load.
    request_queue_size = 64


def _serve(args: argparse.Namespace) -> int:
    preview = _read_only(args.port, getattr(args, "no_scheduler", False))
    assets, release = _release_snapshot(read_only=preview)
    defaults = {}
    if release.get("strategy_mode") != "v3":
        market = _market()
        defaults = _config({key: getattr(args, key) for key in (*DEFAULTS, "start", "end", "stocks", *PATH_ARGS)}, _defaults(market))
    with WorkbenchHTTPServer(("127.0.0.1", args.port), WorkbenchHandler) as server:
        server.assets = assets
        server.release = release
        server.defaults = defaults
        server.roster = load_universe(defaults["universe_path"], defaults["universe_policy"]) if defaults.get("universe_path") else None
        server.schedulers = {key: {"status": "disabled" if preview else "starting"} for key in ("market", "training", "daily")}
        print(f"KHQuant workbench ({release['role']}) http://127.0.0.1:{server.server_port}", flush=True)
        try:
            if preview:
                server.serve_forever()
                return 0
            from .data_api import market_update_scheduler
            from .daily_report import scheduler as daily_scheduler
            from .intent_api import scheduler as intent_scheduler
            from .expert_training_scheduler import scheduler as training_scheduler
            from .market_update import scheduler_lock, UpdateInProgress

            try:
                if release.get("strategy_mode") == "v3":
                    from . import v3_history_monitor, v3_recap, v3_runtime
                    with (scheduler_lock(), market_update_scheduler(server.schedulers["market"]),
                          v3_runtime.scheduler(server.schedulers), v3_history_monitor.scheduler(),
                          v3_recap.scheduler(server.schedulers.setdefault("recap", {}))):
                        server.serve_forever()
                    return 0
                with (scheduler_lock(), market_update_scheduler(server.schedulers["market"]),
                      training_scheduler(server.schedulers["training"]), daily_scheduler(server.schedulers["daily"]),
                      intent_scheduler(server.schedulers.setdefault("intent", {}))):
                    server.serve_forever()
            except UpdateInProgress as error:
                raise ValueError("同一数据仓已有工作台调度进程，请使用只读预览。") from error
        except KeyboardInterrupt:
            return 0
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="KHQuant local post-close research workbench")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "serve"):
        command = commands.add_parser(name)
        command.add_argument("--start")
        command.add_argument("--end")
        for key, default in DEFAULTS.items():
            command.add_argument(f"--{key.replace('_', '-')}", type=type(default), choices=sorted(CHOICES[key]) if key in CHOICES else None)
        command.add_argument("--stocks", help="Comma-separated canonical stock codes for this pilot.")
        for key in PATH_ARGS:
            command.add_argument(f"--{key.replace('_', '-')}")
    commands.choices["run"].add_argument("--run-id")
    commands.choices["serve"].add_argument("--port", type=int, default=PRODUCTION_PORT,
                                           help="Production on 8124 only. Other ports are read-only previews.")
    commands.choices["serve"].add_argument("--no-scheduler", action="store_true", help="Serve a read-only preview without automatic job scheduling.")
    args = parser.parse_args()
    try:
        return _serve(args) if args.command == "serve" else _run_command(args)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())

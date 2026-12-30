"""Start a KHQuant workbench using a local warehouse or a disposable demo."""

import argparse
import math
import os
import sqlite3
import sys
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory


def _configure(home: Path, demo: bool) -> None:
    if demo:
        for key in list(os.environ):
            if key.startswith("KHQUANT_"):
                del os.environ[key]
        os.environ["KHQUANT_STUDIO_DEMO"] = "1"
    else:
        os.environ.pop("KHQUANT_STUDIO_DEMO", None)
    data = Path(os.environ.setdefault("KHQUANT_DATA_ROOT", str(home / "data"))).expanduser().resolve()
    registry = data / "processed/model_registry"
    for key, path in {
        "DATA_ROOT": data,
        "RAW_DB": data / "raw/khquant_raw.db",
        "CALENDAR": data / "raw/calendar.csv",
        "PROCESSED_DB": data / "processed/warehouse/khquant.db",
        "OUTPUT_ROOT": data / "processed/ai_agent_screen",
        "ARTIFACT_ROOT": home / "artifacts",
        "MODEL_REGISTRY": registry / "unified_model_registry.sqlite",
        "MODEL_REGISTRY_SNAPSHOT": registry / "unified_model_registry.json",
    }.items():
        key = "KHQUANT_" + key
        os.environ[key] = str(Path(os.environ.get(key, path)).expanduser().resolve())


def _sample() -> None:
    """Generate synthetic weekday bars for UI inspection only."""
    from my_strategy.storage.warehouse_schema import init_warehouse

    raw = Path(os.environ["KHQUANT_RAW_DB"])
    raw.parent.mkdir(parents=True, exist_ok=True)
    dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(731)]
    calendar = Path(os.environ["KHQUANT_CALENDAR"])
    calendar.write_text("date,is_trading_day\n" + "".join(
        f"{d},{int(d.weekday() < 5)}\n" for d in dates
    ), encoding="utf-8")
    sessions = [d.isoformat() for d in dates if d.weekday() < 5]
    stamp = sessions[-1] + "T16:00:00+08:00"
    with closing(sqlite3.connect(raw)) as db, db:
        init_warehouse(db)
        for n in range(8):
            stock = f"990{n:03d}.SZ"
            db.execute("""INSERT INTO securities
                (stock,exchange,name,first_date,last_date,raw_rows,source_file,imported_at)
                VALUES (?,?,?,?,?,?,?,?)""",
                (stock, stock[-2:], f"演示{n + 1}", sessions[0], sessions[-1], len(sessions), "synthetic", stamp))
            rows = []
            prev = 10.0 + n
            for i, day in enumerate(sessions):
                close = round(10 + n + 0.002*i + 0.94*math.sin(i / 8 + n) + 0.27*math.cos(i / 3 - n), 2)
                prices = (prev, max(prev, close) + 0.05, min(prev, close) - 0.05, close)
                rows.append((stock, day, *prices, *prices, 100000, 100000 * close, 1.0,
                             (close / prev - 1) * 100, "synthetic", "synthetic", 1, stamp))
                prev = close
            db.executemany("""INSERT INTO stock_daily_normalized
                (stock,date,open,high,low,close,factor_open,factor_high,factor_low,factor_close,
                 volume,amount,turnover,pct_chg,source,source_file,has_trade_price,imported_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", rows)


def _serve(port: int, preview: bool) -> int:
    if os.environ.get("KHQUANT_STUDIO_DEMO") == "1":
        from khquant_studio_demo import serve

        return serve(port)

    from my_strategy.model_registry.registry import DEFAULT_REGISTRY_PATH, ModelRegistry
    from my_strategy.research_workbench import cli

    if not DEFAULT_REGISTRY_PATH.exists():
        ModelRegistry()

    sys.argv = [sys.argv[0], "serve", "--port", str(port)]
    if preview:
        sys.argv.append("--no-scheduler")
    return cli.main()


def main() -> int:
    """Configure all data paths before importing the research application."""
    parser = argparse.ArgumentParser(description="KHQuant Studio · 本地量化研究工作台")
    parser.add_argument("--version", action="version", version="KHQuant Studio 3.0.0")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="使用临时合成数据，只读预览")
    demo.add_argument("--port", default=8126, type=int)
    serve = commands.add_parser("serve", help="载入自己的行情仓和日历，仅 8124 允许调度")
    serve.add_argument("--port", default=8124, type=int)
    serve.add_argument("--no-scheduler", action="store_true", help="只读预览，关闭调度")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("端口必须在 1 到 65535 之间。")
    if args.command == "demo":
        if args.port == 8124:
            parser.error("8124 为常规服务端口，请选择其他演示端口。")
        with TemporaryDirectory(prefix="khquant-demo-") as directory:
            _configure(Path(directory), demo=True)
            _sample()
            return _serve(args.port, True)
    home = Path(os.environ.get("KHQUANT_STUDIO_HOME", Path.home() / ".khquant-studio"))
    _configure(home.expanduser().resolve(), demo=False)
    for key in ("KHQUANT_RAW_DB", "KHQUANT_CALENDAR"):
        if not Path(os.environ[key]).is_file():
            parser.error(f"缺少 {key} 文件 {os.environ[key]}。请参阅安装指南，或运行 khquant-studio demo。")
    preview = args.no_scheduler or args.port != 8124
    if preview and not Path(os.environ["KHQUANT_MODEL_REGISTRY"]).exists():
        with TemporaryDirectory(prefix="khquant-preview-") as directory:
            os.environ["KHQUANT_MODEL_REGISTRY"] = str(Path(directory) / "empty.sqlite")
            os.environ["KHQUANT_MODEL_REGISTRY_SNAPSHOT"] = str(Path(directory) / "empty.json")
            return _serve(args.port, True)
    return _serve(args.port, preview)


if __name__ == "__main__":
    raise SystemExit(main())

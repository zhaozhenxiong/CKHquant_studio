"""Personal portfolio API and scheduling checks. All archives and SQLite files are temporary."""
from email.message import Message
from io import BytesIO
import json
from types import SimpleNamespace
from uuid import uuid4

import pandas as pd
import pytest

from my_strategy.core import paths, run_context
from my_strategy.latent_quant.market_evidence import MarketEvidence
from my_strategy.research_workbench import intent_api as api, intent_prices as prices, intent_store as store


A, B = "002436.SZ", "603689.SH"
WED, THU, FRI, MON, TUE = DATES = [
    "2026-12-16", "2026-12-17", "2026-12-18", "2026-12-21", "2026-12-22"]
WEEKEND = "2026-12-19"


@pytest.fixture
def env(monkeypatch, tmp_path):
    """Run the real scheduling, execution and publication paths against bounded market fixtures."""
    local = SimpleNamespace(today=FRI, target=FRI, inputs={"seal": "a"}, now=1000, error="", calls=[], price=10.)
    monkeypatch.setattr(paths, "ARTIFACT_RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setattr(run_context, "current_git_commit", lambda: "test")
    monkeypatch.setattr(store, "ROOT", tmp_path / "intent")
    monkeypatch.setattr(store, "stamp", lambda: local.today + "T15:10:00+08:00")
    monkeypatch.setattr(store, "time", SimpleNamespace(time=lambda: local.now))
    monkeypatch.setattr(store, "_inputs", lambda target: local.inputs)
    monkeypatch.setattr(store.data_update, "latest_complete_session", lambda: local.target)
    monkeypatch.setattr(store.data_update, "trading_sessions", lambda: pd.to_datetime(DATES))
    monkeypatch.setattr(store.stock_chart_api, "_securities", lambda: [
        dict(symbol=A, name="名称甲", first_date=WED), dict(symbol=B, name="名称乙", first_date=THU)])
    monkeypatch.setattr(api, "WAKE", api.threading.Event())
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path/"mpl"))

    def load(symbols, start, end, role):
        local.calls.append((tuple(symbols),start,end,role))
        if local.error:
            raise ValueError(local.error)
        days = [d for d in DATES if start <= d <= end]
        bars = {(d,s):prices.Bar(10., local.price, 1., "sz_main", "制造业") for d in days for s in symbols}
        return prices.Tape(days, next((d for d in DATES if d > end),None), bars,
                           {d:100.+i for i,d in enumerate(days)}, {A:"名称甲",B:"名称乙"}, MarketEvidence({},{}),
                           scores={(d,s):(.7,1) for d,s in bars}, full={d:1000. for d in days})

    monkeypatch.setattr(prices, "load", load)
    return local


def create(**kwargs):
    return {"action":"create","request_id":uuid4().hex,"name":"个人组合","items":[{"stock":A}], **kwargs}


def change(saved, **kwargs):
    return {**saved,"action":"allocate","request_id":uuid4().hex,"items":[{"stock":B}], **kwargs}


def refresh(saved):
    return store.run_once()["states"][saved["id"]]


def test_repeat_request_stale_writers_and_same_close_edits(env):
    assert store.run_once()["status"] == "idle"
    assert not store.payload()["portfolios"] and not store.ROOT.exists()
    request = create()
    first = store.save(request)
    assert store.save(request) == first
    with pytest.raises(store.Conflict):
        store.save({**request, "name":"另一份"})
    second = store.save(change(first))
    assert second == {**first, "revision":2}
    with pytest.raises(store.Conflict):
        store.save(change(first))
    assert store.save(request) == first
    assert store.payload()["config"]["events"] == [
        dict(type="allocation",date=FRI,items=[dict(stock=B,name="名称乙",weight=1.)])]
    assert store.payload(first["id"],revision=1)["config"]["events"][0]["items"][0]["stock"] == A
    with pytest.raises(ValueError):
        store.save(change(second,items=[]))
    empty = store.save(change(second,items=[],confirm_cash=True))
    assert refresh(empty) == "completed"
    assert not store.payload()["report"]["positions"]


def test_weekend_uses_last_close_and_waits_for_market_receipt(env):
    env.today = WEEKEND
    env.inputs = None
    saved = store.save(create())
    assert store.payload()["config"]["events"][0]["date"] == FRI
    assert store.run_once()["status"] == "waiting"
    assert not env.calls and not store.payload()["report"]
    env.inputs = {"seal":"ready"}
    assert refresh(saved) == "completed"
    report = store.payload()["report"]
    assert report["date"] == FRI and report["plan"]["execution_date"] == MON
    assert not report["trades"] and not report["positions"]


def test_before_first_close_pending_then_next_open(env):
    env.today = MON
    saved = store.save(create())
    assert refresh(saved) == "waiting"
    assert store.payload()["status"] == "pending"
    assert not env.calls and not store.payload()["report"]
    env.target = MON
    assert refresh(saved) == "completed"
    assert not store.payload()["report"]["trades"]
    assert refresh(saved) == "completed" and len(env.calls) == 1
    env.target = env.today = TUE
    assert refresh(saved) == "completed"
    trade, = store.payload()["report"]["trades"]
    assert (trade["signal_date"],trade["date"]) == (MON,TUE)


def test_immutable_archives_and_integrity_checks(env):
    saved = store.save(create())
    assert refresh(saved) == "completed"
    old = store.payload()["report"]
    env.target = env.today = MON
    assert refresh(saved) == "completed"
    assert len(store.payload()["history"]) == 2
    frozen = store.payload(saved["id"], old["run_id"])
    assert frozen["status"] == "archived" and frozen["report"] == old
    other = store.save(create(name="另一份"))
    with pytest.raises(FileNotFoundError):
        store.payload(other["id"], old["run_id"])
    archive = paths.ARTIFACT_RUNS_ROOT / old["run_id"] / "reports" / "intent.json"
    archive.write_bytes(archive.read_bytes()+b" ")
    with pytest.raises(ValueError, match="摘要"):
        store.payload(saved["id"], old["run_id"])


def test_default_is_tracking_before_more_recent_trials(env):
    track = store.save(create())
    trial = store.save(create(mode="backtest", start=WED, end=THU, model="research_best"))
    assert store.payload()["config"]["id"] == track["id"]
    assert store.payload(trial["id"])["config"]["mode"] == "backtest"


def test_backtest_is_frozen_across_new_market_sources(env):
    saved = store.save(create(mode="backtest", start=WED, end=THU, model="research_best"))
    assert refresh(saved) == "completed"
    assert env.calls == [((A,),WED,THU,"research_best")]
    report = store.payload()["report"]
    env.today = env.target = TUE
    env.inputs = {"seal":"new"}
    assert refresh(saved) == "completed"
    assert len(env.calls) == 1 and store.payload()["report"] == report
    for params in ({},dict(action="flow",amount=500)):
        with pytest.raises(ValueError):
            store.save(change(saved, **params))


def test_close_before_scores_recovers_and_follows_same_day_model_without_rewriting_fills(env, monkeypatch):
    load = prices.load

    def on_close(symbols, start, end, role, **kwargs):
        tape = load(symbols, start, end, role)
        report = env.inputs["report"]
        assert kwargs.get("live_report") == (report or "")
        if report is None:
            tape.scores.clear()
            tape.full.clear()
            tape.model_error = "等待收盘报告。"
            return tape
        tape.source.update(report_run=report, account=role, report_date=end,
                           model_id=report, package_id=report, ledger_run_id=report)
        tape.account = dict(as_of=end, model_id=report, package_id=report, ledger_run_id=report,
                            arm="candidate", cost="double")
        tape.scores[end,A] = (.6, 2) if report == "replacement" else (.7, 1)
        return tape

    def scores(account, day, symbols):
        assert symbols == [A]
        model = account["model_id"]
        score, rank = (.6, 2) if model == "replacement" else (.7, 1)
        return dict(date=day, model_id=model, package_id=model, pool_size=2,
                    rows={A:dict(score=score, rank=rank, rank_from=rank, rank_to=rank,
                                 score_status="normal", score_label="正常融合")})

    monkeypatch.setattr(prices, "load", on_close)
    monkeypatch.setattr(prices, "_snapshot", scores, raising=False)
    saved = store.save(create())
    env.inputs = {"report":"first"}
    assert refresh(saved) == "completed"
    first = store.payload()["report"]
    assert first["score_snapshot"]["rows"][A]["rank"] == 1 and not first["positions"]
    env.today = env.target = MON
    env.inputs = {"report":None}
    status = store.run_once()
    early = store.payload()["report"]
    assert status["status"] == "partial" and status["score_pending"] == 1
    assert early["score_state"] == "pending" and early["positions"][0]["rank"] is None
    assert early["source"]["signals"][MON]["scores"] == {}
    assert early["orders"][0]["signal_date"] == FRI
    assert store.run_once()["score_pending"] == 1 and len(env.calls) == 2
    for model, score, rank in [("second", .7, 1), ("replacement", .6, 2)]:
        env.inputs = {"report":model}
        assert refresh(saved) == "completed"
        now = store.payload()["report"]
        assert now["score_state"] == "ready" and now["score_snapshot"]["report_run"] == model
        assert now["source"]["signals"][FRI] == first["source"]["signals"][FRI]
        assert now["source"]["signals"][MON]["scores"][A] == [score, rank]
        for row in now["positions"] + now["plan"]["items"]:
            assert (row["score"], row["rank"]) == (score, rank)
        assert now["orders"] == early["orders"] and now["history"] == early["history"]
        assert next(c for c in now["comparisons"] if c["key"]=="full_pool")["status"] == "ready"
        assert store.payload(saved["id"], early["run_id"])["report"] == early
        assert refresh(saved) == "completed" and store.payload()["report"] == now
    html = api.render(store.payload(),"html").decode()
    assert "全池序位" in html and "replacement" in html and "正常融合" in html and "0.6000" in html
    from openpyxl import load_workbook
    wb = load_workbook(BytesIO(api.render(store.payload(),"xlsx")))
    assert wb["收盘评分"]["B5"].number_format == "0.0000" and wb["收盘评分"]["B5"].value == .6
    wb.close()
    assert api.render(store.payload(),"pdf").startswith(b"%PDF")
    assert len(env.calls) == len(store.payload()["history"]) == 4


def test_current_input_requires_the_verified_published_version(monkeypatch):
    from my_strategy.research_workbench import daily_report, expert_joint_evolution, market_update
    receipt = dict(target_date=MON, local_tail_inputs="verified",
                   pipeline={s:dict(status="completed") for s in ("raw","tail")})
    monkeypatch.setattr(expert_joint_evolution, "_latest_update", lambda:receipt)
    monkeypatch.setattr(market_update, "input_revision", lambda:"verified")
    monkeypatch.setattr(daily_report, "_catalog", lambda:[dict(run_id="old",date=MON)])
    state = dict(status="pending")
    monkeypatch.setattr(daily_report, "_latest", lambda *args:state)
    assert store._inputs(MON)["report"] is None
    state.update(status="partial",run_id="preview")
    assert store._inputs(MON)["report"] is None
    state.update(status="completed",run_id="old")
    assert store._inputs(MON)["report"] == "old"


@pytest.mark.parametrize("at,expected", [("09:29",B),("09:30",A),("10:00",A)])
def test_model_handover_uses_portfolio_refresh_clock_not_just_report_time(env, monkeypatch, at, expected):
    load = prices.load

    def on_close(symbols, start, end, role, *, live_report):
        tape = load(symbols, start, end, role)
        tape.source.update(report_run=live_report, account=role, report_date=end,
                           model_id=live_report, package_id=live_report, ledger_run_id=live_report,
                           report_created_at=end+"T17:00:00+08:00")
        winner = A if live_report=="first" else B
        tape.scores.update({(end,s):(.8,1) if s==winner else (.1,2) for s in symbols})
        return tape

    monkeypatch.setattr(prices, "load", on_close)
    saved = store.save(create(policy="model", items=[dict(stock=A),dict(stock=B)]))
    env.inputs = {"report":"first"}
    assert refresh(saved) == "completed"
    env.inputs = {"report":"replacement"}
    monkeypatch.setattr(store, "stamp", lambda: MON+"T"+at+":00+08:00")
    assert refresh(saved) == "completed"
    result = store.payload()["report"]
    assert result["source"]["report_run"] == "replacement"
    assert result["source"]["signals"][FRI]["scores"][expected][1] == 1
    monkeypatch.setattr(store, "stamp", lambda: MON+"T10:15:00+08:00")
    assert refresh(saved) == "completed" and len(env.calls) == 2
    env.target = MON
    env.inputs = {"report":"next"}
    monkeypatch.setattr(store, "stamp", lambda: MON+"T17:30:00+08:00")
    assert refresh(saved) == "completed"
    assert store.payload()["report"]["trades"][0]["stock"] == expected


def test_pending_scores_expire_once_at_next_open_without_inventing_a_fill(env, monkeypatch):
    load = prices.load

    def on_close(symbols, start, end, role, *, live_report):
        tape = load(symbols, start, end, role)
        if not live_report:
            tape.scores.clear()
            tape.full.clear()
            tape.model_error = "等待正式日报。"
        else:
            tape.source.update(report_run=live_report, report_date=end, report_created_at=end+"T17:00:00+08:00")
        return tape

    monkeypatch.setattr(prices, "load", on_close)
    saved = store.save(create(policy="model"))
    env.inputs = {"report":None}
    assert refresh(saved) == "score_pending"
    monkeypatch.setattr(store, "stamp", lambda: MON+"T09:29:00+08:00")
    assert refresh(saved) == "score_pending" and len(env.calls) == 1
    monkeypatch.setattr(store, "stamp", lambda: MON+"T10:00:00+08:00")
    assert refresh(saved) == "score_pending" and len(env.calls) == 2
    assert store.payload()["report"]["plan"]["status"] == "blocked"
    assert refresh(saved) == "score_pending" and len(env.calls) == 2
    env.inputs = {"report":"late"}
    assert refresh(saved) == "completed"
    assert store.payload()["report"]["source"]["signals"][FRI]["missed_open"]
    env.target = MON
    env.inputs = {"report":"next"}
    monkeypatch.setattr(store, "stamp", lambda: MON+"T17:30:00+08:00")
    assert refresh(saved) == "completed"
    assert not store.payload()["report"]["orders"]


def test_proposal_crossing_the_open_is_never_published_as_executable(env, monkeypatch):
    saved = store.save(create(policy="model"))
    env.inputs = {"report":"friday"}
    monkeypatch.setattr(store, "stamp", lambda: MON+"T09:29:59+08:00")
    load = prices.load

    def slow_load(symbols, start, end, role, *, live_report):
        tape = load(symbols, start, end, role)
        tape.source.update(report_run=live_report, report_date=end, report_created_at=end+"T17:00:00+08:00")
        monkeypatch.setattr(store, "stamp", lambda: MON+"T09:30:00+08:00")
        return tape

    monkeypatch.setattr(prices, "load", slow_load)
    assert refresh(saved) == "pending" and not store.payload()["history"]
    assert refresh(saved) == "completed"
    assert store.payload()["report"]["plan"]["status"] == "blocked"
    assert refresh(saved) == "completed" and len(env.calls) == 2


@pytest.mark.parametrize("cause", ["score","comparison","mismatch"])
def test_missing_scores_keep_valuation_and_retry_same_publication_but_mismatch_blocks(env, monkeypatch, cause):
    from my_strategy.research_workbench.score_snapshot import ScoreUnavailable
    load = prices.load

    def on_close(symbols, start, end, role, *, live_report):
        tape = load(symbols, start, end, role)
        if env.unavailable == "score":
            tape.scores.clear()
            tape.full.clear()
            tape.model_error = "等待评分"
        else:
            tape.source.update(report_run=live_report, report_date=end, model_id="M",account=role)
            tape.account = {"model_id":"M"}
        return tape

    def details(*args):
        if env.unavailable == "comparison":
            raise ScoreUnavailable("当日没有可核验的全池评分记录。")
        if env.unavailable == "mismatch":
            raise ValueError("评分来源、日期或账户版本不符。")
        return dict(rows={A:dict(rank=1,score=.7)})

    monkeypatch.setattr(prices, "load", on_close)
    monkeypatch.setattr(prices, "_snapshot", details)
    env.inputs = {"report":"first"}
    env.unavailable = None
    saved = store.save(create())
    assert refresh(saved) == "completed"
    first = store.payload()["report"]
    env.target = env.today = MON
    env.inputs = {"report":"second"}
    env.unavailable = cause
    if cause == "mismatch":
        assert refresh(saved) == "blocked" and store.payload()["report"] == first
        return
    assert refresh(saved) == "score_pending"
    pending = store.payload()["report"]
    assert pending["date"] == MON and pending["positions"] and pending["orders"]
    assert pending["source"]["signals"][FRI] == first["source"]["signals"][FRI]
    assert refresh(saved) == "blocked" and len(store.payload()["history"]) == 2
    env.unavailable = None
    env.now += 500
    assert refresh(saved) == "completed"
    current = store.payload()["report"]
    assert current["history"] == pending["history"] and current["orders"] == pending["orders"]
    assert current["score_snapshot"]["rows"][A]["rank"] == 1
    assert refresh(saved) == "completed" and len(store.payload()["history"]) == 3


def test_changed_settled_pnl_blocks_replacement(env):
    saved = store.save(create())
    env.today = env.target = MON
    assert refresh(saved) == "completed"
    old = store.payload()["report"]
    env.price = 10.5
    env.inputs = {"seal":"revised"}
    assert refresh(saved) == "blocked"
    latest = store.payload()
    assert latest["status"] == "blocked" and latest["report"] == old
    assert "不一致" in latest["failure"]["message"]
    assert len(latest["history"]) == 1


def test_bounded_failure_retries_and_explicit_recovery(env):
    saved = store.save(create())
    env.error = "等待价格核验"
    for i in range(1,4):
        assert refresh(saved) == "blocked"
        assert store.payload()["failure"]["tried"] == i
        assert refresh(saved) == "blocked" and len(env.calls) == i
        env.now += 500
    assert refresh(saved) == "blocked" and len(env.calls) == 3
    with pytest.raises(store.Conflict):
        store.request_retry(saved["id"], 9)
    env.error = ""
    assert store.request_retry(saved["id"],1) == saved
    assert refresh(saved) == "completed" and len(env.calls) == 4
    assert "failure" not in store.payload()


def test_manual_cash_transfers_use_latest_verified_balance(env):
    env.today = MON
    saved = store.save(create(mode="manual",initial_cash=0,items=[dict(stock=A,shares=100,cost=8)]))
    assert refresh(saved) == "completed"
    assert store.payload()["report"]["date"] == FRI
    deposit = store.save(change(saved,action="flow",amount=1000))
    with pytest.raises(ValueError):
        store.save(change(deposit,action="flow",amount=-100))
    assert refresh(deposit) == "completed"
    with pytest.raises(ValueError):
        store.save(change(deposit,action="flow",amount=-1001))
    withdrawal = store.save(change(deposit,action="flow",amount=-200))
    assert refresh(withdrawal) == "completed"
    r = store.payload()["report"]
    assert r["cash"] == 800 and r["equity"] == 1800 and r["pnl"] == 0


@pytest.mark.parametrize("params",[
    dict(request_id="short"), dict(mode="other"), dict(policy="unknown"),
    dict(name=" "), dict(items=[]), dict(items=[dict(stock=A),dict(stock=A)]),
    dict(items=[dict(stock="000099.SZ")]), dict(rebalance=True), dict(initial_cash=0),
    dict(fee_bps=float("nan")), dict(slippage_bps=-.1), dict(model="other"),
    dict(mode="manual",items=[dict(stock=A,shares=.1,cost=10)]),
    dict(policy="weight",items=[dict(stock=A,weight=.95)],cash_buffer=.1),
    dict(mode="backtest",start=WEEKEND,end=MON),
    dict(mode="backtest",start=FRI,end=FRI),dict(mode="backtest",start=WED,end=MON),
    dict(mode="backtest",start=WED,end=FRI,items=[dict(stock=B)]),
])
def test_invalid_portfolios_never_enter_the_schedule(env, params):
    with pytest.raises(ValueError):
        store.save(create(**params))
    assert not store.payload()["portfolios"] and not env.calls


def test_personal_rotation_setting_is_a_separate_version(env):
    first = store.save(create())
    assert refresh(first)=="completed"
    env.today=env.target=MON
    assert refresh(first)=="completed"
    before = store.payload()
    options = dict(mode="simulate",scope="reserve",reserve=[B],limit=1)
    setting = change(first,action="rotation",rotation=options)
    saved = store.save(setting)
    assert saved["revision"]==2 and saved==store.save(setting)
    assert refresh(saved)=="completed"
    after = store.payload()
    assert after["config"]["events"]==before["config"]["events"]
    assert after["config"]["rotation"]==options
    assert after["report"]["run_id"] != before["report"]["run_id"]
    assert [dict(row,run_id=before["report"]["run_id"]) for row in after["report"]["trades"]] == before["report"]["trades"]
    assert store.payload(first["id"],before["report"]["run_id"])["report"]==before["report"]


@pytest.mark.parametrize("options",[
    dict(mode="bad"),dict(mode="off",limit=False),dict(limit=4),dict(scope="public"),
    dict(scope="reserve"),dict(scope="reserve",reserve=[B,B]),dict(scope="reserve",reserve=["000000.SH"]),
    dict(scope="list",reserve=[B]),dict(mode="simulate",live=True)])
def test_reject_invalid_personal_rotation_settings(env, options):
    with pytest.raises(ValueError):
        store.save(create(rotation=options))
    with pytest.raises(ValueError):
        store.save(create(mode="manual",items=[dict(stock=A,shares=100,cost=10)],rotation=dict(mode="simulate")))
    assert not store.payload()["portfolios"]


class Handler:
    """Use in-memory response buffers without opening a service or scheduler."""
    def __init__(self, body=None, release="test"):
        self.server = SimpleNamespace(release={"read_only":False,"release_id":"test"})
        raw = json.dumps(body).encode()
        self.rfile = BytesIO(raw)
        self.headers = Message()
        self.headers["Content-Type"] = "application/json"
        self.headers["Content-Length"] = str(len(raw))
        self.headers["X-KHQuant-Release"] = release

    def _json(self, status, data):
        self.status, self.data = status, data

    def _send(self, status, data, mime, filename):
        self.status, self.data, self.mime, self.filename = status, data, mime, filename


def test_api_rejects_stale_release_and_distinguishes_conflicts(env):
    body = create()
    stale = Handler(body,release="stale")
    api.handle_post(stale)
    assert stale.status == 409 and not api.WAKE.is_set() and not store.ROOT.exists()
    invalid = Handler(create(items=[]))
    api.handle_post(invalid)
    assert invalid.status == 400 and not api.WAKE.is_set()
    created = Handler(body)
    api.handle_post(created)
    assert created.status == 202 and api.WAKE.is_set()
    repeat = Handler(body)
    api.handle_post(repeat)
    assert repeat.status == 202 and repeat.data == created.data
    conflict = Handler({**body,"name":"另一份"})
    api.handle_post(conflict)
    assert conflict.status == 409
    assert refresh(created.data) == "completed"
    queried = Handler()
    queried.server.release["read_only"] = True
    route = "/api/intent"
    api.handle_get(queried,route,"id="+created.data["id"])
    assert queried.status == 200 and queried.data["read_only"]
    assert queried.data["report"]["id"] == created.data["id"]
    api.handle_get(queried,route,"id="+"1"*32)
    assert queried.status == 404
    for query in ("id=123", "run=other", "id=1&id=2", "revision=2", "id="+created.data["id"]+"&revision=-1"):
        with pytest.raises(ValueError):
            api.handle_get(queried,route,query)


@pytest.mark.parametrize("fmt,header", [("html",b"<!"),("xlsx",b"PK"),("pdf",b"%PDF")])
def test_exports_use_the_named_frozen_edition(env,fmt,header):
    saved = store.save(create(mode="backtest",start=WED,end=FRI,name="<组合>"))
    assert refresh(saved) == "completed"
    run = store.payload()["report"]["run_id"]
    handler = Handler()
    query = f"id={saved['id']}&run={run}&format={fmt}"
    api.handle_get(handler,"/api/intent/export",query)
    assert handler.status == 200 and handler.data.lstrip().startswith(header)
    assert handler.filename.endswith(f"{run}.{fmt}")
    if fmt == "html":
        html = handler.data.decode()
        assert "&lt;组合&gt;" in html and "<组合>" not in html and run in html


def test_pending_withdrawals_cannot_overdraw_settled_cash(env):
    saved = store.save(create(initial_cash=1000))
    assert refresh(saved) == "completed"
    env.today = MON
    pending = store.save(change(saved,action="flow",amount=-600))
    assert refresh(pending) == "completed"
    with pytest.raises(ValueError):
        store.save(change(pending,action="flow",amount=-600))


def test_recovered_inputs_clear_stale_failure_without_republishing(env):
    saved = store.save(create())
    assert refresh(saved) == "completed"
    frozen = store.payload()["report"]
    env.inputs = {"seal":"temporary"}
    env.error = "临时输入不完整"
    assert refresh(saved) == "blocked" and store.payload()["status"] == "blocked"
    env.inputs = {"seal":"a"}
    env.error = ""
    assert refresh(saved) == "completed"
    recent = store.payload()
    assert recent["status"] == "ready" and "failure" not in recent
    assert recent["report"] == frozen and len(recent["history"]) == 1


def test_concurrent_edit_during_generation_never_publishes_wrong_revision(env,monkeypatch):
    first = store.save(create())
    generate = prices.load

    def edit_and_load(*args):
        store.save(change(first))
        return generate(*args)

    monkeypatch.setattr(prices,"load",edit_and_load)
    assert refresh(first) == "pending"
    assert store.payload()["revision"] == 2 and not store.payload()["history"]
    monkeypatch.setattr(prices,"load",generate)
    assert refresh(first) == "completed"
    assert store.payload()["report"]["revision"] == 2


def test_market_source_change_during_calculation_is_detected(env, monkeypatch):
    first = store.save(create())
    generate = prices.load

    def change_inputs(*args):
        env.inputs = {"seal":"b"}
        return generate(*args)

    monkeypatch.setattr(prices,"load",change_inputs)
    assert refresh(first) == "blocked"
    assert not store.payload()["history"]
    assert refresh(first) == "completed"


def test_new_allocations_and_flows_never_affect_prior_returns(env):
    env.target = env.today = THU
    first = store.save(create())
    env.target = env.today = FRI
    assert refresh(first) == "completed"
    friday = store.payload()["report"]
    assert [p["stock"] for p in friday["positions"]] == [A]

    # A new target and two deposits are saved on Monday, before a verified close.
    env.today = MON
    latest = store.save(change(first))
    for amount in (2500,7500):
        latest = store.save(change(latest,action="flow",amount=amount))
    assert refresh(latest) == "completed"
    snapshot = store.payload()["report"]
    assert env.calls[-1][0] == (A,)
    for field in ("history","orders","plan","positions","total_return","cash","comparisons"):
        assert snapshot[field] == friday[field]
    assert store.payload(first["id"],friday["run_id"])["report"] == friday

    # Monday's transfer is cash only. Monday's allocation cannot trade on Monday.
    env.target = MON
    assert refresh(latest) == "completed"
    monday = store.payload()["report"]
    assert monday["history"][:-1] == friday["history"]
    assert monday["flow"] == 10000 and monday["cash"] == pytest.approx(friday["cash"]+10000)
    assert monday["total_return"] == pytest.approx(friday["total_return"])
    assert [p["stock"] for p in monday["positions"]] == [A]
    assert monday["plan"]["execution_date"] == TUE

    env.target = env.today = TUE
    assert refresh(latest) == "completed"
    tuesday = store.payload()["report"]
    assert tuesday["history"][:-1] == monday["history"]
    assert [p["stock"] for p in tuesday["positions"]] == [B]
    assert [t["action"] for t in tuesday["trades"] if t["date"] == TUE] == ["SELL","BUY"]

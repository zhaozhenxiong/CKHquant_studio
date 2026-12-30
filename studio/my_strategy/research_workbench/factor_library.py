"""Close-known stock percentiles and six soft market states for adaptive research."""

from __future__ import annotations

import numpy as np
import pandas as pd

from my_strategy.validation.leakage import validate_feature_columns_no_lookahead

KEYS = ["date", "stock"]
FACTORS = (
    "f_trend",
    "f_momentum",
    "f_breakout",
    "f_reversal",
    "f_volume",
    "f_industry",
    "f_defense",
    "f_liquidity",
)
DIMENSIONS = ("trend", "breadth", "volatility", "liquidity", "rotation", "sentiment")
PROBABILITIES = ("p_up", "p_mild", "p_range", "p_choppy", "p_down", "p_crisis")
STATES = ("强势上涨", "温和上涨", "低波震荡", "高波震荡", "下跌", "危机")
# Fixed rule profiles, not fitted to the development or forward windows.
# Higher volatility and faster sector rotation correspond to larger scores.
PROFILES = np.array(
    [
        [87, 80, 45, 70, 35, 70],
        [67, 60, 35, 52, 45, 55],
        [50, 50, 28, 45, 45, 50],
        [50, 50, 74, 55, 65, 50],
        [28, 31, 55, 45, 52, 35],
        [12, 15, 90, 42, 70, 12],
    ]
)


def known_industry(values: pd.Series) -> pd.Series:
    """Unknown classifications are never treated as a shared industry."""
    return values.mask(values.isna() | values.isin(["unknown", "", "未分类", "未知"]))


def _industries(market, mom5, mom20, calendar):
    # Use only today's membership for today's cross section. Exclude the stock
    # itself and require at least two contemporaneous peers for a sector score.
    keys = [market.date, known_industry(market.industry)]
    grouped = mom5.groupby(keys, sort=False, observed=True)
    n = grouped.transform("count")
    peers = (grouped.transform("sum") - mom5) / (n - 1).where(n >= 3)
    strength = peers + 0.25 * (mom20 - mom5)
    sectors = grouped.mean().where(grouped.count() >= 3).unstack().reindex(calendar)
    ranks = sectors.rank(axis=1, pct=True)
    # A complete reversal of the industry ordering changes mean rank by ~0.5.
    rotation = ranks.diff(5).abs().mean(axis=1).mul(200).clip(0, 100)
    return strength, rotation


def _states(benchmark, close, returns, amount, ma20, rotation):
    index = benchmark.close
    change = index.pct_change(fill_method=None)
    move = 0.7 * index.pct_change(20, fill_method=None) + 0.3 * index.pct_change(5, fill_method=None)
    trend = 50 + 50 * np.tanh(move / 0.06)
    above = close.gt(ma20).astype(float).where(ma20.notna()).mean(axis=1)
    rising = returns.gt(0).astype(float).where(returns.notna()).mean(axis=1)
    breadth = 100 * (0.65 * above + 0.35 * rising.rolling(5).mean())
    # Blend a fixed daily volatility scale with an exclusively lagged reference.
    vol = change.rolling(10, min_periods=5).std(ddof=0)
    reference = vol.shift().rolling(60, min_periods=20).median().fillna(0.01).clip(lower=0.005)
    volatility = 50 + 50 * np.tanh((vol - 0.5 * (reference + 0.012)) / 0.009)
    turnover = amount.sum(axis=1, min_count=1)
    normal = turnover.shift().rolling(20, min_periods=5).median()
    liquidity = 50 + 50 * np.tanh((turnover / normal - 1) / 0.5)
    tails = (returns.ge(0.05).astype(float) - returns.le(-0.05)).where(returns.notna()).mean(axis=1)
    sentiment = 100 * (0.65 * rising + 0.35 * (0.5 + 0.5 * np.tanh(tails / 0.1)))
    out = pd.DataFrame(
        {
            "trend": trend,
            "breadth": breadth,
            "volatility": volatility,
            "liquidity": liquidity,
            "rotation": rotation,
            "sentiment": sentiment,
        },
        index=index.index,
    )
    out["warmup"] = out[["trend", "breadth", "volatility", "liquidity"]].isna().any(axis=1)
    out[list(DIMENSIONS)] = out[list(DIMENSIONS)].fillna(50.0).clip(0, 100)
    delta = (out[list(DIMENSIONS)].to_numpy(dtype=float)[:, None] - PROFILES) / [18, 21, 22, 30, 35, 30]
    affinity = np.exp(-0.5 * np.square(delta).sum(axis=2))
    # Normalized state affinities are descriptive weights, not calibrated forecasts.
    out[list(PROBABILITIES)] = affinity / affinity.sum(axis=1, keepdims=True)
    out["state"] = np.asarray(STATES)[affinity.argmax(axis=1)]
    shock = (change.abs() > (3 * reference).clip(lower=0.03)) | (turnover < 0.45 * normal)
    out["anomaly"] = shock.fillna(False) | out.volatility.ge(95)
    risk = (
        0.35 * out.volatility
        + 0.25 * (100 - out.trend)
        + 0.20 * (100 - out.breadth)
        + 0.10 * (100 - out.liquidity)
        + 0.10 * (100 - out.sentiment)
    ) / 100
    out["risk"] = (risk + 0.12 * out.anomaly).clip(0, 1)
    return out.reset_index()


def build(market: pd.DataFrame, benchmark: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return index-aligned factor percentiles and one state per market close.

    Requires adjusted OHLC, consistent volume units, point-in-time industry and
    a complete benchmark calendar. Missing quotes interrupt rolling windows.
    Invalid keys, prices or chronology raise ValueError. No labels are read.
    """
    prices = ["open", "high", "low", "close"]
    volume = "feature_volume" if "feature_volume" in market else "volume"
    fields = [*prices, volume, "amount", "industry"]
    if not validate_feature_columns_no_lookahead([*fields, *FACTORS, *DIMENSIONS])["ok"]:
        raise ValueError("因子输入含未来字段。")
    if (
        market.empty
        or not market.index.is_unique
        or market[KEYS].isna().any(axis=None)
        or market.duplicated(KEYS).any()
        or not market.date.is_monotonic_increasing
        or not pd.api.types.is_datetime64_any_dtype(market.date)
    ):
        raise ValueError("市场输入要求有序、唯一的股票日。")
    calendar = pd.DatetimeIndex(market.date.unique(), name="date")
    if (
        not benchmark.date.is_monotonic_increasing
        or not benchmark.date.is_unique
        or not benchmark.date.notna().all()
        or not calendar.isin(benchmark.date).all()
        or benchmark.date.between(calendar[0], calendar[-1]).sum() != len(calendar)
    ):
        raise ValueError("基准交易日不完整或无序。")
    benchmark = benchmark.set_index("date").reindex(calendar)
    numeric = market[[*prices, volume, "amount"]]
    if (
        not np.isfinite(benchmark[["open", "close"]]).all(axis=None)
        or not benchmark[["open", "close"]].gt(0).all(axis=None)
        or np.isinf(numeric).any(axis=None)
        or numeric[prices].le(0).any(axis=None)
        or numeric[[volume, "amount"]].lt(0).any(axis=None)
        or market[["open", "close", "low"]].gt(market.high, axis=0).any(axis=None)
        or market[["open", "close"]].lt(market.low, axis=0).any(axis=None)
    ):
        raise ValueError("市场价格或成交数据无效。")
    day = calendar.get_indexer(market.date)
    symbol, stocks = pd.factorize(market.stock)
    valid = (market[prices].notna().all(axis=1) & market[volume].gt(0)).to_numpy()

    def wide(field):
        array = np.full((len(calendar), len(stocks)), np.nan)
        array[day[valid], symbol[valid]] = market[field].to_numpy(dtype=float, na_value=np.nan)[valid]
        return pd.DataFrame(array, index=calendar)

    def rows(values):
        return pd.Series(values.to_numpy()[day, symbol], index=market.index)

    close, high, vol, amount = map(wide, ["close", "high", volume, "amount"])
    amount = amount.where(amount > 0)
    ret = close.pct_change(fill_method=None)
    ma20 = close.rolling(20).mean()
    mom5 = close.pct_change(5, fill_method=None).where(close.rolling(6).count().eq(6))
    mom20 = close.pct_change(20, fill_method=None).where(close.rolling(21).count().eq(21))
    breakout = close / high.shift().rolling(20).max() - 1
    flow = np.sign(ret) * vol
    pressure = flow.rolling(10).sum() / vol.rolling(10).sum()
    reversal = -(close / ma20 - 1) / ret.rolling(20).std(ddof=0).clip(lower=0.001)
    downside = ret.clip(upper=0).pow(2).rolling(20).mean().pow(0.5)
    impact = (ret.abs() / amount).rolling(20).mean()
    industry, rotation = _industries(market, rows(mom5), rows(mom20), calendar)
    result = pd.DataFrame(
        {
            "f_trend": rows(close.rolling(5).mean() / ma20 - 1),
            "f_momentum": rows((1 + mom20) / (1 + mom5) - 1),
            "f_breakout": rows(breakout + 0.03 * (vol / vol.shift().rolling(20).mean() - 1).clip(-1, 3)),
            "f_reversal": rows(reversal),
            "f_volume": rows(pressure),
            "f_industry": industry,
            "f_defense": rows(-downside + 0.25 * (close / close.rolling(20).max() - 1)),
            "f_liquidity": rows(np.log(amount.rolling(20).mean()) - np.log1p(1e9 * impact)),
        },
        index=market.index,
    )
    result = result.groupby(market.date, sort=False).rank(pct=True, method="average")
    states = _states(benchmark, close, ret, amount, ma20, rotation)
    return result, states

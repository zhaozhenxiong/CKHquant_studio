"""Point-in-time contracts for trainable adjusted structure snapshots."""

import copy
import hashlib
import re

import pandas as pd
import pytest

from my_strategy.research_workbench import expert_structure_features as features


def bar(day, high, low, close=None, *, volume=100.0, stock="000001.SZ"):
    close = (high + low) / 2 if close is None else close
    return {"stock": stock, "date": f"2026-01-{day:02d}", "open": low + .1,
            "high": float(high), "low": float(low), "close": float(close), "volume": volume,
            "status": "tradable", "is_closed": True}


def wave_bars(count=72):
    rows = []
    for index in range(count):
        close = 20 + index * .025 + (index % 12 - 5.5) * .55
        rows.append({"stock": "000001.SZ", "date": str(pd.Timestamp("2026-01-02") + pd.Timedelta(days=index))[:10],
                     "open": close - .08, "high": close + .28, "low": close - .31, "close": close,
                     "volume": 1000 + (index % 9) * 30, "status": "tradable", "is_closed": True})
    return rows


def snapshot_rows(rows, **kwargs):
    return features.build_structure_snapshots(pd.DataFrame(rows), **kwargs)["rows"]


def feature_at(rows, index):
    return rows[index]["features"]


def test_snapshot_metadata_and_batch_attach_are_one_to_one_and_reproducible():
    rows = wave_bars(26)
    second = [dict(row, stock="600000.SH") for row in reversed(wave_bars(26))]
    interleaved = [item for pair in zip(rows, second, strict=True) for item in pair]
    snapshot = features.build_structure_snapshots(pd.DataFrame(interleaved))

    assert snapshot["schema"] == features.SCHEMA
    metadata = snapshot["metadata"]
    assert metadata["price_basis"] == "adjusted"
    assert metadata["code_semantic_version"] == features.CODE_SEMANTIC_VERSION
    assert re.fullmatch(r"[0-9a-f]{64}", metadata["input_sha256"])
    assert metadata["input_rows"] == 52 and metadata["stock_count"] == 2
    assert metadata["join"] == {"keys": ["date", "stock"], "validate": "one_to_one"}
    assert metadata["confirmation_policy"]["fractal"] == "right_bar_closed"
    assert metadata["confirmation_policy"]["fvg"] == "third_bar_closed"
    assert metadata["confirmation_policy"]["forming_pen"] == "excluded"
    assert metadata["confirmation_policy"]["developing_ict_sweep"] == "excluded"
    assert len(snapshot["rows"]) == 52
    keys = [(row["date"], row["stock"]) for row in snapshot["rows"]]
    assert len(keys) == len(set(keys))
    assert all(set(row) == {"date", "stock", "features"} for row in snapshot["rows"])

    reversed_snapshot = features.build_structure_snapshots(pd.DataFrame(list(reversed(interleaved))))
    assert reversed_snapshot["rows"] == snapshot["rows"]
    assert reversed_snapshot["metadata"]["input_sha256"] == metadata["input_sha256"]
    changed = copy.deepcopy(interleaved)
    changed[0]["close"] += .01
    changed[0]["open"] += .01
    assert features.build_structure_snapshots(pd.DataFrame(changed))["metadata"]["input_sha256"] != metadata["input_sha256"]

    source = pd.DataFrame(interleaved)
    attached, attach_metadata = features.attach_structure_features(source)
    assert attached.index.equals(source.index)
    assert attached.drop(columns="structure_features").equals(source)
    assert attach_metadata["input_sha256"] == metadata["input_sha256"]
    attached_by_key = {(row.stock, str(row.date)[:10]): row.structure_features for row in attached.itertuples()}
    for row in snapshot["rows"]:
        assert attached_by_key[(row["stock"], row["date"])] == row["features"]

    with pytest.raises(ValueError, match="price_basis"):
        features.build_structure_snapshots(pd.DataFrame(rows), price_basis="unadjusted")


def test_every_snapshot_equals_truncated_recompute_and_future_perturbation_cannot_change_past():
    rows = wave_bars(72)
    complete = snapshot_rows(rows)
    for cutoff in range(len(rows)):
        truncated = snapshot_rows(rows[:cutoff + 1])
        assert truncated == complete[:cutoff + 1]

    perturbed = copy.deepcopy(rows)
    for index in range(48, len(perturbed)):
        close = 100 + (index % 5) * 9
        perturbed[index].update(open=close - 1, high=close + 4, low=close - 5, close=close,
                                volume=100000 + index)
    changed = snapshot_rows(perturbed)
    assert changed[:48] == complete[:48]
    assert changed[48:] != complete[48:]


def test_same_kind_fractal_replacement_waits_for_right_bar_and_preserves_chart_semantics():
    rows = [
        bar(1, 10, 8), bar(2, 12, 9), bar(3, 11, 8.5),
        bar(4, 11.2, 8.4), bar(5, 13, 9.5), bar(6, 12, 9),
        bar(7, 11.7, 9.1), bar(8, 11.9, 9.4), bar(9, 11.6, 9.2),
    ]
    snapshots = snapshot_rows(rows)
    assert feature_at(snapshots, 2)["fractal_price"] == 12
    assert feature_at(snapshots, 4)["fractal_price"] == 12
    assert feature_at(snapshots, 4)["fractal_age_bars"] == 2
    stronger = feature_at(snapshots, 5)
    assert stronger["fractal_kind"] == "top"
    assert stronger["fractal_price"] == 12
    assert stronger["fractal_confirmation_time"] == "2026-01-03"
    replaced = feature_at(snapshots, 8)
    assert replaced["fractal_kind"] == "top"
    assert replaced["fractal_price"] == 11.9
    assert replaced["fractal_confirmation_time"] == "2026-01-09"
    assert replaced["fractal_age_bars"] == 0


def test_forming_tail_is_not_a_confirmed_pen_until_opposite_fractal_confirms():
    rows = [
        bar(1, 11, 9), bar(2, 10, 8), bar(3, 9, 7),
        bar(4, 10, 8), bar(5, 12, 9), bar(6, 11, 8.5),
    ]
    snapshots = snapshot_rows(rows)
    forming = feature_at(snapshots, 4)
    assert forming["fractal_kind"] == "bottom"
    assert forming["pen_direction"] is None
    assert forming["pen_confirmation_time"] is None
    confirmed = feature_at(snapshots, 5)
    assert confirmed["pen_direction"] == "up"
    assert confirmed["pen_confirmation_time"] == "2026-01-06"
    assert confirmed["pen_start_time"] == "2026-01-03"
    assert confirmed["pen_end_time"] == "2026-01-05"
    assert confirmed["pen_slope"] == pytest.approx(2.5)
    assert confirmed["pen_age_bars"] == 0


def test_fvg_third_bar_confirmation_zone_distance_and_as_of_lifecycle():
    rows = [
        bar(1, 10, 9, 9.5), bar(2, 15, 8, 12), bar(3, 12, 11, 11.5),
        bar(4, 12, 10.7, 10.8), bar(5, 12, 9.8, 11.7), bar(6, 12, 9.5, 9.7),
        bar(7, 11, 9.4, 10.5),
    ]
    snapshots = snapshot_rows(rows)
    assert feature_at(snapshots, 1)["fvg_direction"] is None
    confirmed = feature_at(snapshots, 2)
    assert confirmed["fvg_direction"] == "bullish"
    assert confirmed["fvg_confirmation_time"] == "2026-01-03"
    assert confirmed["fvg_zone_low"] == 10 and confirmed["fvg_zone_high"] == 11
    assert confirmed["fvg_lifecycle_status"] == "active"
    assert confirmed["fvg_age_bars"] == 0
    assert confirmed["fvg_zone_position"] == "above"
    assert confirmed["fvg_zone_distance"] == pytest.approx(.5)
    assert feature_at(snapshots, 3)["fvg_lifecycle_status"] == "touched"
    assert feature_at(snapshots, 3)["fvg_zone_position"] == "inside"
    assert feature_at(snapshots, 3)["fvg_zone_distance"] == 0
    assert feature_at(snapshots, 4)["fvg_lifecycle_status"] == "filled"
    closed = feature_at(snapshots, 5)
    assert closed["fvg_lifecycle_status"] == "closed_through"
    assert closed["fvg_close_through_date"] == "2026-01-06"
    assert closed["fvg_is_active"] is False
    assert closed["fvg_zone_position"] == "below"
    assert closed["fvg_zone_distance"] == pytest.approx(.3)
    assert closed["fvg_age_bars"] == 3
    assert feature_at(snapshots, 2)["fvg_lifecycle_status"] == "active"


def test_confirmed_zone_divergence_strength_and_ages_are_exposed():
    rows = [
        bar(1, 10.5, 9.5, 10), bar(2, 9, 8, 8.5), bar(3, 10, 8.5, 9),
        bar(4, 11, 9, 10), bar(5, 12, 9.5, 11), bar(6, 13, 10, 12),
        bar(7, 14, 10.5, 13), bar(8, 15, 11, 14), bar(9, 14, 10.8, 10.9),
        bar(10, 14.2, 11, 11.1), bar(11, 15.2, 11.5, 11.6), bar(12, 14, 11.2, 11.5),
        bar(13, 13, 10.5, 11), bar(14, 11.5, 9.7, 10), bar(15, 12, 10, 11),
        bar(16, 13, 10.5, 12), bar(17, 16, 11, 14), bar(18, 14, 10.8, 12),
    ]
    snapshots = snapshot_rows(rows)
    divergences = [row["features"] for row in snapshots if row["features"]["divergence_direction"]]
    assert divergences, "fixture must confirm at least one same-direction pen divergence"
    divergence = divergences[-1]
    assert divergence["divergence_direction"] == "top"
    assert divergence["divergence_strength"] > 0
    assert divergence["divergence_age_bars"] >= 0
    assert divergence["divergence_confirmation_time"] <= snapshots[-1]["date"]
    zones = [row["features"] for row in snapshots if row["features"]["zone_position"]]
    assert zones, "fixture must confirm at least one three-pen overlap"
    zone = zones[-1]
    assert zone["zone_position"] in {"above", "inside", "below"}
    assert zone["zone_distance"] >= 0
    assert zone["zone_age_bars"] >= 0
    assert zone["zone_confirmation_time"] <= snapshots[-1]["date"]


def test_wyckoff_uses_only_prior_twenty_valid_bars_and_developing_sweep_is_not_a_feature():
    rows = [bar(index + 1, 11, 9, 10) for index in range(20)]
    rows.append(bar(21, 11.5, 8, 10.5, volume=200))
    snapshots = snapshot_rows(rows)
    current = feature_at(snapshots, 20)
    assert current["wyckoff_event"] == "spring"
    assert current["wyckoff_direction"] == "BUY"
    assert current["relative_volume20"] == pytest.approx(2)
    assert current["close_location"] == pytest.approx(2.5 / 3.5)
    assert feature_at(snapshots, 19)["wyckoff_event"] == "none"

    sweep_rows = [bar(1, 11, 9), bar(2, 9, 7), bar(3, 10, 8), bar(4, 10.5, 6.5, 8)]
    ict_bars = [{"time": row["date"], **{key: row[key] for key in ("open", "high", "low", "close", "volume")},
                 "is_closed": True} for row in sweep_rows]
    *_, fractals, _ = features.derive_structure(ict_bars)
    assert features.derive_ict(ict_bars, fractals)["latest_candidate"]["mechanical_status"] == "developing"
    sweep_snapshot = features.build_structure_snapshots(pd.DataFrame(sweep_rows))
    assert all("sweep" not in name for name in features.FEATURE_NAMES)
    assert sweep_snapshot["metadata"]["confirmation_policy"]["developing_ict_sweep"] == "excluded"


def test_suspended_slots_are_not_observations_and_do_not_change_valid_bar_features():
    rows = wave_bars(32)
    suspended_date = rows[15]["date"]
    suspended = {"stock": "000001.SZ", "date": suspended_date, "open": None, "high": None,
                 "low": None, "close": None, "volume": 0.0, "status": "suspended", "is_closed": True}
    with_slot = rows[:15] + [suspended] + rows[16:]
    snapshots = snapshot_rows(with_slot)
    assert snapshots[15]["date"] == suspended_date
    unavailable = feature_at(snapshots, 15)
    assert unavailable["observation_valid"] is False
    assert unavailable["observation_status"] == "suspended"
    assert unavailable["pen_direction"] is None
    assert unavailable["fvg_direction"] is None
    without_slot = snapshot_rows(rows[:15] + rows[16:])
    assert [row for row in snapshots if row["date"] != suspended_date] == without_slot


def test_duplicate_and_invalid_bars_fail_closed():
    rows = wave_bars(25)
    duplicate = copy.deepcopy(rows)
    duplicate[4] = copy.deepcopy(duplicate[3])
    with pytest.raises(ValueError, match="唯一|duplicate"):
        features.build_structure_snapshots(pd.DataFrame(duplicate))

    partial = copy.deepcopy(rows)
    partial[3]["close"] = None
    with pytest.raises(ValueError, match="OHLC|闭合"):
        features.build_structure_snapshots(pd.DataFrame(partial))
    unclosed = copy.deepcopy(rows)
    unclosed[3]["is_closed"] = False
    with pytest.raises(ValueError, match="闭合"):
        features.build_structure_snapshots(pd.DataFrame(unclosed))
    invalid = copy.deepcopy(rows)
    invalid[3]["high"] = invalid[3]["low"] - 1
    with pytest.raises(ValueError, match="OHLC"):
        features.build_structure_snapshots(pd.DataFrame(invalid))
    negative = copy.deepcopy(rows)
    negative[3]["volume"] = -1
    with pytest.raises(ValueError, match="volume"):
        features.build_structure_snapshots(pd.DataFrame(negative))


def test_input_sha_is_sha256_of_the_documented_canonical_payload():
    rows = wave_bars(3)
    snapshot = features.build_structure_snapshots(pd.DataFrame(rows))
    canonical = features.canonical_input_payload(pd.DataFrame(rows))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    assert snapshot["metadata"]["input_sha256"] == digest

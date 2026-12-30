"""A trend expert must be able to abstain before V2 market-regime blending."""
import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import trend_policy as policy


def tape():
    days = pd.bdate_range("2026-01-01", periods=10)
    return pd.DataFrame({"date": np.repeat(days, 5), "stock": list("ABCDE") * 10,
                         "knn_rank": [.4] * 4 + [1.] + [.4, .4, .4, .4, 1.] * 4 + [.2, .4, .6, .8, 1.] * 5,
                         "multimodal_rank": [1., .8, .6, .4, .2] * 10})


def test_ties_at_limit_fifth_day_and_verified_recovery_without_lookahead():
    rows = tape()
    f = policy.combine(rows)
    assert f.iloc[15].trend_knn_weight > 0
    assert f.iloc[20:45].trend_knn_weight.eq(0).all()
    assert f.iloc[20:45].trend.equals(rows.iloc[20:45].multimodal_rank)
    assert f.iloc[45].trend_knn_weight > 0
    for cut in (5, 20, 25, 40, 45):
        prefix = policy.combine(rows.iloc[:cut])
        suffix = policy.combine(rows.iloc[cut:], history=prefix)
        pd.testing.assert_frame_equal(pd.concat([prefix, suffix]), f)
    legacy = policy.combine(rows, 'legacy')
    np.testing.assert_array_equal(legacy.trend, .68 * rows.knn_rank + .32 * rows.multimodal_rank)


def test_no_fabricated_input_on_exclusion_fallback_or_no_signal():
    rows = tape().assign(knn_method="neighbor", knn_confidence=.75)
    rows.loc[0, 'knn_method'] = 'conditional_fallback'
    rows.loc[1, 'knn_rank'] = np.nan
    rows.loc[2, ['knn_rank','multimodal_rank']] = np.nan
    rows.loc[3, 'multimodal_rank'] = np.nan
    f = policy.combine(rows)
    assert f.iloc[0].trend == 1 and f.iloc[1].trend == .8 and np.isnan(f.iloc[2].trend)
    assert f.iloc[3].trend == .4
    assert policy.combine(rows, 'off').trend.isna().all()
    assert policy.combine(rows, 'multi').trend.equals(rows.multimodal_rank)
    assert policy.combine(tape().assign(multimodal_rank=.7)).iloc[20:25].trend.isna().all()
    assert policy.combine(rows.assign(supertrend_eligible=False)).trend.isna().all()
    failed = policy.combine(rows.assign(knn_rank=np.nan, multimodal_rank=np.nan))
    assert failed.trend.isna().all()


def test_invalid_inputs_do_not_publish():
    rows = tape()
    for bad in (rows.assign(knn_rank=np.inf), rows.assign(multimodal_rank=-1), pd.concat([rows, rows])):
        with pytest.raises(ValueError):
            policy.combine(bad)
    with pytest.raises(ValueError):
        policy.combine(rows, 'unregistered')
    with pytest.raises(ValueError):
        policy.combine(rows, history=policy.combine(rows))
    with pytest.raises(ValueError):
        policy.combine(rows, knn_weight=1.1)
    with pytest.raises(ValueError):
        policy.combine(rows, 'continuous')

from my_strategy.research_workbench import rag_attribution as review


def test_contrasts_change_one_factor_and_retain_internal_mix():
    chosen = {"top_n": 8, "rag_weight_pct": 5, "knn_weight_pct": 68}
    old = {"top_n": 5, "rag_weight_pct": 0, "knn_weight_pct": 68}
    arms = review.contrasts(old, chosen)
    assert {tuple(v[k] for k in ("top_n", "rag_weight_pct", "knn_weight_pct")) for v in arms.values()} == {
        (n, w, 68) for n in (5, 8) for w in (0, 5)}
    assert chosen["rag_weight_pct"] == 5 and old["rag_weight_pct"] == 0

"""Deterministic invariants for the two-axis parameter-space speedup.

The load-bearing claims are three:
  * the CACHED scheme produces BIT-IDENTICAL trades and PnL as the NAIVE grid
    (the result-equivalence gate) -- exact equality, not approximate;
  * the speedup GROWS with the threshold cardinality T (the whole point);
  * everything is deterministic and seeded.

Run: python -m pytest tests/ -q
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from axes import (  # noqa: E402
    build_signals, simulate, wma, hma,
    naive_grid_search, cached_grid_search,
    results_identical, analytic_speedup_from_costs,
    reset_counters, get_counters,
)
import run_all  # noqa: E402

N_TEST = 12_000
IND_GRID = [(8, 48), (16, 72), (24, 96)]
THRESHOLDS = [0.02, 0.05, 0.10, 0.20]


@pytest.fixture(scope="module")
def close():
    return run_all.make_series(N_TEST)


# --------------------------------------------------------------------------- #
# indicator plumbing (the expensive axis)
# --------------------------------------------------------------------------- #
def test_wma_kernel_and_warmup(close):
    from axes import wma_kernel
    for p in (2, 8, 32):
        w = wma_kernel(p)
        assert abs(w.sum() - 1.0) < 1e-12
        assert np.all(np.diff(w) > 0)               # newest bar weighted most
    out = wma(close[:2000], 20)
    assert np.all(np.isnan(out[:19])) and np.all(np.isfinite(out[19:]))


def test_build_signals_is_threshold_free(close):
    """The expensive arrays are a function of (fast, slow) ALONE -- the whole
    licence for the cache. Two builds with the same lengths are bit-identical
    regardless of any threshold context."""
    a = build_signals(close, 16, 72)
    b = build_signals(close, 16, 72)
    for k in ("fast", "slow", "separation"):
        assert np.array_equal(a[k], b[k], equal_nan=True)


def test_build_signals_bumps_counter(close):
    reset_counters()
    build_signals(close, 8, 48)
    build_signals(close, 16, 72)
    assert get_counters()["indicator_builds"] == 2


# --------------------------------------------------------------------------- #
# the equivalence gate: cached == naive, EXACTLY
# --------------------------------------------------------------------------- #
def test_cached_equals_naive_exactly(close):
    naive = naive_grid_search(close, IND_GRID, THRESHOLDS)
    cached = cached_grid_search(close, IND_GRID, THRESHOLDS)
    ok, detail = results_identical(naive, cached)
    assert ok, detail
    assert detail["mismatches"] == 0
    assert detail["n_keys"] == len(IND_GRID) * len(THRESHOLDS)


def test_cached_equals_naive_field_by_field(close):
    """Not just the gate's own verdict: check every PnL and every trade list
    bit-for-bit, so a bug in the gate can't hide a bug in the schemes."""
    naive = naive_grid_search(close, IND_GRID, THRESHOLDS)
    cached = cached_grid_search(close, IND_GRID, THRESHOLDS)
    assert set(naive) == set(cached)
    for k in naive:
        rn, rc = naive[k], cached[k]
        assert rn["n_trades"] == rc["n_trades"]
        assert rn["entries"] == rc["entries"]
        assert rn["exits"] == rc["exits"]
        assert rn["entry_prices"] == rc["entry_prices"]
        assert rn["exit_prices"] == rc["exit_prices"]
        assert rn["pnl_pct"] == rc["pnl_pct"]        # EXACT float equality


def test_gate_catches_a_real_difference(close):
    """The gate is not vacuous: perturb one cached result and it must fail."""
    naive = naive_grid_search(close, IND_GRID, THRESHOLDS)
    cached = cached_grid_search(close, IND_GRID, THRESHOLDS)
    k = next(iter(cached))
    cached[k] = dict(cached[k])
    cached[k]["pnl_pct"] = cached[k]["pnl_pct"] + 1.0
    ok, detail = results_identical(naive, cached)
    assert not ok and detail["mismatches"] == 1


def test_naive_rebuilds_cached_builds_once(close):
    """The honest cost account: naive does I*T indicator builds, cached does
    exactly I. This is the whole difference between the two schemes."""
    I, T = len(IND_GRID), len(THRESHOLDS)
    reset_counters()
    naive_grid_search(close, IND_GRID, THRESHOLDS)
    assert get_counters()["indicator_builds"] == I * T
    assert get_counters()["threshold_passes"] == I * T
    reset_counters()
    cached_grid_search(close, IND_GRID, THRESHOLDS)
    assert get_counters()["indicator_builds"] == I
    assert get_counters()["threshold_passes"] == I * T


def test_experiment_equivalence_confirms(close):
    eq = run_all.experiment_equivalence(close, IND_GRID, THRESHOLDS)
    assert eq["equivalence_confirmed"] is True
    assert eq["naive_indicator_builds"] == len(IND_GRID) * len(THRESHOLDS)
    assert eq["cached_indicator_builds"] == len(IND_GRID)
    assert eq["indicator_build_ratio"] == pytest.approx(len(THRESHOLDS))


# --------------------------------------------------------------------------- #
# the strategy actually trades and thresholds actually matter
# --------------------------------------------------------------------------- #
def test_strategy_trades(close):
    sig = build_signals(close, 8, 48)
    res = simulate(close, sig, 0.05)
    assert res["n_trades"] > 5                       # a meaningful trade count
    assert len(res["entries"]) == res["n_trades"]


def test_threshold_changes_results(close):
    """The cheap axis is a real dimension: different thresholds give different
    trade lists over the SAME cached signals (else caching would be trivial)."""
    sig = build_signals(close, 8, 48)
    a = simulate(close, sig, 0.02)
    b = simulate(close, sig, 0.25)
    assert a["entries"] != b["entries"] or a["n_trades"] != b["n_trades"]
    # a wider margin band admits fewer or equal entries (hysteresis is wider)
    assert b["n_trades"] <= a["n_trades"] + 5        # loosely monotone-ish


def test_leak_free_execution():
    """Execution is one-bar-delayed: an entry at bar e means the signal turned
    long at e-1, so the fill price is close[e], never close[e-1]."""
    close = np.array([100.0, 100.0, 100.0, 110.0, 121.0, 110.0, 100.0, 90.0])
    # force separation so the gate goes long at bar 2, flat at bar 5
    sep = np.array([np.nan, 0.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0])
    res = simulate(close, dict(separation=sep), threshold=0.5)
    assert res["n_trades"] == 1
    assert res["entries"][0] == 3                    # signal long at 2 -> fill 3
    assert res["exits"][0] == 6                      # signal flat at 5 -> exit 6


# --------------------------------------------------------------------------- #
# speedup grows with threshold cardinality
# --------------------------------------------------------------------------- #
def test_speedup_grows_with_threshold_count(close):
    """The measured speedup at a large T must exceed that at a small T. Timings
    are noisy, so compare the endpoints of a wide sweep and allow slack."""
    per_axis = run_all.experiment_per_axis_cost(close, IND_GRID,
                                                run_all.threshold_grid(16),
                                                repeat=3)
    scaling = run_all.experiment_speedup_scaling(
        close, IND_GRID, [2, 8, 32], per_axis, repeat=2)
    rows = scaling["rows"]
    assert rows[-1]["speedup_measured"] > rows[0]["speedup_measured"]
    assert scaling["speedup_grows_with_T"] is True
    # correlation of measured speedup with T should be strongly positive
    assert scaling["corr_measured_vs_T"] > 0.7


def test_analytic_speedup_approaches_T():
    """The cost model reduces to ~T when the indicator build dominates the
    threshold pass, and stays below T otherwise -- both are asserted."""
    # indicator build 1000x the threshold pass -> speedup ~ T
    s = analytic_speedup_from_costs(64, c_ind=1e-3, c_thr=1e-6)
    assert 0.9 * 64 < s <= 64
    # equal costs -> speedup strictly less than T (some cost is unavoidable)
    s2 = analytic_speedup_from_costs(64, c_ind=1e-6, c_thr=1e-6)
    assert 1.0 < s2 < 64


def test_per_axis_indicator_dominates(close):
    """The premise: one indicator build costs meaningfully more than one
    threshold pass on this workload (else there is nothing to cache)."""
    per_axis = run_all.experiment_per_axis_cost(close, IND_GRID,
                                                run_all.threshold_grid(16),
                                                repeat=5)
    assert per_axis["cost_ratio_ind_over_thr"] > 1.0


# --------------------------------------------------------------------------- #
# determinism
# --------------------------------------------------------------------------- #
def test_series_deterministic():
    a = run_all.make_series(5_000)
    b = run_all.make_series(5_000)
    assert np.array_equal(a, b)
    c = run_all.make_series(5_000, seed=1)
    assert not np.array_equal(a, c)


def test_search_deterministic(close):
    """The search results (trades, PnL) are fully deterministic -- rerunning
    the same grid gives identical keys and identical per-key results."""
    r1 = cached_grid_search(close, IND_GRID, THRESHOLDS)
    r2 = cached_grid_search(close, IND_GRID, THRESHOLDS)
    ok, _ = results_identical(r1, r2)
    assert ok


def test_equivalence_experiment_deterministic(close):
    e1 = run_all.experiment_equivalence(close, IND_GRID, THRESHOLDS)
    e2 = run_all.experiment_equivalence(close, IND_GRID, THRESHOLDS)
    # value fields (not timings) must be identical
    for k in ("equivalence_confirmed", "total_trades", "total_pnl_pct",
              "naive_indicator_builds", "cached_indicator_builds"):
        assert e1[k] == e2[k]

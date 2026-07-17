"""The two-axis parameter-space speedup, seeded and deterministic -> results.json.

A strategy's parameters split into an EXPENSIVE axis (indicator lengths --
rebuilding an indicator is an O(n*p) pass over the whole series) and a CHEAP
axis (decision thresholds -- an O(n) pass over PRECOMPUTED signals). A naive
grid recomputes indicators for every (indicator, threshold) pair; computing
each indicator config ONCE and sweeping all thresholds against the cache drops
total cost by ~the threshold-count factor.

Four seeded experiments on a synthetic price series:

  1. per_axis_cost : measure the unit cost of one EXPENSIVE indicator build
     versus one CHEAP threshold pass, and their ratio -- the number that makes
     the whole optimization worth doing.
  2. equivalence   : run the NAIVE full grid and the CACHED scheme on the same
     (indicator x threshold) grid and ASSERT bit-identical trades and PnL for
     every pair (the result-equivalence gate). Same math, different ordering.
  3. speedup       : wall-time of naive vs cached at a fixed grid, the MEASURED
     speedup factor, and the ANALYTIC prediction (~ n_thresholds, corrected by
     the measured per-op costs). Also reports the indicator-build tally, which
     is I*T for naive and I for cached.
  4. speedup_scaling : sweep the threshold cardinality T and show the speedup
     grows ~linearly with T (holding the indicator grid fixed), the claim that
     "most of your sweep should be nearly free."

Everything is seeded and deterministic. Run: python scripts/run_all.py [--quick]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from axes import (  # noqa: E402
    build_signals, simulate,
    naive_grid_search, cached_grid_search,
    results_identical, analytic_speedup, analytic_speedup_from_costs,
    reset_counters, get_counters,
)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# Synthetic DGP: geometric random walk, minute-bar-ish volatility.
SEED = 0
PRICE0 = 30_000.0
BAR_VOL = 6e-4                     # per-bar log-return std
N_FULL = 40_000
N_QUICK = 8_000

# Indicator (expensive) grid: (fast_len, slow_len), slow > fast everywhere.
IND_GRID_FULL = [(f, s) for f in (8, 16, 24) for s in (48, 72, 96, 120)]  # 12
IND_GRID_QUICK = [(f, s) for f in (8, 16) for s in (48, 96)]              # 4

# Threshold (cheap) grid: crossover-margin thresholds in percent of price.
def threshold_grid(m):
    """m evenly spaced margin thresholds in [0.02, 0.30] percent."""
    return np.linspace(0.02, 0.30, m)


T_FULL = 64
T_QUICK = 16

# Threshold-cardinality sweep for the scaling experiment.
T_SWEEP_FULL = [4, 8, 16, 32, 64, 128]
T_SWEEP_QUICK = [2, 4, 8, 16]


def make_series(n, price0=PRICE0, vol=BAR_VOL, seed=SEED, drift=0.0):
    """Seeded synthetic close series: geometric (log) random walk around
    price0. close[t] = price0 * exp(cumsum(eps)), eps ~ N(drift, vol)."""
    rng = np.random.default_rng(seed)
    steps = rng.normal(drift, vol, size=n)
    return price0 * np.exp(np.cumsum(steps))


def _timeit(fn, repeat=3):
    """Best-of-`repeat` wall time of a zero-arg callable, in seconds. Best-of
    is the standard defense against scheduler noise; the ratio of two best-of
    times is a stable speedup estimate."""
    best = float("inf")
    out = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        dt = time.perf_counter() - t0
        best = min(best, dt)
    return best, out


# --------------------------------------------------------------------------- #
# 1. Per-axis unit cost: one indicator build vs one threshold pass
# --------------------------------------------------------------------------- #
def experiment_per_axis_cost(close, ind_grid, thresholds, repeat=5):
    """Time a single EXPENSIVE indicator build and a single CHEAP threshold
    pass in isolation (warm-up run discarded), and report the ratio. The
    ratio is what licenses the caching: it is how many threshold passes fit in
    the time of one indicator rebuild."""
    fast_len, slow_len = ind_grid[0]
    thr = float(thresholds[len(thresholds) // 2])

    # warm-up (fill caches, page code) then time build
    _ = build_signals(close, fast_len, slow_len)
    c_ind, signals = _timeit(
        lambda: build_signals(close, fast_len, slow_len), repeat)

    # Time the threshold pass averaged over several representative thresholds
    # across the grid (its cost has a small trade-count-dependent term from
    # booking fills, so a single point is a biased estimate of the per-op cost
    # that governs the full-grid speedup). Best-of-repeat per threshold, mean
    # across thresholds.
    probe_thr = [float(t) for t in
                 np.quantile(np.asarray(thresholds, dtype=float),
                             [0.1, 0.3, 0.5, 0.7, 0.9])]
    thr_costs = []
    for pt in probe_thr:
        _ = simulate(close, signals, pt)                  # warm-up
        c, _ = _timeit(lambda p=pt: simulate(close, signals, p), repeat)
        thr_costs.append(c)
    c_thr = float(np.mean(thr_costs))

    return dict(
        n=int(close.shape[0]),
        example_indicator_config=[int(fast_len), int(slow_len)],
        probe_thresholds=probe_thr,
        cost_indicator_build_s=float(c_ind),
        cost_threshold_pass_s=float(c_thr),
        cost_threshold_pass_per_probe_s=[float(c) for c in thr_costs],
        # how many cheap passes cost as much as one expensive build:
        cost_ratio_ind_over_thr=float(c_ind / max(c_thr, 1e-12)),
        repeat=int(repeat),
    )


# --------------------------------------------------------------------------- #
# 2. Equivalence gate: cached == naive, EXACTLY
# --------------------------------------------------------------------------- #
def experiment_equivalence(close, ind_grid, thresholds):
    """Run the naive full grid and the cached scheme on the same grid and
    verify bit-identical results for every (indicator, threshold) pair. Also
    records the indicator-build tally each scheme performed (the honest cost
    account): naive = I*T builds, cached = I builds."""
    thr = [float(t) for t in thresholds]
    I = len(ind_grid)
    T = len(thr)

    reset_counters()
    naive = naive_grid_search(close, ind_grid, thr)
    naive_counts = get_counters()

    reset_counters()
    cached = cached_grid_search(close, ind_grid, thr)
    cached_counts = get_counters()

    ok, detail = results_identical(naive, cached)

    # a few concrete numbers so the JSON is checkable, not just a boolean
    total_trades = int(sum(r["n_trades"] for r in cached.values()))
    total_pnl = float(sum(r["pnl_pct"] for r in cached.values()))
    return dict(
        n_indicator_configs=int(I),
        n_thresholds=int(T),
        n_pairs=int(I * T),
        equivalence_confirmed=bool(ok),
        equivalence_detail=detail,
        naive_indicator_builds=int(naive_counts["indicator_builds"]),
        cached_indicator_builds=int(cached_counts["indicator_builds"]),
        naive_threshold_passes=int(naive_counts["threshold_passes"]),
        cached_threshold_passes=int(cached_counts["threshold_passes"]),
        indicator_build_ratio=float(naive_counts["indicator_builds"]
                                    / max(1, cached_counts["indicator_builds"])),
        total_trades=total_trades,
        total_pnl_pct=total_pnl,
    )


# --------------------------------------------------------------------------- #
# 3. Speedup: measured wall-time vs analytic model
# --------------------------------------------------------------------------- #
def experiment_speedup(close, ind_grid, thresholds, per_axis, repeat=3):
    """Wall-time of naive vs cached on one grid; measured speedup and the
    analytic prediction. The analytic model uses the per-axis measured unit
    costs: speedup = T*(c_ind + c_thr) / (c_ind + T*c_thr), which -> T as the
    indicator cost dominates."""
    thr = [float(t) for t in thresholds]
    I = len(ind_grid)
    T = len(thr)

    t_naive, _ = _timeit(
        lambda: naive_grid_search(close, ind_grid, thr), repeat)
    t_cached, _ = _timeit(
        lambda: cached_grid_search(close, ind_grid, thr), repeat)

    measured = float(t_naive / max(t_cached, 1e-12))
    c_ind = per_axis["cost_indicator_build_s"]
    c_thr = per_axis["cost_threshold_pass_s"]
    analytic_ideal = analytic_speedup(I, T)                    # ~ T
    analytic_cost = analytic_speedup_from_costs(T, c_ind, c_thr)
    return dict(
        n_indicator_configs=int(I),
        n_thresholds=int(T),
        n_pairs=int(I * T),
        wall_naive_s=float(t_naive),
        wall_cached_s=float(t_cached),
        speedup_measured=measured,
        speedup_analytic_ideal_T=float(analytic_ideal),
        speedup_analytic_from_costs=float(analytic_cost),
        # how close the measured speedup is to the cost-model prediction
        measured_over_analytic_cost=float(
            measured / max(analytic_cost, 1e-12)),
        measured_over_ideal_T=float(measured / max(analytic_ideal, 1e-12)),
        repeat=int(repeat),
    )


# --------------------------------------------------------------------------- #
# 4. Speedup scaling: speedup grows ~linearly with threshold cardinality
# --------------------------------------------------------------------------- #
def experiment_speedup_scaling(close, ind_grid, t_sweep, per_axis, repeat=3):
    """Sweep the threshold cardinality T (indicator grid held fixed) and show
    the speedup scales with T. Reports, per T, the measured and analytic
    speedup and the naive/cached wall times, plus the empirical slope of
    measured-speedup vs T (should be positive and O(1))."""
    c_ind = per_axis["cost_indicator_build_s"]
    c_thr = per_axis["cost_threshold_pass_s"]
    rows = []
    for T in t_sweep:
        thr = [float(t) for t in threshold_grid(T)]
        t_naive, _ = _timeit(
            lambda th=thr: naive_grid_search(close, ind_grid, th), repeat)
        t_cached, _ = _timeit(
            lambda th=thr: cached_grid_search(close, ind_grid, th), repeat)
        measured = float(t_naive / max(t_cached, 1e-12))
        rows.append(dict(
            n_thresholds=int(T),
            wall_naive_s=float(t_naive),
            wall_cached_s=float(t_cached),
            speedup_measured=measured,
            speedup_analytic_ideal_T=float(T),
            speedup_analytic_from_costs=float(
                analytic_speedup_from_costs(T, c_ind, c_thr)),
        ))
    Ts = np.array([r["n_thresholds"] for r in rows], dtype=np.float64)
    sp = np.array([r["speedup_measured"] for r in rows], dtype=np.float64)
    slope = float(np.polyfit(Ts, sp, 1)[0]) if len(rows) > 1 else 0.0
    return dict(
        t_sweep=[int(t) for t in t_sweep],
        rows=rows,
        speedup_grows_with_T=bool(rows[-1]["speedup_measured"]
                                  > rows[0]["speedup_measured"]),
        measured_speedup_slope_vs_T=slope,
        # correlation of measured speedup with T (linearity check)
        corr_measured_vs_T=float(np.corrcoef(Ts, sp)[0, 1])
        if len(rows) > 1 else 1.0,
    )


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    if args.quick:
        cfg = dict(n=N_QUICK, ind_grid=IND_GRID_QUICK, T=T_QUICK,
                   t_sweep=T_SWEEP_QUICK, repeat=2)
    else:
        cfg = dict(n=N_FULL, ind_grid=IND_GRID_FULL, T=T_FULL,
                   t_sweep=T_SWEEP_FULL, repeat=3)

    close = make_series(cfg["n"])
    thresholds = threshold_grid(cfg["T"])

    print("[1/4] per-axis unit cost: indicator build vs threshold pass ...",
          flush=True)
    per_axis = experiment_per_axis_cost(close, cfg["ind_grid"], thresholds,
                                        repeat=max(3, cfg["repeat"]))

    print("[2/4] equivalence gate: cached == naive over %d pairs ..."
          % (len(cfg["ind_grid"]) * cfg["T"]), flush=True)
    equiv = experiment_equivalence(close, cfg["ind_grid"], thresholds)

    print("[3/4] speedup: naive vs cached wall-time vs analytic model ...",
          flush=True)
    speed = experiment_speedup(close, cfg["ind_grid"], thresholds, per_axis,
                               repeat=cfg["repeat"])

    print("[4/4] speedup scaling with threshold cardinality T ...", flush=True)
    scaling = experiment_speedup_scaling(close, cfg["ind_grid"], cfg["t_sweep"],
                                         per_axis, repeat=cfg["repeat"])

    results = dict(
        meta=dict(
            seed=SEED, quick=bool(args.quick),
            python=sys.version.split()[0], numpy=np.__version__,
            dgp=dict(kind="geometric_random_walk", price0=PRICE0,
                     bar_vol=BAR_VOL, drift=0.0, n=cfg["n"],
                     rng="numpy default_rng(seed)"),
            strategy=dict(
                kind="MA-cross long/flat with separation-margin threshold",
                expensive_axis="indicator lengths (fast_len, slow_len)",
                cheap_axis="crossover-margin threshold (percent of price)",
                indicator_grid=[[int(f), int(s)] for f, s in cfg["ind_grid"]],
                threshold_range_pct=[0.02, 0.30],
                execution="one-bar-delayed at close (leak-free)"),
            note=("Wall-clock times are pure-numpy CPU measurements and will "
                  "vary by machine; the equivalence gate and the ~T scaling of "
                  "the speedup are machine-invariant. Naive and cached run the "
                  "SAME arithmetic, so results are bit-identical by "
                  "construction -- the only difference is refusing to recompute "
                  "a threshold-invariant indicator."),
            config=dict(n=cfg["n"], n_indicator_configs=len(cfg["ind_grid"]),
                        T=cfg["T"], t_sweep=cfg["t_sweep"],
                        repeat=cfg["repeat"]),
        ),
        per_axis_cost=per_axis,
        equivalence=equiv,
        speedup=speed,
        speedup_scaling=scaling,
    )

    out = os.path.join(ROOT, "results",
                       "results_quick.json" if args.quick else "results.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print("wrote", out)

    # headline
    print("\n=== headline ===")
    print(f"per-axis cost: indicator build {per_axis['cost_indicator_build_s']*1e3:.3f} ms"
          f" | threshold pass {per_axis['cost_threshold_pass_s']*1e3:.3f} ms"
          f" | ratio {per_axis['cost_ratio_ind_over_thr']:.1f}x")
    print(f"equivalence  : confirmed={equiv['equivalence_confirmed']} over "
          f"{equiv['n_pairs']} pairs; indicator builds naive={equiv['naive_indicator_builds']}"
          f" cached={equiv['cached_indicator_builds']} "
          f"(ratio {equiv['indicator_build_ratio']:.0f}x)")
    print(f"speedup      : measured {speed['speedup_measured']:.1f}x | "
          f"analytic(costs) {speed['speedup_analytic_from_costs']:.1f}x | "
          f"ideal T={speed['n_thresholds']} | "
          f"measured/analytic {speed['measured_over_analytic_cost']:.2f}")
    print("scaling      : " + " ".join(
        "T=%d:%.1fx" % (r["n_thresholds"], r["speedup_measured"])
        for r in scaling["rows"]))
    print(f"             slope {scaling['measured_speedup_slope_vs_T']:.3f} "
          f"corr {scaling['corr_measured_vs_T']:.4f}")


if __name__ == "__main__":
    main()

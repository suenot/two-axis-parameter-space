"""The two-axis parameter space: an expensive indicator axis and a cheap
threshold axis, with the caching/ordering speedup and a result-equivalence gate.

A strategy's parameters split by WHAT re-evaluating them forces you to recompute:

  * The EXPENSIVE axis -- indicator parameters (moving-average lengths). Change
    one and you must rebuild the indicator across the whole price series: an
    O(n) (here O(n*p) via the windowed sum) pass PER indicator config. The
    thresholds appear nowhere in the indicator's definition, so the indicator
    arrays are a function of the indicator parameters ALONE.

  * The CHEAP axis -- decision thresholds (the crossover margin / entry
    threshold). Change one and no indicator moves; you re-run a single O(n)
    pass over the PRECOMPUTED signal arrays, applying the gate and booking
    fills. No indicator work happens inside this loop.

Because build_indicators does not read the threshold, evaluation factorizes:

    signals = build_indicators(indicator_params)   # EXPENSIVE, threshold-free
    score   = simulate(signals, threshold)         # CHEAP, reuses signals

The NAIVE full grid rebuilds indicators for every (indicator, threshold) pair.
The CACHED scheme builds each distinct indicator config ONCE and sweeps every
threshold against the cached signals. With T thresholds per indicator config
the naive scheme does T indicator builds where the cached scheme does 1, so the
analytic speedup is ~ T (the threshold cardinality) -- confirmed here to
produce BIT-IDENTICAL trades and PnL as the naive grid (the equivalence gate).

Everything is pure numpy and deterministic. The strategy is an MA-cross
long/flat rule: an HMA-like fast MA vs a slower MA, entered only when their
signed separation (in percent of price) exceeds a margin threshold.
"""
import math

import numpy as np

# --------------------------------------------------------------------------- #
# indicator axis: moving averages (the EXPENSIVE axis)
# --------------------------------------------------------------------------- #
# We count "indicator work" explicitly so the cost model is measured, not
# assumed: a module-level counter is bumped once per full-series indicator
# build. Both the naive and cached schemes call the SAME builder, so the
# counter is an honest apples-to-apples tally of expensive passes.
_BUILD_COUNTER = {"indicator_builds": 0, "threshold_passes": 0}


def reset_counters():
    _BUILD_COUNTER["indicator_builds"] = 0
    _BUILD_COUNTER["threshold_passes"] = 0


def get_counters():
    return dict(_BUILD_COUNTER)


def wma_kernel(p, dtype=np.float64):
    """Linear WMA kernel [1, 2, ..., p] pre-normalized to sum to 1."""
    w = np.arange(1, p + 1, dtype=dtype)
    return w / dtype(p * (p + 1) / 2.0)


def _nan_prefix(values, n, p):
    out = np.full(n, np.nan, dtype=values.dtype)
    out[p - 1:] = values
    return out


def wma(x, p):
    """float64 direct windowed linear WMA: out[t] = sum_k w[k] x[t-p+1+k].
    An O(n*p) pass over the whole series -- the unit of EXPENSIVE work. NaN
    over the first p-1 warm-up bars so all lengths stay bar-aligned."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    w = wma_kernel(p)
    m = n - p + 1
    acc = np.zeros(m, dtype=np.float64)
    for k in range(p):
        acc += w[k] * x[k:k + m]
    return _nan_prefix(acc, n, p)


def hma(x, p):
    """Hull-like MA: HMA(x, p) = WMA(2 WMA(x, p/2) - WMA(x, p), sqrt(p)).
    Threshold-free by construction: depends only on the length p and prices."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    half = max(1, p // 2)
    sq = max(1, int(round(math.sqrt(p))))
    diff = 2.0 * wma(x, half) - wma(x, p)
    start = p - 1
    tail = wma(diff[start:], sq)
    out = np.full(n, np.nan, dtype=np.float64)
    out[start:] = tail
    return out


def build_signals(close, fast_len, slow_len):
    """Build the EXPENSIVE, threshold-free signal arrays for one indicator
    config (fast_len, slow_len). Returns aligned arrays over the base index:

        fast       : HMA(close, fast_len)
        slow       : HMA(close, slow_len)
        separation : (fast - slow) / close * 100   (signed, percent)

    The separation is the quantity a threshold is later compared AGAINST; the
    threshold itself never enters this function. Bumps the indicator-build
    counter once (this is the O(n*p) pass we are trying not to repeat)."""
    close = np.asarray(close, dtype=np.float64)
    _BUILD_COUNTER["indicator_builds"] += 1
    fast = hma(close, fast_len)
    slow = hma(close, slow_len)
    with np.errstate(invalid="ignore"):
        separation = (fast - slow) / close * 100.0
    return dict(fast=fast, slow=slow, separation=separation)


# --------------------------------------------------------------------------- #
# threshold axis: the decision rule over PRECOMPUTED signals (the CHEAP axis)
# --------------------------------------------------------------------------- #
def simulate(close, signals, threshold):
    """The CHEAP O(n) pass: given precomputed signal arrays and one margin
    THRESHOLD, walk the bars, apply the gate, book leak-free fills, and return
    a deterministic result.

    Rule (long/flat): hold long while separation > +threshold, exit to flat
    once separation < -threshold (a symmetric hysteresis band of half-width
    `threshold`); flat over any NaN warm-up bar. Execution is one-bar-delayed
    at the close: the position held over bar t's return is the signal at t-1.

    Returns dict(n_trades, pnl_pct, entries, exits, entry_prices, exit_prices).
    NO indicator is rebuilt here -- it reads `separation` straight from the
    cache. Bumps the threshold-pass counter once."""
    _BUILD_COUNTER["threshold_passes"] += 1
    close = np.asarray(close, dtype=np.float64)
    sep = np.asarray(signals["separation"], dtype=np.float64)
    n = close.shape[0]

    # Build the 0/1 target position via a VECTORIZED hysteresis: enter when
    # sep > +thr, exit when sep < -thr, hold otherwise. The held position is a
    # forward-fill of the last non-hold event (+1 enter -> long, -1 exit ->
    # flat), which is a prefix-max over event indices -- pure numpy, O(n), no
    # Python bar loop. This is what makes the cheap axis genuinely cheap.
    finite = np.isfinite(sep)
    enter = finite & (sep > threshold)
    exit_ = finite & (sep < -threshold)
    # event value: +1 at an enter bar, 0 at an exit bar, -1 (=no event) else.
    event = np.where(enter, 1, np.where(exit_, 0, -1)).astype(np.int8)
    idx = np.arange(n)
    # index of the most recent event bar at or before each bar (0 if none yet)
    last_event_idx = np.maximum.accumulate(np.where(event >= 0, idx, 0))
    have_event = np.maximum.accumulate((event >= 0).astype(np.int8))
    pos = np.where(have_event == 1, event[last_event_idx], 0).astype(np.int8)

    # position held over bar t's return is the signal at t-1 (leak-free)
    held = np.zeros(n, dtype=np.int8)
    held[1:] = pos[:-1]
    change = np.diff(held.astype(np.int16))
    entries = (np.flatnonzero(change == 1) + 1).tolist()
    exits = (np.flatnonzero(change == -1) + 1).tolist()

    entry_prices, exit_prices = [], []
    total = 0.0
    for i, e in enumerate(entries):
        xit = int(exits[i]) if i < len(exits) else n - 1
        ep, xp = float(close[e]), float(close[xit])
        entry_prices.append(ep)
        exit_prices.append(xp)
        total += (xp / ep - 1.0) * 100.0
    # exits aligned to entries (an open trade closes at the last bar)
    exits_aligned = list(exits) + ([n - 1] if len(entries) > len(exits) else [])
    return dict(
        n_trades=len(entries),
        pnl_pct=float(total),
        entries=[int(e) for e in entries],
        exits=[int(x) for x in exits_aligned[:len(entries)]],
        entry_prices=entry_prices,
        exit_prices=exit_prices,
    )


# --------------------------------------------------------------------------- #
# the two search schemes over an (indicator grid x threshold grid)
# --------------------------------------------------------------------------- #
def naive_grid_search(close, indicator_grid, thresholds):
    """NAIVE full grid: for EVERY (indicator config, threshold) pair, rebuild
    the indicators from scratch and then simulate. This is the single-loop
    design that recomputes threshold-invariant indicators over and over.

    Returns a dict keyed by (fast, slow, threshold) -> simulate() result, in a
    canonical order, plus the count of indicator builds it performed (= number
    of pairs, since it rebuilds every time)."""
    results = {}
    for (fast_len, slow_len) in indicator_grid:
        for thr in thresholds:
            signals = build_signals(close, fast_len, slow_len)   # REBUILT
            res = simulate(close, signals, thr)
            results[(fast_len, slow_len, float(thr))] = res
    return results


def cached_grid_search(close, indicator_grid, thresholds):
    """CACHED scheme: build each distinct indicator config ONCE (outer,
    expensive loop) and sweep EVERY threshold against the cached signals
    (inner, cheap loop). Same (fast, slow, threshold) keys and same results as
    the naive grid -- the ONLY difference is refusing to recompute an
    invariant. Indicator builds == number of distinct indicator configs."""
    results = {}
    for (fast_len, slow_len) in indicator_grid:
        signals = build_signals(close, fast_len, slow_len)       # BUILT ONCE
        for thr in thresholds:
            res = simulate(close, signals, thr)                  # cache hit
            results[(fast_len, slow_len, float(thr))] = res
    return results


# --------------------------------------------------------------------------- #
# equivalence gate + cost model
# --------------------------------------------------------------------------- #
def results_identical(a, b):
    """Bit-exact equivalence gate over two search-result dicts. Same keys, and
    for every key identical n_trades, entries, exits, prices, and PnL (exact
    float equality -- both schemes run the same arithmetic, so any difference
    is a bug, not rounding). Returns (ok, detail)."""
    if set(a.keys()) != set(b.keys()):
        return False, dict(reason="key_set_mismatch",
                           only_a=len(set(a) - set(b)),
                           only_b=len(set(b) - set(a)))
    mismatches = 0
    first_bad = None
    for k in a:
        ra, rb = a[k], b[k]
        same = (ra["n_trades"] == rb["n_trades"]
                and ra["entries"] == rb["entries"]
                and ra["exits"] == rb["exits"]
                and ra["entry_prices"] == rb["entry_prices"]
                and ra["exit_prices"] == rb["exit_prices"]
                and ra["pnl_pct"] == rb["pnl_pct"])
        if not same:
            mismatches += 1
            if first_bad is None:
                first_bad = str(k)
    ok = mismatches == 0
    return ok, dict(reason="ok" if ok else "value_mismatch",
                   n_keys=len(a), mismatches=mismatches, first_bad=first_bad)


def analytic_speedup(n_indicator_configs, n_thresholds):
    """The cost-model prediction. Let I = distinct indicator configs, T =
    thresholds, C_ind = cost of one indicator build, C_thr = cost of one
    threshold pass. Both schemes do I*T threshold passes; they differ only in
    indicator builds: naive does I*T, cached does I.

        cost_naive  = I*T*C_ind + I*T*C_thr
        cost_cached = I  *C_ind + I*T*C_thr

    speedup = cost_naive / cost_cached
            = (T*C_ind + T*C_thr) / (C_ind + T*C_thr)
            = T * (C_ind + C_thr) / (C_ind + T*C_thr).

    When C_ind >> C_thr (indicators dominate, the whole premise) this -> T,
    the threshold cardinality. Returned as the ideal-limit T and the
    ratio-corrected prediction requires the measured per-op costs (see
    analytic_speedup_from_costs)."""
    return float(n_thresholds)


def analytic_speedup_from_costs(n_thresholds, c_ind, c_thr):
    """Cost-model speedup using the MEASURED per-op costs c_ind (one indicator
    build) and c_thr (one threshold pass). speedup = T*(c_ind + c_thr) /
    (c_ind + T*c_thr). Reduces to ~T as c_ind/c_thr -> infinity."""
    T = float(n_thresholds)
    return float(T * (c_ind + c_thr) / (c_ind + T * c_thr))

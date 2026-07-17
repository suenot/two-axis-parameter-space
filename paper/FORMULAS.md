# Formula spec: the two-axis parameter space, its cost model, and the equivalence gate

Notation: `x_t` price (close) at bar `t`; `p` window length; `n` series length;
`WMA` the linearly weighted moving average, `HMA` its Hull-like composition.
`I` = number of distinct indicator configs (expensive axis), `T` = number of
thresholds (cheap axis), `c_ind` = wall-time of one indicator build, `c_thr` =
wall-time of one threshold pass. Every equation below maps to a field in
`results/results.json`, produced by `scripts/run_all.py` (methods in
`scripts/axes.py`).

**Honesty note.** Wall-clock times (`c_ind`, `c_thr`, all `wall_*_s`, and the
measured speedups) are pure-NumPy CPU measurements and vary by machine. The
equivalence gate and the indicator-build counts (`768` vs `12`) are
machine-invariant; the `~T` scaling of the speedup is machine-invariant in
shape. The blog's `~1600x` cost ratio is a heavier multi-timeframe workload and
is NOT reproduced here — this workload's ratio is `~4x`
(`per_axis_cost.cost_ratio_ind_over_thr`), which caps the realized speedup.

---

## 1. The linearly weighted moving average (WMA) — the expensive-axis primitive

**Source:** standard linear-kernel WMA (the building block of the Hull MA).

```
WMA_t = ( sum_{k=1..p} k * x_{t-p+1+k-1} ) / ( p (p+1) / 2 )
```

Equivalently a windowed convolution with the pre-normalized kernel
`w_k = k / (p(p+1)/2)`, `sum_k w_k = 1`; an O(n*p) pass over the whole series
(the unit of EXPENSIVE work). Defined for `t >= p-1`; the first `p-1` bars are a
NaN warm-up so all lengths stay bar-aligned.

Map: `scripts/axes.py::wma`, `wma_kernel`, `_nan_prefix`.

## 2. Hull-like moving average and the signal build (the expensive axis)

**Source:** Hull-style lag-reduced composition of WMAs.

```
HMA(x, p) = WMA( 2*WMA(x, p/2) - WMA(x, p), round(sqrt(p)) )
```

For one indicator config `(fast_len, slow_len)` the expensive, threshold-free
build produces three aligned arrays:

```
fast       = HMA(close, fast_len)
slow       = HMA(close, slow_len)
separation = (fast - slow) / close * 100          (signed, percent of price)
```

The threshold never enters this function: `separation` is a function of
`(fast_len, slow_len)` and prices ALONE. This is the invariance that licenses the
cache. Each call bumps the indicator-build counter once.

Map: `scripts/axes.py::hma`, `build_signals`. The indicator grid is
`meta.strategy.indicator_grid` (I = `meta.config.n_indicator_configs` = 12).

## 3. The threshold pass (the cheap axis)

**Source:** a long/flat hysteresis rule over the precomputed `separation`.

```
enter long  when separation >  +threshold
exit to flat when separation <  -threshold        (symmetric band, half-width = threshold)
execution: position held over bar t's return is the signal at t-1  (one-bar-delayed, leak-free)
```

An O(n) pass over the cached signals; NO indicator is rebuilt. Each call bumps
the threshold-pass counter once. The threshold grid is `T` margins evenly spaced
in `[0.02, 0.30]` percent (`meta.strategy.threshold_range_pct`).

Map: `scripts/axes.py::simulate` (returns n_trades, pnl_pct, entries, exits,
prices).

## 4. The two search schemes and the build account

**Source:** naive full grid vs cached scheme over the same `I x T` grid.

```
naive : for each (indicator, threshold) pair -> REBUILD signals, simulate   => I*T builds, I*T passes
cached: for each indicator -> BUILD ONCE, then sweep every threshold        => I   builds, I*T passes
```

Map: `scripts/axes.py::naive_grid_search`, `cached_grid_search`. Counts in
`equivalence`:
```
naive_indicator_builds  = 768   (= I*T = 12*64)   -> equivalence.naive_indicator_builds
cached_indicator_builds = 12    (= I)             -> equivalence.cached_indicator_builds
naive_threshold_passes  = 768   (= I*T)           -> equivalence.naive_threshold_passes
cached_threshold_passes = 768   (= I*T)           -> equivalence.cached_threshold_passes
indicator_build_ratio   = 64.0  (= naive/cached = T)  -> equivalence.indicator_build_ratio
```

## 5. The equivalence gate

**Source:** bit-exact result equality between the two schemes.

```
gate(a, b) passes iff  keys(a) == keys(b)  AND for every key:
    a.n_trades == b.n_trades  AND  a.entries == b.entries  AND  a.exits == b.exits
    AND a.entry_prices == b.entry_prices  AND  a.exit_prices == b.exit_prices
    AND a.pnl_pct == b.pnl_pct            (EXACT float equality)
```

Both schemes run the same arithmetic, so any difference is a bug, not rounding.

Map: `scripts/axes.py::results_identical`; verdict in `equivalence`:
```
n_pairs                = 768    -> equivalence.n_pairs
equivalence_confirmed  = true   -> equivalence.equivalence_confirmed
mismatches             = 0      -> equivalence.equivalence_detail.mismatches
total_trades           = 334996 -> equivalence.total_trades   (identical under both schemes)
total_pnl_pct          = 5894.876 -> equivalence.total_pnl_pct
```

## 6. Per-axis unit cost

**Source:** isolated best-of-repeat timing of one build and one pass.

```
c_ind = time( build_signals )                      -> per_axis_cost.cost_indicator_build_s  = 2.361 ms
c_thr = mean over probe thresholds of time(simulate) -> per_axis_cost.cost_threshold_pass_s  = 0.602 ms
cost_ratio = c_ind / c_thr                          -> per_axis_cost.cost_ratio_ind_over_thr = 3.924
```

`cost_ratio > 1` is the premise (an indicator build is more expensive than a
threshold pass); its magnitude caps the realized speedup below the ideal T.

Map: `scripts/run_all.py::experiment_per_axis_cost`.

## 7. The cost model and the speedup identity

**Source:** counting builds and passes in each scheme (Section 4).

```
cost_naive  = I*T*c_ind + I*T*c_thr
cost_cached = I  *c_ind + I*T*c_thr

speedup = cost_naive / cost_cached
        = (T*c_ind + T*c_thr) / (c_ind + T*c_thr)
        = T * (c_ind + c_thr) / (c_ind + T*c_thr)

  -> T                as c_ind/c_thr -> infinity   (indicator dominates: ideal ceiling)
  -> 2T/(1+T) < 2     when c_ind = c_thr           (nothing worth caching)
```

Map: `scripts/axes.py::analytic_speedup` (ideal T) and
`analytic_speedup_from_costs` (the identity at measured costs). Values in
`speedup`:
```
speedup_measured             = 6.482  -> speedup.speedup_measured           (wall_naive_s/wall_cached_s)
speedup_analytic_from_costs  = 4.640  -> speedup.speedup_analytic_from_costs (identity at measured c_ind,c_thr)
speedup_analytic_ideal_T     = 64     -> speedup.speedup_analytic_ideal_T    (= T)
wall_naive_s                 = 3.118  -> speedup.wall_naive_s
wall_cached_s                = 0.481  -> speedup.wall_cached_s
measured_over_analytic_cost  = 1.397  -> speedup.measured_over_analytic_cost
measured_over_ideal_T        = 0.101  -> speedup.measured_over_ideal_T
```

## 8. Scaling with threshold cardinality T

**Source:** sweep T with the indicator grid fixed; the redundant-build fraction
grows with T, so the speedup grows toward the ceiling T.

```
per T:  measured = wall_naive(T) / wall_cached(T)
        analytic = T*(c_ind+c_thr)/(c_ind+T*c_thr)      (monotone increasing in T)
```

Map: `scripts/run_all.py::experiment_speedup_scaling`. Rows in
`speedup_scaling.rows` (T in `[4,8,16,32,64,128]`); measured speedup rises from
`2.821` (T=4) to `6.448` (T=128):
```
speedup_grows_with_T        = true   -> speedup_scaling.speedup_grows_with_T
measured_speedup_slope_vs_T = 0.0214 -> speedup_scaling.measured_speedup_slope_vs_T
corr_measured_vs_T          = 0.775  -> speedup_scaling.corr_measured_vs_T
```

---

## Verification notes

- Sections 4-5 (build counts, the equivalence gate) are exact integer/bit-exact
  facts, independent of any machine. Sections 6-8 (wall times, cost ratio,
  measured speedups) are timing measurements that vary by machine; the paper
  quotes them for concreteness and states their machine-dependence explicitly.
- The speedup identity (Section 7) is checked internally by
  `scripts/check_paper_numbers.py` against `speedup.speedup_analytic_from_costs`,
  and the build identity `naive = I*T`, `cached = I`, `ratio = T` is likewise
  re-derived and checked.
- All numeric results are produced by `scripts/run_all.py` from seed 0 and are
  the only source of numbers in `paper/main.tex`.

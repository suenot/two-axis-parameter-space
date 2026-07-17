# The Two-Axis Parameter Space: Caching the Expensive Axis at Exact Result-Equivalence

A reproducible, controlled study of a **structural speedup in trading-strategy
parameter search**. A strategy's parameters split into an **expensive indicator
axis** (moving-average lengths — change one and you rebuild the indicator across
the whole price series, an `O(n*p)` pass) and a **cheap threshold axis** (a
decision margin — change one and no indicator moves, just an `O(n)` pass over the
precomputed signals). Because the indicator builder never reads the threshold,
evaluation factorizes: the naive full grid rebuilds indicators for every
`(indicator, threshold)` pair, recomputing a threshold-invariant quantity `T`
times over. **Caching each indicator config once and sweeping every threshold
against the cache removes exactly those redundant builds** — at a speedup that
tends to the threshold cardinality `T` as the indicator cost dominates. The
reorder is protected by a **bit-exact equivalence gate**: the cached scheme must
produce the identical trades and PnL as the naive grid on every pair.

Accompanies the [marketmaker.cc](https://marketmaker.cc) blog post
`two-axis-parameter-space`. Suggested arXiv category: primary **cs.PF**,
cross-list **q-fin.CP**.

> **Honesty note (from `results/results.json` `meta.note`).** Wall-clock times
> are pure-NumPy CPU measurements and *will vary by machine*. What is
> machine-invariant is the **equivalence gate** (naive and cached run the same
> arithmetic, so results are bit-identical by construction) and the **`~T`
> scaling** of the speedup (a pure build-count fact). The realizable wall-clock
> speedup is **capped by the build/threshold cost ratio**, which is only
> **`~3.92x`** on this deliberately light single-timeframe workload — so a
> 64-threshold sweep buys `6.5x`, not `64x`. The blog's `~1600x` cost ratio is a
> heavier multi-timeframe engine and is **not reproduced or claimed here**.

## Headline (from `results/results.json`, seeded, deterministic)

Synthetic close series: geometric random walk, `price0 = 30,000`, per-bar
log-return std `6e-4`, `n = 40,000` bars, `numpy default_rng(0)`. Indicator grid
`I = 12` configs (`fast ∈ {8,16,24}`, `slow ∈ {48,72,96,120}`); threshold grid
`T = 64` margins evenly spaced in `[0.02, 0.30]` percent → `768` pairs.

**1. Per-axis unit cost.** One expensive indicator build is worth just under four
cheap threshold passes on this workload. This ratio is the whole story of why the
realized speedup lands where it does:

| quantity | value |
|---|---|
| cost of one indicator build `c_ind` | `2.361 ms` |
| cost of one threshold pass `c_thr` | `0.602 ms` |
| **cost ratio** `c_ind / c_thr` | **`3.92`** |

**2. The equivalence gate + the build account.** Over all `768` pairs the cached
scheme is bit-identical to the naive grid (zero mismatches), while doing `T = 64x`
fewer indicator builds. Both do the same `768` threshold passes:

| quantity | naive grid | cached scheme |
|---|---|---|
| indicator builds | `768` | `12` |
| threshold passes | `768` | `768` |
| indicator-build ratio (naive/cached) | `64.0` | |
| mismatches (bit-exact, over 768 pairs) | `0` | |
| equivalence confirmed | yes | |

The cached scheme reproduces a combined `334,996` trades and `5894.88` total PnL
percentage points **identically** — the speedup is a pure ordering change that
moves no trade.

**3. Measured vs analytic speedup.** Same `768`-pair grid. The measured
wall-clock speedup brackets the cost-model prediction and sits an order of
magnitude below the ideal ceiling `T`, exactly because the cost ratio is only
`3.92`:

| quantity | value |
|---|---|
| naive grid wall time | `3.118 s` |
| cached scheme wall time | `0.481 s` |
| **measured speedup** | **`6.48x`** |
| analytic speedup from costs `T(c_ind+c_thr)/(c_ind+T·c_thr)` | `4.64x` |
| ideal ceiling `T` | `64x` |
| measured / analytic-from-costs | `1.40` |
| measured / ideal `T` | `0.101` |

**4. Scaling with threshold cardinality (the mechanism).** The more thresholds
share one cached indicator, the larger the fraction of builds that were
redundant, so the speedup grows with `T` — toward the ceiling `T` it is capped
below by the cost ratio:

| T | naive / cached wall (s) | measured speedup | analytic from costs |
|---|---|---|---|
| 4   | `0.183 / 0.065` | `2.82x` | `2.49x` |
| 8   | `0.415 / 0.107` | `3.87x` | `3.30x` |
| 16  | `0.777 / 0.151` | `5.15x` | `3.95x` |
| 32  | `1.505 / 0.265` | `5.69x` | `4.39x` |
| 64  | `2.986 / 0.564` | `5.30x` | `4.64x` |
| 128 | `6.181 / 0.959` | `6.45x` | `4.78x` |

Measured speedup rises from `2.82x` (T=4) to `6.45x` (T=128); slope vs `T` is
positive (`0.021`), correlation `0.775`, and `speedup_grows_with_T` is true.
Individual timed rows carry scheduler noise (the `T=64` row reads `5.30x`, a
separately timed run from the headline `6.48x` above) — which is why we report
the sweep and its trend, not any single wall-clock number.

## How to run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # numpy, pytest

python scripts/run_all.py                # full run  -> results/results.json      (n = 40,000)
python scripts/run_all.py --quick        # smoke run -> results/results_quick.json (n = 8,000)

python -m pytest tests/ -q               # deterministic invariants
python scripts/check_paper_numbers.py    # verify every paper number vs results.json
```

Everything is seeded (`numpy default_rng(0)`). The **value fields** (equivalence
verdict, trades, PnL, indicator-build counts, ratios) are byte-deterministic and
regenerate bit-for-bit; the **wall-clock fields** vary by machine by design.
`run_all.py` also prints a one-line headline to stdout. The test suite asserts
the qualitative structure (cached == naive bit-exact, naive does `I*T` builds and
cached does `I`, the speedup grows with `T`, the indicator build dominates the
threshold pass) without pinning brittle timings.

## What is / isn't claimed

**Reproducible (what this repo demonstrates):**

- **The equivalence gate.** The cached scheme produces bit-identical trades and
  PnL to the naive full grid on all `768` pairs — reordering and reusing the
  indicator cache changes nothing observable. (Machine-invariant.)
- **The `T×` build reduction.** The cached scheme does exactly `I` indicator
  builds where the naive grid does `I*T` — a pure integer tally, `768` → `12`
  here. (Machine-invariant.)
- **The cost model.** The speedup is `T(c_ind+c_thr)/(c_ind+T·c_thr)`, tending to
  `T` as `c_ind/c_thr → ∞`; the measured speedup brackets it at the workload's
  measured costs, and both grow with `T`. (Shape machine-invariant; magnitudes
  machine-dependent.)

**Not claimed:**

- **The blog's `~1600x` cost ratio / speedup.** That is a heavier full-year
  multi-timeframe engine. This controlled workload's build/threshold ratio is
  `~4x`, which *caps* the realizable speedup at single digits — stated openly,
  not hidden.
- **Portable wall-clock numbers.** Timings are one machine's pure-NumPy CPU
  measurements. Only the gate and the build counts are machine-invariant.
- **That the synthetic DGP is market-realistic** — it is a controlled series
  chosen so the two schemes have a well-defined ground truth to agree on, not a
  trading claim.

## Repo layout

```
scripts/
  axes.py                # the two axes: expensive indicator build (wma/hma/build_signals)
                         # and cheap threshold pass (simulate); the naive and cached search
                         # schemes; the bit-exact equivalence gate; the cost-model speedup
  run_all.py             # 4 seeded experiments (per_axis_cost, equivalence, speedup,
                         #   speedup_scaling) -> results/results.json  ( --quick for the smoke run )
  check_paper_numbers.py # verify every headline number in paper/main.tex vs results.json
tests/
  test_experiments.py    # deterministic invariants (gate bit-exact, build counts, T-scaling)
results/
  results.json           # committed full run (n = 40,000) — ground truth for every number above
paper/                   # the paper (LaTeX): main.tex, refs.bib, FORMULAS.md
```

## License

Code: MIT. Paper text and figures: CC BY 4.0.

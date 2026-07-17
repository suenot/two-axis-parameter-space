#!/usr/bin/env python3
"""Verify every headline numeric claim in paper/main.tex against results.json.

Forward check (REQUIRED): each claim's literal must appear in the manuscript
body (number-boundary matched) and agree with the value computed from
results/results.json within rounding tolerance -- half a unit in the literal's
last quoted decimal for plain decimals, or a small relative tolerance for
scientific-notation values ("a\\times10^{b}"). Plus two supporting passes:
internal-consistency of results.json (the identities the paper leans on: the
speedup identity T*(c_ind+c_thr)/(c_ind+T*c_thr), builds = I*T (naive) vs I
(cached), build ratio = T, cost ratio = c_ind/c_thr, measured = wall_naive /
wall_cached, gate confirmed with zero mismatches, T-scaling monotone, ...) and a
code-constant pass (the DGP / grid constants quoted in the paper are the ones
actually in scripts/run_all.py and results.json meta).

Exit code 0 iff everything passes. Run: python3 scripts/check_paper_numbers.py
"""
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TEX = os.path.join(ROOT, "paper", "main.tex")
RESULTS = os.path.join(ROOT, "results", "results.json")

with open(RESULTS) as f:
    R = json.load(f)

META = R["meta"]
DGP = META["dgp"]
STRAT = META["strategy"]
CFG = META["config"]
PA = R["per_axis_cost"]
EQ = R["equivalence"]
SP = R["speedup"]
SC = R["speedup_scaling"]
SCROWS = {row["n_thresholds"]: row for row in SC["rows"]}

I = EQ["n_indicator_configs"]
T = EQ["n_thresholds"]
C_IND = PA["cost_indicator_build_s"]
C_THR = PA["cost_threshold_pass_s"]


# --------------------------------------------------------------------------- #
# internal consistency of results.json (identities the paper leans on)
# --------------------------------------------------------------------------- #
def _consistency():
    e = []
    # grid dimensions
    if I != len(STRAT["indicator_grid"]):
        e.append("n_indicator_configs != len(indicator_grid)")
    if EQ["n_pairs"] != I * T:
        e.append("n_pairs != I*T")
    if CFG["n_indicator_configs"] != I:
        e.append("config n_indicator_configs != equivalence I")
    if CFG["T"] != T:
        e.append("config T != equivalence T")

    # the build account: naive = I*T, cached = I, ratio = T
    if EQ["naive_indicator_builds"] != I * T:
        e.append("naive_indicator_builds != I*T")
    if EQ["cached_indicator_builds"] != I:
        e.append("cached_indicator_builds != I")
    if EQ["naive_threshold_passes"] != I * T:
        e.append("naive_threshold_passes != I*T")
    if EQ["cached_threshold_passes"] != I * T:
        e.append("cached_threshold_passes != I*T")
    if abs(EQ["indicator_build_ratio"]
           - EQ["naive_indicator_builds"] / EQ["cached_indicator_builds"]) > 1e-9:
        e.append("indicator_build_ratio != naive/cached")
    if abs(EQ["indicator_build_ratio"] - float(T)) > 1e-9:
        e.append("indicator_build_ratio != T")

    # the equivalence gate: confirmed with zero mismatches over all pairs
    if EQ["equivalence_confirmed"] is not True:
        e.append("equivalence not confirmed")
    if EQ["equivalence_detail"]["mismatches"] != 0:
        e.append("equivalence mismatches != 0")
    if EQ["equivalence_detail"]["n_keys"] != I * T:
        e.append("equivalence n_keys != I*T")

    # per-axis cost: ratio = c_ind / c_thr, and the premise ratio > 1
    if abs(PA["cost_ratio_ind_over_thr"] - C_IND / C_THR) > 1e-9:
        e.append("cost_ratio_ind_over_thr != c_ind/c_thr")
    if PA["cost_ratio_ind_over_thr"] <= 1.0:
        e.append("cost ratio <= 1 (indicator does not dominate)")

    # the speedup identity at measured costs
    ident = T * (C_IND + C_THR) / (C_IND + T * C_THR)
    if abs(SP["speedup_analytic_from_costs"] - ident) > 1e-6:
        e.append("speedup_analytic_from_costs != T*(c_ind+c_thr)/(c_ind+T*c_thr)")
    if abs(SP["speedup_analytic_ideal_T"] - float(T)) > 1e-9:
        e.append("speedup_analytic_ideal_T != T")
    # measured = wall_naive / wall_cached
    if abs(SP["speedup_measured"]
           - SP["wall_naive_s"] / SP["wall_cached_s"]) > 1e-6:
        e.append("speedup_measured != wall_naive/wall_cached")
    if abs(SP["measured_over_analytic_cost"]
           - SP["speedup_measured"] / SP["speedup_analytic_from_costs"]) > 1e-6:
        e.append("measured_over_analytic_cost inconsistent")
    if abs(SP["measured_over_ideal_T"]
           - SP["speedup_measured"] / SP["speedup_analytic_ideal_T"]) > 1e-6:
        e.append("measured_over_ideal_T inconsistent")
    # analytic strictly below the ideal ceiling T (there is unavoidable pass cost)
    if not (SP["speedup_analytic_from_costs"] < SP["speedup_analytic_ideal_T"]):
        e.append("analytic-from-costs not below ideal T")

    # scaling: analytic identity per row, and speedup grows with T
    for tt, row in SCROWS.items():
        ridnt = tt * (C_IND + C_THR) / (C_IND + tt * C_THR)
        if abs(row["speedup_analytic_from_costs"] - ridnt) > 1e-6:
            e.append(f"scaling[T={tt}] analytic identity inconsistent")
        if abs(row["speedup_measured"]
               - row["wall_naive_s"] / row["wall_cached_s"]) > 1e-6:
            e.append(f"scaling[T={tt}] measured != naive/cached")
        if abs(row["speedup_analytic_ideal_T"] - float(tt)) > 1e-9:
            e.append(f"scaling[T={tt}] ideal_T != T")
    rows = SC["rows"]
    if not (rows[-1]["speedup_measured"] > rows[0]["speedup_measured"]):
        e.append("measured speedup does not grow across the T sweep")
    if SC["speedup_grows_with_T"] is not True:
        e.append("speedup_grows_with_T not true")
    if SC["measured_speedup_slope_vs_T"] <= 0:
        e.append("measured speedup slope vs T not positive")
    # analytic-from-costs monotone increasing in T (the cost model prediction)
    ana = [r["speedup_analytic_from_costs"] for r in rows]
    if any(ana[i + 1] <= ana[i] for i in range(len(ana) - 1)):
        e.append("analytic-from-costs not monotone increasing in T")
    return e


# --------------------------------------------------------------------------- #
# code constants quoted in the paper (verified by literal presence in source)
# --------------------------------------------------------------------------- #
CODE_CONSTANTS = [
    ("SEED = 0", "scripts/run_all.py", "seed"),
    ("PRICE0 = 30_000.0", "scripts/run_all.py", "DGP initial price"),
    ("BAR_VOL = 6e-4", "scripts/run_all.py", "per-bar log-return std"),
    ("N_FULL = 40_000", "scripts/run_all.py", "full series length"),
    ("T_FULL = 64", "scripts/run_all.py", "threshold cardinality"),
    ("IND_GRID_FULL = [(f, s) for f in (8, 16, 24) for s in (48, 72, 96, 120)]",
     "scripts/run_all.py", "indicator grid"),
    ("T_SWEEP_FULL = [4, 8, 16, 32, 64, 128]", "scripts/run_all.py",
     "threshold-cardinality sweep"),
]


def _code_constants():
    e = []
    for needle, rel, what in CODE_CONSTANTS:
        with open(os.path.join(ROOT, rel)) as fh:
            if needle not in fh.read():
                e.append(f"code constant '{needle}' ({what}) not in {rel}")
    # config / dgp in results.json meta matches what the paper quotes
    if DGP["price0"] != 30000.0:
        e.append("dgp price0 != 30000")
    if DGP["bar_vol"] != 6e-4:
        e.append("dgp bar_vol != 6e-4")
    if DGP["n"] != 40000:
        e.append("dgp n != 40000")
    if DGP["drift"] != 0.0:
        e.append("dgp drift != 0")
    if CFG["n"] != 40000:
        e.append("config n != 40000")
    if CFG["t_sweep"] != [4, 8, 16, 32, 64, 128]:
        e.append("config t_sweep changed")
    if STRAT["indicator_grid"] != [[f, s] for f in (8, 16, 24)
                                   for s in (48, 72, 96, 120)]:
        e.append("indicator_grid changed")
    if STRAT["threshold_range_pct"] != [0.02, 0.3]:
        e.append("threshold_range_pct changed")
    if META["python"] != "3.12.3":
        e.append("meta python != 3.12.3")
    if META["numpy"] != "2.5.1":
        e.append("meta numpy != 2.5.1")
    return e


# --------------------------------------------------------------------------- #
# the claims: (label, tex literal, value)
# --------------------------------------------------------------------------- #
CLAIMS = []


def add(label, lit, value):
    CLAIMS.append((label, lit, value))


# --- DGP / configuration -------------------------------------------------- #
add("DGP initial price 30000", "30{,}000", DGP["price0"])
add("series length n=40000", "40{,}000", DGP["n"])
add("per-bar vol 6e-4", "6\\times10^{-4}", DGP["bar_vol"])
add("python version", "3.12.3", META["python"])
add("numpy version", "2.5.1", META["numpy"])
add("indicator configs I=12", "12", I)
add("threshold count T=64", "64", T)
add("n pairs 768", "768", EQ["n_pairs"])
add("fast periods low 8", "8", 8)
add("fast periods high 24", "24", 24)
add("slow periods low 48", "48", 48)
add("slow periods high 120", "120", 120)
add("fast mid 16", "16", 16)
add("slow mid 72", "72", 72)
add("slow mid 96", "96", 96)
add("threshold range low 0.02", "0.02", 0.02)
add("threshold range high 0.30", "0.30", 0.30)

# --- Section: per-axis cost ----------------------------------------------- #
add("c_ind 2.361 ms", "2.361", C_IND * 1e3)
add("c_thr 0.602 ms", "0.602", C_THR * 1e3)
add("cost ratio 3.92", "3.92", PA["cost_ratio_ind_over_thr"])

# --- Section: equivalence gate + build account ---------------------------- #
add("naive builds 768", "768", EQ["naive_indicator_builds"])
add("cached builds 12", "12", EQ["cached_indicator_builds"])
add("threshold passes 768", "768", EQ["cached_threshold_passes"])
add("build ratio 64.0", "64.0", EQ["indicator_build_ratio"])
add("build ratio 64 (=T)", "64", int(EQ["indicator_build_ratio"]))
add("mismatches 0", "0", EQ["equivalence_detail"]["mismatches"])
add("total trades 334996", "334{,}996", EQ["total_trades"])
add("total pnl 5894.88", "5894.88", EQ["total_pnl_pct"])
add("I times T = 768", "768", I * T)

# --- Section: measured vs analytic speedup -------------------------------- #
add("wall naive 3.118 s", "3.118", SP["wall_naive_s"])
add("wall cached 0.481 s", "0.481", SP["wall_cached_s"])
add("measured speedup 6.48", "6.48", SP["speedup_measured"])
add("analytic from costs 4.64", "4.64", SP["speedup_analytic_from_costs"])
add("ideal ceiling T 64", "64", int(SP["speedup_analytic_ideal_T"]))
add("measured over analytic 1.40", "1.40", SP["measured_over_analytic_cost"])
add("measured over ideal T 0.101", "0.101", SP["measured_over_ideal_T"])

# --- Section: scaling with T ---------------------------------------------- #
add("scaling T=4 measured 2.82", "2.82", SCROWS[4]["speedup_measured"])
add("scaling T=8 measured 3.87", "3.87", SCROWS[8]["speedup_measured"])
add("scaling T=16 measured 5.15", "5.15", SCROWS[16]["speedup_measured"])
add("scaling T=32 measured 5.69", "5.69", SCROWS[32]["speedup_measured"])
add("scaling T=64 measured 5.30", "5.30", SCROWS[64]["speedup_measured"])
add("scaling T=128 measured 6.45", "6.45", SCROWS[128]["speedup_measured"])
add("scaling T=4 analytic 2.49", "2.49",
    SCROWS[4]["speedup_analytic_from_costs"])
add("scaling T=8 analytic 3.30", "3.30",
    SCROWS[8]["speedup_analytic_from_costs"])
add("scaling T=16 analytic 3.95", "3.95",
    SCROWS[16]["speedup_analytic_from_costs"])
add("scaling T=32 analytic 4.39", "4.39",
    SCROWS[32]["speedup_analytic_from_costs"])
add("scaling T=64 analytic 4.64", "4.64",
    SCROWS[64]["speedup_analytic_from_costs"])
add("scaling T=128 analytic 4.78", "4.78",
    SCROWS[128]["speedup_analytic_from_costs"])
add("scaling T=4 naive wall 0.183", "0.183", SCROWS[4]["wall_naive_s"])
add("scaling T=4 cached wall 0.065", "0.065", SCROWS[4]["wall_cached_s"])
add("scaling T=8 naive wall 0.415", "0.415", SCROWS[8]["wall_naive_s"])
add("scaling T=8 cached wall 0.107", "0.107", SCROWS[8]["wall_cached_s"])
add("scaling T=16 naive wall 0.777", "0.777", SCROWS[16]["wall_naive_s"])
add("scaling T=16 cached wall 0.151", "0.151", SCROWS[16]["wall_cached_s"])
add("scaling T=32 naive wall 1.505", "1.505", SCROWS[32]["wall_naive_s"])
add("scaling T=32 cached wall 0.265", "0.265", SCROWS[32]["wall_cached_s"])
add("scaling T=64 naive wall 2.986", "2.986", SCROWS[64]["wall_naive_s"])
add("scaling T=64 cached wall 0.564", "0.564", SCROWS[64]["wall_cached_s"])
add("scaling T=128 naive wall 6.181", "6.181", SCROWS[128]["wall_naive_s"])
add("scaling T=128 cached wall 0.959", "0.959", SCROWS[128]["wall_cached_s"])
add("scaling slope 0.021", "0.021", SC["measured_speedup_slope_vs_T"])
add("scaling corr 0.78", "0.78", SC["corr_measured_vs_T"])


# --------------------------------------------------------------------------- #
# literal parsing / tolerance
# --------------------------------------------------------------------------- #
_SCI = re.compile(r"^(-?\d+(?:\.\d+)?)\\times10\^\{(-?\d+)\}$")


def _strip_thousands(lit):
    # LaTeX thousands separator "{,}" -> nothing for numeric parsing
    return lit.replace("{,}", "")


def _parse_literal(lit):
    """Return (value, abs_tol) for a tex numeric literal, or None if the
    literal is not numeric (compared as a string then)."""
    m = _SCI.match(lit)
    if m:
        mant, exp = m.group(1), int(m.group(2))
        val = float(mant) * 10.0 ** exp
        if "." in mant:
            dec = len(mant.split(".")[1])
        else:
            dec = 0
        tol = 0.5 * 10.0 ** (-dec) * 10.0 ** exp + abs(val) * 1e-9
        return val, tol
    plain = _strip_thousands(lit)
    if re.fullmatch(r"-?\d+\.\d+", plain):
        dec = len(plain.split(".")[1])
        return float(plain), 0.5 * 10.0 ** -dec + 1e-9
    if re.fullmatch(r"-?\d+", plain):
        return float(plain), 0.5 + 1e-9
    return None


def _body(tex):
    tex = re.sub(r"(?<!\\)%.*", "", tex)
    m = re.search(r"\\begin\{document\}(.*)\\end\{document\}", tex, re.S)
    body = m.group(1)
    body = re.sub(
        r"\\(?:eqref|ref|label|pageref|cite[tp]?\*?|href|url|"
        r"bibliographystyle|bibliography)\s*(?:\[[^\]]*\])*\{[^}]*\}",
        " ", body)
    return body


def _presence_pattern(lit):
    """A regex that matches the tex literal as a standalone number, not as a
    fragment of a longer number. Scientific literals get a left-edge guard (the
    \\times... suffix guards the right edge); plain decimals / integers get
    numeric boundary guards; {,} thousands separators are honored literally."""
    esc = re.escape(lit)
    if _SCI.match(lit):
        return re.compile(r"(?<![\d.])" + esc)
    return re.compile(r"(?<![\d.])" + esc + r"(?![\d.])")


def main():
    failures = []
    failures += [f"[consistency] {e}" for e in _consistency()]
    failures += [f"[code-const] {e}" for e in _code_constants()]

    with open(TEX) as f:
        body = _body(f.read())

    # forward presence: consume matches longest-literal-first so a short
    # literal cannot claim a digit that belongs to a longer one.
    literals = sorted({c[1] for c in CLAIMS}, key=len, reverse=True)
    counts = {}
    text = body
    for lit in literals:
        pat = _presence_pattern(lit)
        counts[lit] = len(pat.findall(text))
        text = pat.sub(" ", text)

    for label, lit, value in CLAIMS:
        if counts[lit] < 1:
            failures.append(f"[presence] {label}: literal '{lit}' not found")
        parsed = _parse_literal(lit)
        if parsed is None:
            if lit != str(value):
                failures.append(f"[value] {label}: '{lit}' vs {value!r}")
        else:
            num, tol = parsed
            if abs(num - float(value)) > tol:
                failures.append(
                    f"[value] {label}: literal '{lit}' (={num:.6g}) vs "
                    f"computed {float(value):.6g} (tol {tol:.3g})")

    if failures:
        print(f"check_paper_numbers: FAIL ({len(failures)} problem(s))")
        for f_ in failures:
            print("  -", f_)
        return 1
    print(f"check_paper_numbers: OK -- {len(CLAIMS)} numeric claims in "
          f"main.tex verified against results.json (plus consistency and "
          f"code-constant checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

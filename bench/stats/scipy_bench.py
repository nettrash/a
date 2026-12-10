"""SciPy and NumPy rows of the statistics scoreboard.

Ours runs in the same process through the harness's cdylib (libstbench: the same records, data
and functions as the Rust harness), alternating with the Python reference sample by sample.

Function cases (groups continuous, discrete): the methods of scipy.stats' frozen distributions
are reached on arrays, so they are timed per element on large arrays, their argument checks and
NumPy's loops included. Each sample is one call on a contiguous slice of >= 1 ms (the faster side
repeats it), 21 samples after 2 warm-up rounds, medians in ns per element. A case's spec (set in
the Rust case list) is  expression|method : a frozen distribution (`st` is scipy.stats) and the
method called on column 0 of the records.

Tasks (the other groups): one call of the Python function on the task's data against one run of
ours, each sample at least 1 ms, medians in ns per call, or per draw or element where the
generators and samplers produce a batch of 16,384 in one call. A task's spec is  kind:arguments
(see `references`).

usage: python3 scipy_bench.py LIBSTBENCH [--group G1,G2] [--filter TEXT] [--samples N] > rows.tsv
"""
import ctypes
import math
import statistics
import sys
import time

import numpy as np
import scipy
import scipy.linalg
import scipy.stats as st

AREA = "stats"
SCIPY = f"SciPy {scipy.__version__}"
NUMPY = f"NumPy {np.__version__}"
PLAIN = "does less: plain sums, not compensated"


def sig3(x):
    if not math.isfinite(x):
        return "-"
    if x == 0:
        return "0"
    e = math.floor(math.log10(abs(x)))
    d = max(2 - e, 0)
    return f"{round(x, 2 - e):.{d}f}"


def fmt_u(x):
    if not math.isfinite(x):
        return "-"
    if x < 0.05:
        return "0"
    if x < 100:
        return f"{x:.1f}"
    return f"{x:.1e}"


EPS, TINY = 2.220446049250313e-16, 2.2250738585072014e-308


def ulps(a, b):
    """The difference of b from a in ulps of a; None for a NaN/inf mismatch."""
    if math.isfinite(a) and math.isfinite(b):
        return 0.0 if a == b else abs(a - b) / (max(abs(a), TINY) * EPS)
    if (math.isnan(a) and math.isnan(b)) or a == b:
        return 0.0
    return None


def gate(u, bound):
    return f"does less: a lower accuracy, beyond twice our bound of {bound} ulps" if u > 2 * float(bound) else None


def main():
    lib = ctypes.CDLL(sys.argv[1])
    flt = None
    grp = None
    samples, warm = 21, 2
    a = sys.argv[2:]
    while a:
        if a[0] == "--group":
            grp = set(a[1].split(","))
            a = a[2:]
        elif a[0] == "--filter":
            flt = a[1]
            a = a[2:]
        elif a[0] == "--samples":
            samples = int(a[1])
            a = a[2:]
        else:
            raise SystemExit(f"unknown argument {a[0]}")
    size, ptr = ctypes.c_size_t, ctypes.c_void_p
    lib.sb_ncases.restype = size
    lib.sb_case_info.restype = size
    lib.sb_case_info.argtypes = [size, ctypes.c_char_p, size]
    lib.sb_case_inputs.argtypes = [size, ptr, size]
    lib.sb_case_ours.argtypes = [size, ptr, ptr, size]
    lib.sb_case_units.argtypes = [size, ptr, ptr, ptr, size]
    lib.st_ntasks.restype = size
    lib.st_task_info.restype = size
    lib.st_task_info.argtypes = [size, ctypes.c_char_p, size]
    lib.st_task_open.restype = size
    lib.st_task_open.argtypes = [size, ctypes.c_char_p, size]
    lib.st_task_data_len.restype = size
    lib.st_task_data_len.argtypes = [size]
    lib.st_task_data.argtypes = [size, ptr]
    lib.st_task_ours.restype = ctypes.c_double
    lib.st_task_ours.argtypes = [size, ptr]
    np.seterr(all="ignore")
    buf = ctypes.create_string_buffer(8192)
    out = sys.stdout

    def wanted(group, key):
        return not ((flt and flt not in key) or (grp and group not in grp))

    def emit(group, op, params, ours, name, ref, notes):
        ratio = sig3(ours / ref) if math.isfinite(ref) and math.isfinite(ours) else "-"
        out.write("\t".join([AREA, group, op, params, sig3(ours), name, sig3(ref), ratio, "; ".join(notes)]) + "\n")
        out.flush()

    for ci in range(lib.sb_ncases()):
        n = lib.sb_case_info(ci, buf, 8192)
        group, op, params, spec, bound, label, note = buf.raw[:n].decode().split("\t")
        key = f"{group}|{op}|{params}"
        if not spec or not wanted(group, key):
            continue
        t0 = time.time()
        try:
            ours, ref, notes = case(lib, ci, spec, bound, label, samples, warm)
        except Exception as e:  # a bad spec or a SciPy failure: report it, go on
            print(f"ERROR {key}: {type(e).__name__}: {e}", file=sys.stderr)
            continue
        emit(group, op, params, ours, "scipy", ref, ([note] if note else []) + notes)
        print(f"{time.time() - t0:6.2f}s {key}", file=sys.stderr)

    for ti in range(lib.st_ntasks()):
        n = lib.st_task_info(ti, buf, 8192)
        group, op, params, spec = buf.raw[:n].decode().split("\t")
        key = f"{group}|{op}|{params}"
        if not spec or not wanted(group, key):
            continue
        t0 = time.time()
        try:
            rows = task(lib, ti, spec, buf, samples, warm, key)
        except Exception as e:
            print(f"ERROR {key}: {type(e).__name__}: {e}", file=sys.stderr)
            lib.st_task_close()
            continue
        for ours, name, ref, notes in rows:
            emit(group, op, params, ours, name, ref, notes)
        print(f"{time.time() - t0:6.2f}s {key}", file=sys.stderr)


# ------------------------------------------------------------------------------------ cases


def case(lib, ci, spec, bound, label, samples, warm):
    expr, method = spec.split("|")
    dist = eval(expr, {"st": st, "math": math, "np": np})
    f = getattr(dist, method)

    P = 65536
    rec = np.zeros((P, 4))
    lib.sb_case_inputs(ci, rec.ctypes.data, P)
    x = np.ascontiguousarray(rec[:, 0])
    ours_out = np.zeros((P, 4))

    def ours_run(o, m):
        lib.sb_case_ours(ci, rec.ctypes.data + 32 * o, ours_out.ctypes.data + 32 * o, m)

    def sp_run(o, m):
        return f(x[o : o + m])

    def tmeas(fn, m):
        t = time.perf_counter_ns()
        fn(0, m)
        return (time.perf_counter_ns() - t) / m

    # calibrate
    ours_run(0, 256)
    sp_run(0, 256)
    to = tmeas(ours_run, 2048)
    ts = tmeas(sp_run, 2048)
    # check
    nck = int(min(P, max(512, 60e6 / max(to, ts))))
    ours_run(0, nck)
    a = ours_out[:nck, 0]
    b = np.asarray(sp_run(0, nck), dtype=np.float64)
    units = np.ones(nck)
    lib.sb_case_units(ci, rec.ctypes.data, ours_out.ctypes.data, units.ctypes.data, nck)
    fin = np.isfinite(a) & np.isfinite(b)
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    worst = np.where(fin & ~same, np.abs(a - b) / (np.maximum(np.abs(a), TINY) * EPS * units), 0.0)
    bad = ~fin & ~same
    good = np.sort(worst[~bad])
    mism = int(bad.sum())

    def q(p):
        return good[int((len(good) - 1) * p)] if len(good) else float("nan")

    notes = [f"{SCIPY}, a frozen distribution's method on arrays (argument checks and NumPy's loops included)"]
    notes.append(f"{label}: max {fmt_u(q(1.0))} p99 {fmt_u(q(0.99))} median {fmt_u(q(0.5))} (n={nck})")
    if mism:
        notes.append(f"NaN/inf mismatches {mism}/{nck}")
    if bound and len(good):
        g = gate(q(1.0), bound)
        if g:
            notes.append(g)
    if mism * 5 > nck:
        notes.append(f"not timed: NaN/inf where ours is finite (or the reverse) on {mism}/{nck}")
        return (float("nan"), float("nan"), notes)

    tf, tsl = min(to, ts), max(to, ts)
    m = int(min(P, max(256, math.ceil(1.2e6 / tf))))
    if m * tsl > 30e6:
        m = int(max(256, math.ceil(30e6 / tsl)))
    m = min(m, P)
    ko = max(1, math.ceil(1.0e6 / (m * to)))
    ks = max(1, math.ceil(1.0e6 / (m * ts)))
    so, ss = [], []
    for rnd in range(warm + samples):
        o = (rnd * m) % (P - m + 1)
        order = [0, 1] if rnd % 2 == 0 else [1, 0]
        for which in order:
            if which == 0:
                t = time.perf_counter_ns()
                for _ in range(ko):
                    ours_run(o, m)
                dt = (time.perf_counter_ns() - t) / (m * ko)
                if rnd >= warm:
                    so.append(dt)
            else:
                t = time.perf_counter_ns()
                for _ in range(ks):
                    sp_run(o, m)
                dt = (time.perf_counter_ns() - t) / (m * ks)
                if rnd >= warm:
                    ss.append(dt)
    mo, ms = float(np.median(so)), float(np.median(ss))
    if max(spread(so), spread(ss)) > 0.10:
        notes.append(f"spread (IQR/median) ours {100 * spread(so):.0f}% ref {100 * spread(ss):.0f}%")
    return (mo, ms, notes)


def spread(v):
    return (np.percentile(v, 75) - np.percentile(v, 25)) / np.median(v)


# ------------------------------------------------------------------------------------ tasks


def references(spec, data, items):
    """The Python references of a task: a list of (name, note, call, value), `call()` one run
    and `value(result)` the number compared with ours (None: not compared)."""
    kind, _, arg = spec.partition(":")
    n = int(items)
    num = float

    if kind == "rng":
        what, _, arg = arg.partition(":")
        if what in ("raw", "f64"):
            bg = getattr(np.random, arg)(0x5EED0057)
            same = "the same generator" if arg == "PCG64" else "Philox4x64-10, words of 64 bits: another member of the family"
            if what == "raw":
                return [("numpy", f"{NUMPY} {arg}.random_raw of a batch: {same}", lambda: bg.random_raw(n), None)]
            g = np.random.Generator(bg)
            return [("numpy", f"{NUMPY} Generator({arg}).random of a batch (53 bits): {same}", lambda: g.random(n), None)]
        g = np.random.Generator(np.random.PCG64(0x5EED0057))
        if what == "below":
            bound = int(arg)
            return [("numpy", f"{NUMPY} Generator(PCG64).integers of a batch: another generator", lambda: g.integers(0, bound, n), None)]
        if what == "shuffle":
            arr = np.arange(int(arg), dtype=np.uint64)
            return [("numpy", f"{NUMPY} Generator(PCG64).shuffle: another generator", lambda: g.shuffle(arr), None)]

    if kind == "sample":
        stat, _, expr = arg.partition(":")
        g = np.random.Generator(np.random.PCG64(0x5EED5A57))
        code = compile(expr, "<sampler>", "eval")
        env = {"g": g, "n": n, "np": np}
        value = (lambda r: float(np.mean(r))) if stat == "mean" else (lambda r: float(np.median(r)))
        return [("numpy", f"{NUMPY} Generator of PCG64 (another generator), one call a batch: {expr}", lambda: eval(code, env), value)]

    if kind == "desc":
        x = data[0]
        y = data[1]
        m = len(x)
        if arg == "mean":
            xl = x.tolist()
            return [
                ("numpy", "np.mean: does less: pairwise summation, not compensated", lambda: np.mean(x), num),
                ("python", "statistics.fmean of a list (math.fsum: the exact sum, then one division)", lambda: statistics.fmean(xl), num),
            ]
        if arg == "variance":
            refs = [("numpy", "np.var(ddof=1): does less: pairwise summation, not compensated", lambda: np.var(x, ddof=1), num)]
            if m <= 10000:
                xl = x.tolist()
                refs.append(("python", "statistics.variance of a list: exact rational arithmetic", lambda: statistics.variance(xl), num))
            return refs
        if arg == "skewness":
            return [("scipy", f"{SCIPY} skew: {PLAIN}", lambda: st.skew(x), num)]
        if arg == "kurtosis":
            return [("scipy", f"{SCIPY} kurtosis: {PLAIN}", lambda: st.kurtosis(x), num)]
        if arg == "median":
            return [("numpy", "np.median", lambda: np.median(x), num)]
        if arg == "quantile":
            return [("numpy", "np.quantile (linear)", lambda: np.quantile(x, 0.9), num)]
        if arg == "mad":
            return [("scipy", f"{SCIPY} median_abs_deviation", lambda: st.median_abs_deviation(x), num)]
        if arg == "correlation":
            return [
                ("numpy", f"np.corrcoef, the whole 2×2 matrix: {PLAIN}", lambda: np.corrcoef(x, y)[0, 1], num),
                ("scipy", f"{SCIPY} pearsonr, with its p-value: {PLAIN}", lambda: st.pearsonr(x, y).statistic, num),
            ]
        if arg == "spearman_rho":
            return [("scipy", f"{SCIPY} spearmanr, with its p-value: {PLAIN}", lambda: st.spearmanr(x, y).statistic, num)]
        if arg == "kendall_tau":
            return [("scipy", f"{SCIPY} kendalltau (tau-b), with its p-value", lambda: st.kendalltau(x, y).statistic, num)]
        if arg == "Histogram::new":
            return [("numpy", "np.histogram", lambda: np.histogram(x, 64)[0][32], num)]
        return []

    if kind == "reg":
        what, _, arg = arg.partition(":")
        if what == "simple":
            x, y = data
            return [("scipy", f"{SCIPY} linregress (slope, intercept, r, p-value and standard errors): {PLAIN}", lambda: st.linregress(x, y).slope, num)]
        rows, cols = (int(v) for v in arg.split(":"))
        y = data[1]
        # the design with its column of ones, made before the clock starts
        x1 = np.column_stack([np.ones(rows), data[0].reshape(rows, cols)])
        less = "does less: the coefficients only (no standard errors, t statistics or p-values), no refinement"
        refs = [
            ("numpy", f"np.linalg.lstsq: {less}", lambda: np.linalg.lstsq(x1, y, rcond=None)[0][1], num),
            ("scipy", f"{SCIPY} linalg.lstsq (gelsd): {less}", lambda: scipy.linalg.lstsq(x1, y)[0][1], num),
        ]
        try:
            import statsmodels.api as sm

            def fit():
                r = sm.OLS(y, x1).fit()
                r.bse, r.tvalues, r.pvalues
                return r.params[1]

            refs.append(("statsmodels", "OLS(...).fit() with its standard errors, t statistics and p-values", fit, num))
        except ImportError:
            pass
        return refs

    if kind == "test":
        what, _, arg = arg.partition(":")
        p = lambda r: float(r.pvalue)
        if what == "fisher_exact":
            a, b, c, d = (int(v) for v in arg.split(":"))
            return [("scipy", f"{SCIPY} fisher_exact", lambda: st.fisher_exact([[a, b], [c, d]]), p)]
        if what == "proportion_interval":
            method, k, trials = arg.split(":")
            k, trials = int(k), int(trials)
            return [
                (
                    "scipy",
                    f"{SCIPY} binomtest(k, n).proportion_ci(0.95, '{method}'): the test's p-value is computed first (does more)",
                    lambda: st.binomtest(k, trials).proportion_ci(0.95, method).low,
                    num,
                )
            ]
        if what == "chi_squared_test":
            obs = data[0]
            return [("scipy", f"{SCIPY} chisquare", lambda: st.chisquare(obs), p)]
        x, z, d, u = data
        calls = {
            "t_test": ("ttest_1samp", lambda: st.ttest_1samp(x, 10.0)),
            "welch_t_test": ("ttest_ind(equal_var=False)", lambda: st.ttest_ind(x, z, equal_var=False)),
            "ks_test": ("kstest(u, 'norm'), method auto", lambda: st.kstest(u, "norm")),
            "ks_test_two_sample": ("ks_2samp, method auto", lambda: st.ks_2samp(x, z)),
            "mann_whitney_u": ("mannwhitneyu, method auto", lambda: st.mannwhitneyu(x, z)),
            "wilcoxon": ("wilcoxon, method auto", lambda: st.wilcoxon(d)),
            "shapiro_wilk": ("shapiro", lambda: st.shapiro(x)),
        }
        if what in calls:
            name, call = calls[what]
            return [("scipy", f"{SCIPY} {name}", call, p)]
    return []


def check_note(check, ours, ref):
    """As `Check::note` of the Rust harness."""
    if check == "none" or ref is None:
        return None
    if check.startswith("abs:"):
        tol = float(check[4:])
        if not abs(ours - ref) <= tol:
            return f"CHECK FAILED: the batch's statistic is {ref:.6e}, ours {ours:.6e} (tolerance {tol:.2e})"
        return None
    u = ulps(ours, ref)
    if u is None:
        return f"value {ref:e}, ours {ours:e}"
    s = "value equal to ours" if u == 0 else f"value differs from ours by {fmt_u(u)} ulps"
    if check.startswith("ulps:"):
        g = gate(u, check[5:])
        if g:
            s += "; " + g
    return s


def task(lib, ti, spec, buf, samples, warm, key):
    n = lib.st_task_open(ti, buf, 8192)
    items, check, ndata, note = buf.raw[:n].decode().split("\t")
    items = float(items)
    data = []
    for j in range(int(ndata)):
        arr = np.zeros(lib.st_task_data_len(j))
        lib.st_task_data(j, arr.ctypes.data)
        data.append(arr)
    refs = references(spec, data, items)
    if not refs:
        lib.st_task_close()
        return []
    value = ctypes.c_double()

    def ours_run(k):
        return lib.st_task_ours(k, ctypes.byref(value))

    def ref_run(call, k):
        r = None
        t = time.perf_counter_ns()
        for _ in range(k):
            r = call()
        return (time.perf_counter_ns() - t, r)

    def calibrate(run):
        t, _ = run(1)
        if t < 2e5:
            k = int(min(1e6, math.ceil(4e5 / max(t, 1.0))))
            t = run(k)[0] / k
        return max(t, 0.5)

    budget = 4.0e9
    imps = [{"name": "ours", "run": lambda k: (ours_run(k), None)}]
    for name, rnote, call, val in refs:
        imps.append({"name": name, "note": rnote, "run": (lambda k, call=call: ref_run(call, k)), "val": val})
    for im in imps:
        t = calibrate(im["run"])
        im["k"] = max(1, math.ceil(1.0e6 / t))
        per = t * im["k"]
        im["want"] = samples
        if per * samples > budget:
            im["want"] = max(min(5, samples), min(samples, int(budget / per)))
        im["s"] = []
        im["last"] = None
    for rnd in range(warm + samples):
        for j in range(len(imps)):
            im = imps[(j + rnd) % len(imps)]
            w = min(1, warm) if im["want"] < samples else warm
            if rnd >= w + im["want"]:
                continue
            ns, r = im["run"](im["k"])
            im["last"] = r
            if rnd >= w:
                im["s"].append(ns / (im["k"] * items))
    ours = imps[0]
    mo = float(np.median(ours["s"]))
    ours_value = value.value
    rows = []
    for im in imps[1:]:
        notes = [note] if note else []
        notes.append(im["note"])
        ref_value = im["val"](im["last"]) if im["val"] else None
        c = check_note(check, ours_value, ref_value)
        if c and "does less" in im["note"]:
            # said once: the reference's own note already names what it leaves out
            c = c.split("; does less")[0]
        if c:
            if c.startswith("CHECK FAILED"):
                print(f"CHECK FAILED {key} {im['name']}: {c}", file=sys.stderr)
            notes.append(c)
        if len(im["s"]) < samples or len(ours["s"]) < samples:
            notes.append(f"{len(im['s'])} samples (ours {len(ours['s'])})")
        if max(spread(ours["s"]), spread(im["s"])) > 0.10:
            notes.append(f"spread (IQR/median) ours {100 * spread(ours['s']):.0f}% ref {100 * spread(im['s']):.0f}%")
        rows.append((mo, im["name"], float(np.median(im["s"])), notes))
    lib.st_task_close()
    return rows


if __name__ == "__main__":
    main()

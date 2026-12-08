#!/usr/bin/env python3
"""Compare two Criterion baselines and print a Markdown report.

Usage:
    scripts/bench-compare.py [--criterion-dir DIR] [--threshold PCT]
                             [--fail-on-regression] BASE NEW

Reads <DIR>/<group>/<bench>/<BASE|NEW>/estimates.json and the optional
<DIR>/<BASE|NEW>-meta.json written by scripts/ci-bench.sh.

A benchmark is flagged as a regression (or improvement) only if its median
changed by more than --threshold percent AND the 95% confidence intervals of
the two medians do not overlap, which filters out most runner noise.
"""

import argparse
import glob
import json
import os
import sys


def load(crit_dir, name):
    res = {}
    for f in glob.glob(os.path.join(crit_dir, "*", "*", name, "estimates.json")):
        parts = f.split(os.sep)
        key = f"{parts[-4]}/{parts[-3]}"
        med = json.load(open(f))["median"]
        ci = med["confidence_interval"]
        res[key] = (med["point_estimate"], ci["lower_bound"], ci["upper_bound"])
    meta_path = os.path.join(crit_dir, f"{name}-meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    return res, meta


def fmt_time(ns):
    if ns >= 1e6:
        return f"{ns / 1e6:.2f} ms"
    if ns >= 1e3:
        return f"{ns / 1e3:.2f} µs"
    return f"{ns:.0f} ns"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("base")
    ap.add_argument("new")
    ap.add_argument("--criterion-dir", default="target/criterion")
    ap.add_argument("--threshold", type=float, default=5.0, help="percent (default 5)")
    ap.add_argument("--fail-on-regression", action="store_true")
    args = ap.parse_args()

    base, base_meta = load(args.criterion_dir, args.base)
    new, new_meta = load(args.criterion_dir, args.new)
    if not base or not new:
        print(f"error: no results for baseline '{args.base if not base else args.new}' "
              f"in {args.criterion_dir}", file=sys.stderr)
        return 2

    rows, regressions, improvements = [], [], []
    for key in sorted(set(base) | set(new)):
        if key not in base or key not in new:
            rows.append(f"| `{key}` | {fmt_time(base[key][0]) if key in base else '—'} "
                        f"| {fmt_time(new[key][0]) if key in new else '—'} | | new/removed |")
            continue
        (b, b_lo, b_hi), (n, n_lo, n_hi) = base[key], new[key]
        change = 100.0 * (n - b) / b
        flag = ""
        if change > args.threshold and n_lo > b_hi:
            flag = "🔴 slower"
            regressions.append(key)
        elif change < -args.threshold and n_hi < b_lo:
            flag = "🟢 faster"
            improvements.append(key)
        rows.append(f"| `{key}` | {fmt_time(b)} | {fmt_time(n)} | {change:+.1f}% | {flag} |")

    def short(meta):
        c = meta.get("commit", "?")
        return c[:10] if c != "?" else c

    out = []
    out.append(f"### x86_64 benchmarks: `{args.new}` vs `{args.base}`")
    out.append("")
    if regressions:
        out.append(f"**{len(regressions)} regression(s)** more than {args.threshold:g}% "
                   f"slower (non-overlapping 95% CIs): " + ", ".join(f"`{k}`" for k in regressions))
    else:
        out.append(f"No regressions above {args.threshold:g}% (non-overlapping 95% CIs).")
    if improvements:
        out.append("")
        out.append(f"{len(improvements)} improvement(s): " + ", ".join(f"`{k}`" for k in improvements))
    out.append("")
    out.append(f"| Benchmark | `{args.base}` median | `{args.new}` median | Change | |")
    out.append("|---|---:|---:|---:|---|")
    out.extend(rows)
    out.append("")
    out.append("| | commit | CPU | rustc | measured |")
    out.append("|---|---|---|---|---|")
    for name, meta in ((args.base, base_meta), (args.new, new_meta)):
        out.append(f"| `{name}` | `{short(meta)}` | {meta.get('cpu', '?')} "
                   f"| {meta.get('rustc', '?')} | {meta.get('date', '?')} |")
    if base_meta.get("cpu") != new_meta.get("cpu") or base_meta.get("rustc") != new_meta.get("rustc"):
        out.append("")
        out.append("⚠️ The two baselines were measured on different CPUs or toolchains; "
                   "differences may not be caused by the code change.")
    print("\n".join(out))
    return 1 if (args.fail_on_regression and regressions) else 0


if __name__ == "__main__":
    sys.exit(main())

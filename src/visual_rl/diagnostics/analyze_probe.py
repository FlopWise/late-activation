"""Summarize Exp-2 probe shards per noise level and estimator.

Uses the noise-unbiased quantities recorded by statewise_probe:
  dot = <est, GT>, est_n2 = |est|^2, signal_n2 = <GT_a, GT_b> (unbiased for |g*|^2).
Per slot and estimator it reports the pooled reliability-corrected cosine
sum(dot) / sqrt(sum(est_n2) sum(signal_n2)), the magnitude ratio sqrt(sum est_n2 / sum signal_n2),
the least-squares scale c* = sum(dot) / sum(est_n2), and the relative MSE of est and c* est.

Offline variants rescale G by a per-state scalar:
  shrink_cont  kappa_t = <G, S_t G> / <G, S_1 G>, from the postcov estimator's <G, est>
               (S_t = Sigma_{0|t} / sigma_t), i.e. posterior/prior variance along G calibrated
               at the highest-noise trained slot instead of the K-sample covariance.

Usage: python -m visual_rl.diagnostics.analyze_probe RUNS/probe/pickscore/shard*.json [--delta 0.05]
"""

import argparse
import json
import math
from collections import defaultdict


def load(paths):
    rows, stats = [], []
    for path in paths:
        data = json.load(open(path))
        rows.extend(data["rows"])
        stats.extend(data["prompt_stats"])
    return rows, stats


def add_variants(rows, delta):
    shared = {(r["prompt"], r["traj"], r["slot"]): r for r in rows if r["estimator"] == "shared"}
    post = {(r["prompt"], r["traj"], r["slot"]): r for r in rows if r["estimator"] == f"postcov_d{delta:g}"}
    out = []
    for key, s in shared.items():
        p = post.get(key)
        ref = post.get((key[0], key[1], 1))
        if p is None or ref is None or s["slot"] == 0:
            kappa = 1.0 if s["slot"] == 0 else None
        else:
            kappa = p["g_est"] / ref["g_est"] if ref["g_est"] > 0 else None
        if kappa is None:
            continue
        out.append({**s, "estimator": "shrink_cont", "dot": kappa * s["dot"], "est_n2": kappa**2 * s["est_n2"],
                    "kappa": kappa})
    return rows + out


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["slot"], r["estimator"])].append(r)
    table = {}
    for (slot, name), rs in groups.items():
        dot = sum(r["dot"] for r in rs)
        n2 = sum(r["est_n2"] for r in rs)
        sig = sum(r["signal_n2"] for r in rs)
        entry = {"sigma": rs[0]["sigma"], "n": len(rs), "cos_raw": sum(r["cos"] for r in rs) / len(rs),
                 "r_half": sum(r["r_half"] for r in rs) / len(rs)}
        if sig > 0 and n2 > 0:
            entry["cos_corr"] = dot / math.sqrt(n2 * sig)
            entry["mag_ratio"] = math.sqrt(n2 / sig)
            entry["scale_opt"] = dot / n2
            entry["rel_mse"] = (n2 - 2 * dot + sig) / sig
            entry["rel_mse_opt"] = 1 - dot**2 / (n2 * sig)
        table[(slot, name)] = entry
    return table


def bootstrap(rows, names, metric, draws=500, seed=0):
    """5th/95th percentiles of a pooled metric when prompts are resampled with replacement."""
    import random

    rng = random.Random(seed)
    by_prompt = defaultdict(list)
    for r in rows:
        if r["estimator"] in names:
            by_prompt[r["prompt"]].append(r)
    prompts = sorted(by_prompt)
    samples = defaultdict(list)
    for _ in range(draws):
        pick = [rng.choice(prompts) for _ in prompts]
        table = summarize([r for q in pick for r in by_prompt[q]])
        for key, entry in table.items():
            if metric in entry:
                samples[key].append(entry[metric])
    out = {}
    for key, vals in samples.items():
        vals.sort()
        out[key] = (vals[int(0.05 * len(vals))], vals[int(0.95 * len(vals)) - 1])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--bootstrap", nargs="*", default=["shared", "shrink_cont"],
                    help="estimators to bootstrap over prompts (90%% intervals of cos_corr and scale_opt)")
    ap.add_argument("--out")
    args = ap.parse_args()
    rows, stats = load(args.files)
    rows = add_variants(rows, args.delta)
    table = summarize(rows)
    slots = sorted({s for s, _ in table})
    names = sorted({n for _, n in table}, key=lambda n: (n != "shared", n))
    sig = {s: table[(s, "shared")]["sigma"] for s in slots}
    print("slot  " + " ".join(f"{s:>7d}" for s in slots))
    print("sigma " + " ".join(f"{sig[s]:7.3f}" for s in slots))
    print("r_half" + " ".join(f"{table[(s, 'shared')]['r_half']:7.3f}" for s in slots))
    for metric in ("cos_corr", "mag_ratio", "scale_opt", "rel_mse", "rel_mse_opt", "cos_raw"):
        print(f"\n== {metric}")
        for n in names:
            vals = [table.get((s, n), {}).get(metric) for s in slots]
            print(f"{n:16s}" + " ".join(f"{v:7.3f}" if v is not None else "      -" for v in vals))
    lows = defaultdict(list)
    for st in stats:
        if "gt_low_share" in st:
            lows[st["slot"]].append((st["gt_low_share"], st["g_low_share"]))
    print("\n== low-frequency energy share (GT vs G)")
    print("GT    " + " ".join(f"{sum(a for a, _ in lows[s]) / len(lows[s]):7.3f}" for s in slots if lows[s]))
    print("G     " + " ".join(f"{sum(b for _, b in lows[s]) / len(lows[s]):7.3f}" for s in slots if lows[s]))
    for metric in ("cos_corr", "scale_opt", "mag_ratio"):
        if not args.bootstrap:
            break
        ci = bootstrap(rows, set(args.bootstrap), metric)
        print(f"\n== {metric}: 90% bootstrap interval over prompts")
        for n in args.bootstrap:
            print(f"{n:16s}" + " ".join(f"{ci[(s, n)][0]:7.3f}..{ci[(s, n)][1]:<7.3f}" if (s, n) in ci else "        -       "
                                        for s in slots))
            for s in slots:
                if (s, n) in ci and (s, n) in table:
                    table[(s, n)][f"{metric}_ci90"] = ci[(s, n)]
    if args.out:
        json.dump({f"{s}|{n}": v for (s, n), v in table.items()}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()

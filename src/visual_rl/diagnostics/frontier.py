"""Reward-matched comparison of held-out results along each run's checkpoint path.

Tags are <method>-s<seed>-<step> (heldout_eval JSONs; evaluation-EMA results, tagged ...-ema, are skipped). For every run the path base -> step 100 -> 200 ->
300 is linearly interpolated in the held-out PickScore gain, and each metric (diversity, CLIP diversity,
HPSv2.1, CLIPScore, drift) is read off at fixed gains. Methods are compared at equal reward instead of
equal steps; a run that never reaches a gain gets no value there. Seeds are averaged per method.

Usage: python -m visual_rl.diagnostics.frontier HELDOUT_DIR [...] --base base-clip.json --gains 2.0 2.2 2.4
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

METRICS = ("diversity", "clip_diversity", "hpsv2", "clipscore", "drift", "drift_low_frac")


def summary_value(summary, key):
    entry = summary.get(key)
    return None if entry is None else entry["mean"]


def interpolate(path, gain, key):
    """Value of `key` where the piecewise-linear path first reaches PickScore gain `gain`."""
    for (g0, m0), (g1, m1) in zip(path, path[1:]):
        if m0.get(key) is None or m1.get(key) is None:
            continue
        if (g0 - gain) * (g1 - gain) <= 0 and g1 != g0:
            w = (gain - g0) / (g1 - g0)
            return m0[key] + w * (m1[key] - m0[key])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--base", required=True, help="base held-out JSON (with every metric)")
    ap.add_argument("--gains", type=float, nargs="+", default=[2.0, 2.2, 2.4])
    ap.add_argument("--out")
    args = ap.parse_args()
    base = json.loads(Path(args.base).read_text())["summary"]
    base_point = {k: summary_value(base, k) for k in METRICS}
    base_point["drift"], base_point["drift_low_frac"] = 0.0, None
    runs = defaultdict(dict)
    for d in args.dirs:
        for p in Path(d).glob("*.json"):
            m = re.fullmatch(r"(.+)-s(\d+)-(\d+)", p.stem)
            if not m:
                continue
            s = json.loads(p.read_text())["summary"]
            point = {k: summary_value(s, k) for k in METRICS}
            # *_ema runs train identically; their live weights belong to the same method (EMA tags end in -ema)
            method = m.group(1).removesuffix("_ema")
            runs[(method, int(m.group(2)))][int(m.group(3))] = (s["pickscore"]["mean"] - base["pickscore"]["mean"],
                                                                point)
    table = defaultdict(lambda: defaultdict(list))
    for (method, seed), steps in sorted(runs.items()):
        path = [(0.0, base_point)] + [steps[k] for k in sorted(steps)]
        reach = max(g for g, _ in path)
        print(f"{method:16s} s{seed}  steps {sorted(steps)}  max gain {reach:+.2f}")
        for gain in args.gains:
            for key in METRICS:
                v = interpolate(path, gain, key)
                if v is not None:
                    table[(method, gain)][key].append(v)
    print("\nmetrics at matched held-out PickScore gain (mean over seeds that reach it; n = seeds)")
    print(f"{'method':16s} {'gain':>5s} {'n':>2s} " + " ".join(f"{k:>14s}" for k in METRICS))
    out = {}
    for (method, gain), vals in sorted(table.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        n = max(len(v) for v in vals.values())
        cells = []
        for key in METRICS:
            v = vals.get(key, [])
            cells.append(f"{sum(v) / len(v):14.4f}" if v else f"{'-':>14s}")
        print(f"{method:16s} {gain:5.2f} {n:2d} " + " ".join(cells))
        out[f"{method}|{gain}"] = {k: v for k, v in vals.items()}
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

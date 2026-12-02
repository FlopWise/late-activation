"""Reward-drift frontier of toy RL runs.

For every estimator, reports (median over seeds) the base-model log-likelihood and the
sample spread at the first evaluation where the mean reward reaches each threshold,
and the iteration at which it got there. Methods that keep pushing after the reward
saturates look bad on final-iteration drift; the frontier compares them at equal reward.

Usage: python -m toy.analyze_rl results/toy/rl_sigmoid_lr3e-4.json [--thresholds 0.7 0.8 0.9]
"""

import argparse
import json
import statistics


def first_crossing(curve, threshold):
    for point in curve:
        if point["reward"] >= threshold:
            return point
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--thresholds", type=float, nargs="+")
    args = ap.parse_args()
    for path in args.files:
        data = json.load(open(path))
        runs = data["runs"]
        start = runs[0]["curve"][0]["reward"]
        best = max(p["reward"] for r in runs for p in r["curve"])
        thresholds = args.thresholds or [start + f * (best - start) for f in (0.5, 0.75, 0.9)]
        print(f"== {path}  (reward {start:.3f} at init; thresholds {', '.join(f'{t:.3f}' for t in thresholds)})")
        print(f"{'estimator':10s} {'final R':>8s} " + " ".join(f"{'logp@' + format(t, '.2f'):>16s}" for t in thresholds)
              + "   (iter / spread at the first crossing; n = seeds reaching it)")
        modes = list(dict.fromkeys(r["mode"] for r in runs))
        for mode in modes:
            mine = [r for r in runs if r["mode"] == mode]
            final = statistics.median(r["curve"][-1]["reward"] for r in mine)
            cells, notes = [], []
            for t in thresholds:
                hits = [first_crossing(r["curve"], t) for r in mine]
                hits = [h for h in hits if h is not None]
                if not hits:
                    cells.append(f"{'-':>16s}")
                    notes.append("-")
                    continue
                logp = statistics.median(h["base_logp_median"] for h in hits)
                cells.append(f"{logp:16.1f}")
                notes.append(f"{statistics.median(h['iter'] for h in hits):.0f}/"
                             f"{statistics.median(h['spread'] for h in hits):.2f}/n{len(hits)}")
            print(f"{mode:10s} {final:8.3f} " + " ".join(cells) + "   " + "  ".join(notes))


if __name__ == "__main__":
    main()

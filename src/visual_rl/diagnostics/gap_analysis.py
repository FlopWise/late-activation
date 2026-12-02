"""Where does one method's held-out advantage over another come from? Per-prompt breakdown of heldout_eval JSONs.

Each group is a list of held-out JSON stems (seeds of one method at its equal-budget step); per-prompt values are
averaged over the group's runs. Reports, per group: quantiles of the per-prompt PickScore gain over the base, the
gain of the worst and best of a prompt's 4 samples, the within-prompt spread of PickScore, and how much latent /
CLIP diversity a prompt loses per unit of reward gained. For a pair of groups: the per-prompt difference split by
terciles of the base reward and of the prompt length, and its correlation with the base reward.

Usage: python -m visual_rl.diagnostics.gap_analysis HELDOUT_DIR --base base-clip \
           --group nft=nft-s42-150,nft-s43-150 --group art=art-s42-300 --pair nft:art
"""

import argparse
import json
from pathlib import Path

import numpy as np


def load(directory, stem):
    records = json.loads((Path(directory) / f"{stem}.json").read_text())["records"]
    return {r["prompt_index"]: r for r in records}


def per_prompt(runs, key, reduce=np.mean):
    """{prompt_index: value averaged over runs}, `reduce` applied to the 4 per-seed values first."""
    common = set.intersection(*(set(r) for r in runs))
    return {p: float(np.mean([reduce(np.asarray(r[p][key], dtype=float)) for r in runs])) for p in common}


def stats(x):
    x = np.asarray(x)
    return f"{x.mean():+.3f} ± {x.std(ddof=1) / np.sqrt(len(x)):.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--base", required=True, help="stem of the base model's held-out JSON")
    ap.add_argument("--group", action="append", required=True, help="name=stem,stem,...")
    ap.add_argument("--pair", action="append", default=[], help="a:b, report a - b per prompt")
    ap.add_argument("--out")
    args = ap.parse_args()
    base = load(args.dir, args.base)
    groups = {}
    for spec in args.group:
        name, stems = spec.split("=")
        groups[name] = [load(args.dir, s) for s in stems.split(",")]
    prompts = sorted(set(base).intersection(*(set(r) for g in groups.values() for r in g)))
    base_ps = {p: float(np.mean(base[p]["pickscore"])) for p in prompts}
    out = {}
    print(f"{len(prompts)} prompts; base PickScore {np.mean(list(base_ps.values())):.3f}")
    print(f"{'group':10s} {'gain':>16s} {'q10':>6s} {'q50':>6s} {'q90':>6s} {'%>0':>5s} {'worst4':>7s} {'best4':>7s}"
          f" {'spread':>7s} {'dDiv/dR':>8s} {'dCLIPdiv/dR':>11s}")
    base_min = {p: float(np.min(base[p]["pickscore"])) for p in prompts}
    base_max = {p: float(np.max(base[p]["pickscore"])) for p in prompts}
    base_spread = np.mean([np.std(base[p]["pickscore"]) for p in prompts])
    print(f"{'base':10s} {'':>16s} {'':>6s} {'':>6s} {'':>6s} {'':>5s} {'':>7s} {'':>7s} {base_spread:7.3f}")
    for name, runs in groups.items():
        ps = per_prompt(runs, "pickscore")
        gain = np.array([ps[p] - base_ps[p] for p in prompts])
        worst = np.mean([per_prompt(runs, "pickscore", np.min)[p] - base_min[p] for p in prompts])
        best = np.mean([per_prompt(runs, "pickscore", np.max)[p] - base_max[p] for p in prompts])
        spread = np.mean(list(per_prompt(runs, "pickscore", np.std).values()))
        div = np.array([np.mean([r[p]["diversity"] for r in runs]) - base[p]["diversity"] for p in prompts])
        cdiv = np.array([np.mean([r[p]["clip_diversity"] for r in runs]) - base[p]["clip_diversity"] for p in prompts])
        # per-prompt slope of diversity change on reward gain (through the origin: zero gain, zero change)
        slope = float(gain @ div / (gain @ gain))
        cslope = float(gain @ cdiv / (gain @ gain))
        q10, q50, q90 = np.quantile(gain, [0.1, 0.5, 0.9])
        print(f"{name:10s} {stats(gain):>16s} {q10:6.2f} {q50:6.2f} {q90:6.2f} {100 * np.mean(gain > 0):5.1f}"
              f" {worst:+7.3f} {best:+7.3f} {spread:7.3f} {slope:8.4f} {cslope:11.4f}")
        out[name] = {"gain": float(gain.mean()), "q10": float(q10), "q50": float(q50), "q90": float(q90),
                     "worst4": float(worst), "best4": float(best), "spread": float(spread),
                     "div_per_reward": slope, "clipdiv_per_reward": cslope}
    for spec in args.pair:
        a, b = spec.split(":")
        pa, pb = per_prompt(groups[a], "pickscore"), per_prompt(groups[b], "pickscore")
        d = np.array([pa[p] - pb[p] for p in prompts])
        br = np.array([base_ps[p] for p in prompts])
        length = np.array([len(base[p]["prompt"].split()) for p in prompts])
        print(f"\n{a} - {b}: PickScore {stats(d)}, {a} better on {100 * np.mean(d > 0):.0f}% of prompts,"
              f" corr with base reward {np.corrcoef(d, br)[0, 1]:+.2f}, with prompt length {np.corrcoef(d, length)[0, 1]:+.2f}")
        for label, key in (("base reward", br), ("prompt length", length)):
            edges = np.quantile(key, [1 / 3, 2 / 3])
            cells = []
            for lo, hi, tag in ((-np.inf, edges[0], "low"), (edges[0], edges[1], "mid"), (edges[1], np.inf, "high")):
                m = (key > lo) & (key <= hi)
                cells.append(f"{tag} {stats(d[m])}")
            print(f"  by {label:13s}: " + " | ".join(cells))
        for metric in ("hpsv2", "clipscore"):
            ma, mb = per_prompt(groups[a], metric), per_prompt(groups[b], metric)
            print(f"  {metric}: {stats([ma[p] - mb[p] for p in prompts])}")
        out[f"{a}-{b}"] = {"mean": float(d.mean()), "win": float(np.mean(d > 0)),
                           "corr_base": float(np.corrcoef(d, br)[0, 1])}
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

"""Table of held-out results (heldout_eval JSONs) against the base model, paired by prompt and seed.

Each row reports the mean held-out PickScore / HPSv2.1 / CLIPScore and the change from the base model
with a paired standard error (same prompts and noise), plus latent diversity and same-noise drift.
Tags follow <run>-<step>, e.g. art-s42-300.

Usage: python -m visual_rl.diagnostics.summarize_heldout RUNS/heldout/*.json [--out table.json]
"""

import argparse
import json
import math
from pathlib import Path

METRICS = ("pickscore", "hpsv2", "clipscore")


def per_sample(records, key):
    return [v for r in records for v in r[key]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--base", default=None, help="base JSON (default: base.json among the files)")
    ap.add_argument("--out")
    args = ap.parse_args()
    paths = [Path(f) for f in args.files]
    base_path = Path(args.base) if args.base else next(p for p in paths if p.stem == "base")
    base = json.loads(base_path.read_text())
    base_by = {r["prompt_index"]: r for r in base["records"]}
    rows = []
    for p in sorted(paths):
        if p == base_path:
            continue
        d = json.loads(p.read_text())
        recs = [r for r in d["records"] if r["prompt_index"] in base_by]
        row = {"tag": p.stem, "prompts": len(recs), "ema": d["summary"].get("ema")}
        for key in METRICS:
            diffs = [a - b for r in recs for a, b in zip(r[key], base_by[r["prompt_index"]][key])]
            mean = sum(diffs) / len(diffs)
            sd = math.sqrt(sum((x - mean) ** 2 for x in diffs) / (len(diffs) - 1))
            row[key] = d["summary"][key]["mean"]
            row[f"d_{key}"] = mean
            row[f"se_{key}"] = sd / math.sqrt(len(diffs))
        row["diversity"] = d["summary"]["diversity"]["mean"]
        row["clip_diversity"] = d["summary"].get("clip_diversity", {}).get("mean")
        row["drift"] = d["summary"].get("drift", {}).get("mean")
        row["drift_low"] = d["summary"].get("drift_low_frac", {}).get("mean")
        row["drift_high"] = d["summary"].get("drift_high_frac", {}).get("mean")
        rows.append(row)
    b = base["summary"]
    print(f"{'base':24s} pick {b['pickscore']['mean']:.3f}  hps {b['hpsv2']['mean']:.4f}  "
          f"clip {b['clipscore']['mean']:.3f}  div {b['diversity']['mean']:.3f}")
    print(f"{'tag':24s} {'pick':>7s} {'dPick':>13s} {'dHPS':>15s} {'dCLIP':>13s} {'div':>6s} {'drift':>6s} "
          f"{'low%':>5s} {'high%':>5s} {'cdiv':>6s}")
    for r in rows:
        drift = f"{r['drift']:.3f}" if r["drift"] is not None else "  -  "
        bands = (f"{100 * r['drift_low']:5.1f} {100 * r['drift_high']:5.1f}" if r["drift_low"] is not None
                 else "    -     -")
        print(f"{r['tag']:24s} {r['pickscore']:7.3f} {r['d_pickscore']:+.3f}±{r['se_pickscore']:.3f} "
              f"{r['d_hpsv2']:+.4f}±{r['se_hpsv2']:.4f} {r['d_clipscore']:+.3f}±{r['se_clipscore']:.3f} "
              f"{r['diversity']:6.3f} {drift:>6s} {bands} "
              f"{r['clip_diversity'] if r['clip_diversity'] is not None else float('nan'):6.3f}")
    if args.out:
        Path(args.out).write_text(json.dumps({"base": b, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()

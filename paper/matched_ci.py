"""Paired uncertainty of the matched-reward comparisons on paper-scale NFT (Sec. 6.2): late activation against each schedule
it is compared with in the text (tau = 0.96, or tau = 0.98 for the constant LoRA scale 0.9, which lies between the two in
reward), per training seed, paired over held-out prompts (same noise per prompt and seed). For every measure, the mean
difference (late activation minus the other schedule) with a 95% percentile bootstrap interval over prompts, and the share
of prompts on which late activation is ahead (higher, or lower for drift).

  $PY scripts/analysis/matched_ci.py $RUNS/heldout > matched_ci.json
"""
import json
import sys
from pathlib import Path

import numpy as np

H = Path(sys.argv[1])
SEEDS = (42, 43)
B = 10000
T96, T98 = "gate_full_nft-s{s}-500-0_0.96_1", "gate_full_nft-s{s}-500-0_0.98_1"
OTHERS = {  # 256 prompts x 4 seeds: name -> (late activation, other schedule)
    "velocity 0.75": (T96, "gate_full_nft-s{s}-500-0_1_0.75"),
    "early stop 200": (T96, "full_nft-s{s}-200"),
    "AIG-u 0.25": (T96, "gate_full_nft-s{s}-500-aigu_0.25"),
    "LoRA s 0.9 (vs tau 0.98)": (T98, "gate_full_nft-s{s}-500-lora_0_1_0.9"),
    "LoRA AIG-u 0.25": (T96, "gate_full_nft-s{s}-500-lora_aigu_0.25"),
}
OTHERS16 = {  # 64 prompts x 16 seeds
    "velocity 0.75": ("s16_" + T96, "s16_gate_full_nft-s{s}-500-0_1_0.75"),
    "AIG-u 0.25": ("s16_" + T96, "s16_gate_full_nft-s{s}-500-aigu_0.25"),
    "LoRA AIG-u 0.25": ("s16_" + T96, "s16_gate_full_nft-s{s}-500-lora_aigu_0.25"),
}
MEASURES = ("pickscore", "clip_diversity", "diversity", "drift")
MEASURES16 = ("pickscore", "diversity", "clip_diversity", "dino_diversity", "clip_vendi", "dino_vendi")
LOWER_BETTER = {"drift"}


def per_prompt(tag, measures):
    records = json.loads((H / f"{tag}.json").read_text())["records"]
    out = {}
    for r in records:
        out[r["prompt_index"]] = {m: float(np.mean(r[m])) for m in measures if m in r}
    return out


def compare(ours, other, measures, rng):
    keys = sorted(set(ours) & set(other))
    res = {"prompts": len(keys)}
    for m in measures:
        if not all(m in ours[k] and m in other[k] for k in keys):
            continue
        d = np.array([ours[k][m] - other[k][m] for k in keys])
        boot = d[rng.integers(0, len(d), size=(B, len(d)))].mean(1)
        ahead = float(np.mean(d < 0 if m in LOWER_BETTER else d > 0))
        res[m] = {"diff": float(d.mean()), "lo": float(np.percentile(boot, 2.5)), "hi": float(np.percentile(boot, 97.5)),
                  "ours": float(np.mean([ours[k][m] for k in keys])), "other": float(np.mean([other[k][m] for k in keys])),
                  "ahead": ahead}
    return res


rng = np.random.default_rng(0)
out = {}
for label, table, measures in (("4 seeds", OTHERS, MEASURES), ("16 seeds", OTHERS16, MEASURES16)):
    out[label] = {}
    for name, (ours_tag, tag) in table.items():
        out[label][name] = {}
        for s in SEEDS:
            try:
                ours, other = per_prompt(ours_tag.format(s=s), measures), per_prompt(tag.format(s=s), measures)
            except FileNotFoundError as e:
                out[label][name][f"s{s}"] = f"missing {Path(e.filename).name}"
                continue
            out[label][name][f"s{s}"] = compare(ours, other, measures, rng)
print(json.dumps(out, indent=1))

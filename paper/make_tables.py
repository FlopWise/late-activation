"""Write the SD3.5-M held-out tables of the paper from results/heldout/*.summary.json.

Tags are <cluster>-<method>-s<seed>-<rollout or step>[-ema]. NFT-family and Flow-GRPO-Fast rows use evaluation-EMA weights,
ART-family rows live weights, as in their papers; older NFT tags without a suffix are live weights, so the choice reads
each summary's "ema" field, not the tag. A table never mixes clusters: a seed on another cluster is another draw.
Usage (from the repository root): python3 paper/make_tables.py
"""

import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "heldout"
OUT = ROOT / "paper" / "tables"

COLUMNS = (("pickscore", r"$\Delta$PickScore", 3), ("hpsv2", "HPSv2.1", 3), ("clipscore", "CLIPScore", 2),
           ("diversity", "Div.\\ latent", 3), ("clip_diversity", "Div.\\ CLIP", 3), ("drift", "Drift", 3))
EMA_METHODS = ("nft", "full_nft", "fast", "hps_nft", "ocr_nft")


def load(cluster):
    """{(method, seed, point): summary} with the weights each method is reported under."""
    out = {}
    for p in sorted(RESULTS.glob(f"{cluster}-*.summary.json")):
        m = re.fullmatch(rf"{cluster}-(.+)-s(\d+)-(\d+)(-ema)?\.summary", p.name.removesuffix(".json"))
        if not m:
            continue
        method, seed, point = m.group(1).removesuffix("_ema"), int(m.group(2)), int(m.group(3))
        summary = json.loads(p.read_text())
        wants_ema = method.startswith(EMA_METHODS)
        if bool(summary.get("ema")) == wants_ema:
            out[(method, seed, point)] = summary
    return out


def stat(values):
    n = len(values)
    mean = sum(values) / n
    se = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1) / n) if n > 1 else None
    return mean, se


def cell(values, digits):
    if not values:
        return "--"
    mean, se = stat(values)
    return f"${mean:.{digits}f}$" if se is None else f"${mean:.{digits}f}_{{\\pm {se:.{digits}f}}}$"


def row(results, base, method, point, seeds):
    have = [s for s in seeds if (method, s, point) in results]
    vals = {k: [results[(method, s, point)][k]["mean"] for s in have if k in results[(method, s, point)]]
            for k, _, _ in COLUMNS}
    vals["pickscore"] = [v - base for v in vals["pickscore"]]
    return len(have), " & ".join(cell(vals[k], d) for k, _, d in COLUMNS)


def header(first):
    return [r"\begin{tabular}{l" + ("l" if first else "") + "c" + "c" * len(COLUMNS) + "}", r"\toprule",
            (f"{first} & " if first else "") + "Method & $n$ & " + " & ".join(c[1] for c in COLUMNS) + r" \\", r"\midrule"]


def paper_scale(results, base):
    lines = header("Rollouts")
    for rollouts in (200, 300, 400, 500):
        for i, (method, label) in enumerate((("full_nft", "DiffusionNFT (EMA)"), ("full_art_rn", "Renoised ART"),
                                             ("full_art", "ART"))):
            n, cells = row(results, base, method, rollouts, (42, 43))
            lines.append(f"{rollouts if i == 0 else ''} & {label} & {n} & {cells}" + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    return "\n".join(lines + [r"\end{tabular}"])


def small_budget(results, base):
    rows = (("nft", "DiffusionNFT (EMA)", 150), ("fast", "Flow-GRPO-Fast (EMA)", 300),
            ("art_lr15e5", "ART", 300), ("flash", r"ART-Flash, lr $3\times10^{-4}$", 300),
            ("art_rn_lr15e5", "Renoised ART", 300), ("shrink_lr15e5", "Statewise shrinkage", 300),
            ("schedule_lr15e5", "Statewise schedule", 300), ("spectral_lr15e5", "Wiener filter", 300))
    lines = header("")
    for method, label, step in rows:
        n, cells = row(results, base, method, step, (42, 43, 44))
        lines.append(f"{label} & {n} & {cells}" + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"])


def long_horizon(results, base):
    rows = (("nft", "DiffusionNFT (EMA)"), ("nft_sbfit_mid", "NFT + state baseline"),
            ("nft_sbfit_lr45e5", r"NFT + state baseline, lr $4.5\times10^{-4}$"),
            ("nft_lr45e5", r"DiffusionNFT, lr $4.5\times10^{-4}$"))
    lines = header("")
    for method, label in rows:
        n, cells = row(results, base, method, 300, (42, 43, 44))
        lines.append(f"{label} & {n} & {cells}" + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"])


def screen(results, base):
    rows = (("nft", "DiffusionNFT (EMA)", (42, 43, 44, 45)), ("nft_ct", "Continuous times", (42, 43)),
            ("nft_k24", r"$K = 24$", (42, 43)), ("nft_replay4", "Endpoint replay", (42, 43)),
            ("nft_sbfit_auto", "State baseline, automatic mask", (42, 43)), (r"nft_beta05", r"$\beta = 0.5$", (42, 43)),
            ("nft_beta2", r"$\beta = 2$", (42, 43)))
    lines = header("Rollouts")
    for point in (200, 300):
        for i, (method, label, seeds) in enumerate(rows):
            n, cells = row(results, base, method, point, seeds)
            lines.append(f"{point if i == 0 else ''} & {label} & {n} & {cells}" + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    return "\n".join(lines + [r"\end{tabular}"])


def gate_summary(cluster, tag):
    path = RESULTS / f"{cluster}-{tag}.summary.json"
    return json.loads(path.read_text()) if path.exists() else None


def mean_metrics(tags, base, cluster="h100", keys=tuple(k for k, _, _ in COLUMNS)):
    runs = [r for r in (gate_summary(cluster, t) for t in tags) if r]
    if not runs:
        return None
    out = {k: sum(r[k]["mean"] for r in runs) / len(runs) for k in keys if all(k in r for r in runs)}
    out["pickscore"] -= base
    out["n"] = len(runs)
    return out


def attribution(base):
    """NFT at paper scale, rollout 500, by the noise levels where the adapter acts (three seeds; the comparisons between
    schedules elsewhere use seeds 42 and 43, on which every schedule was run)."""
    rows = (("Full path", None), (r"$t \le 0.98$", "0_0.98_1"), (r"$t \le 0.96$", "0_0.96_1"), (r"$t \le 0.93$", "0_0.93_1"),
            (r"$t \le 0.90$", "0_0.9_1"), (r"$t \le 0.85$", "0_0.85_1"), (r"$t \le 0.70$", "0_0.7_1"), (r"$t \le 0.50$", "0_0.5_1"),
            (r"$t \ge 0.50$", "0.5_1_1"), (r"$t \ge 0.70$", "0.7_1_1"), (r"$t \ge 0.85$", "0.85_1_1"))
    keys = ("pickscore", "hpsv2", "clipscore", "diversity", "clip_diversity", "drift")
    head = (r"Adapter on", r"$\Delta$Pick", "HPS", "CLIP", "Div.\\ lat.", "Div.\\ CLIP", "Drift")
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule", " & ".join(head) + r" \\", r"\midrule"]
    digits = dict(pickscore=2, hpsv2=3, clipscore=2, diversity=3, clip_diversity=3, drift=3)
    m = mean_metrics(["dino_base"], base)
    lines += ["Base model & " + " & ".join(f"{m[k]:.{digits[k]}f}" for k in keys) + r" \\", r"\midrule"]
    for label, gate in rows:
        tags = [f"full_nft-s{s}-500" if gate is None else f"gate_full_nft-s{s}-500-{gate}" for s in (42, 43, 44)]
        m = mean_metrics(tags, base)
        lines.append(label + " & " + " & ".join(f"{m[k]:.{digits[k]}f}" for k in keys) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"])


def aig_definitions(base):
    """AIG with t as the noise level and as the fraction of sampling steps (AIG-u), against late activation at about the
    same reward: paper-scale NFT, rollout 500, two seeds. Times are from the latency run where that schedule was timed."""
    # label, tag suffix of the held-out run, gate name in the latency run (None: not timed)
    rows = ((r"\emph{AIG, $t$ = noise level}", None, None), (r"AIG, $p = 0.25$", "aig_0.25", None),
            (r"AIG, $p = 0.5$", "aig_0.5", None), (r"\emph{AIG-u, $t$ = fraction of steps}", None, None),
            (r"AIG-u, $p = 0.25$", "aigu_0.25", "aigu:0.25"), (r"AIG-u, $p = 0.5$", "aigu_0.5", None),
            (r"\emph{Late activation}", None, None), (r"$\tau = 0.96$", "0_0.96_1", "0:0.96:1"),
            (r"$\tau = 0.93$", "0_0.93_1", None), (r"$\tau = 0.90$", "0_0.9_1", None), (r"$\tau = 0.85$", "0_0.85_1", "0:0.85:1"))
    timed = json.loads((ROOT / "results" / "latency" / "nft-s42-500-all.json").read_text())["results"]
    keys = ("pickscore", "hpsv2", "diversity", "clip_diversity", "dino_diversity", "drift")
    digits = dict(pickscore=2, hpsv2=3, diversity=3, clip_diversity=3, dino_diversity=3, drift=3)
    lines = [r"\begin{tabular}{lrrrrrrr}", r"\toprule", r" & & & \multicolumn{3}{c}{Diversity} & & \\",
             r"\cmidrule(lr){4-6}", r"Sampling & $\Delta$Pick & HPS & Lat. & CLIP & DINO & Drift & ms \\", r"\midrule"]
    for label, gate, latency_gate in rows:
        if gate is None:
            lines.append(r"\multicolumn{8}{l}{" + label + r"} \\")
            continue
        # DINO diversity of the late-activation points was computed in a separate pass with the same noise
        prefix = "dino_gate_full_nft" if gate.startswith("0_") and gate != "0_0.9_1" else "gate_full_nft"
        m = mean_metrics([f"{prefix}-s{s}-500-{gate}" for s in (42, 43)], base, keys=keys)
        cells = [f"{m[k]:.{digits[k]}f}" if k in m else "--" for k in keys]
        ms = f"{1000 * timed[latency_gate]['seconds_per_image']:.0f}" if latency_gate else "--"
        lines.append(f"{label} & " + " & ".join(cells) + f" & {ms}" + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"])


def across(base_pick):
    """Share of the full-path gain kept, and the change in diversity and drift, at two activation thresholds."""
    # label, tag prefix of the plain run, tag prefix of the gated runs, point, seeds, reward key, diversity key
    rows = (("NFT, PickScore, paper", "full_nft", "gate_full_nft", 500, (42, 43, 44), "pickscore", "clip_diversity"),
            ("NFT, PickScore, small", "nft", "gate_nft", 300, (42, 43, 44), "pickscore", "clip_diversity"),
            ("NFT, HPSv2.1, small", "hps_nft", "gate_hps_nft", 300, (42, 43), "hpsv2", "clip_diversity"),
            ("NFT, OCR, small$^\\dagger$", "ocr_nft", "gate_ocr_nft", 300, (42, 43), "ocr", "diversity"),
            ("ART, PickScore, paper", "full_art", "gate_full_art", 500, (42, 43), "pickscore", "clip_diversity"),
            ("Renoised ART, paper", "full_art_rn", "gate_full_art_rn", 500, (42, 43), "pickscore", "clip_diversity"),
            ("Flow-GRPO-Fast, small", "fast", "gate_fast", 300, (42,), "pickscore", "clip_diversity"),
            ("Flow-GRPO, released$^\\ddagger$", "flowgrpo_official", "gate_flowgrpo_official", None, (None,), "pickscore",
             "clip_diversity"))
    lines = [r"\begin{tabular}{lcrrrrrr}", r"\toprule",
             r" & & \multicolumn{3}{c}{$t \le 0.96$} & \multicolumn{3}{c}{$t \le 0.93$} \\",
             r"\cmidrule(lr){3-5} \cmidrule(lr){6-8}",
             r"Method, reward, scale & $n$ & Gain & Div. & Drift & Gain & Div. & Drift \\", r"\midrule"]
    for label, plain, gated, point, seeds, reward, div in rows:
        # the released Flow-GRPO adapter has no seed or EMA; it is sampled with CFG 4.5 like the base model it is compared to
        released = point is None
        base_tag = "base-cfg4.5" if released else "ocr_base" if reward == "ocr" else "base"
        base_run = gate_summary("h100", base_tag)[reward]["mean"]
        def plain_run(s):
            if released:
                return gate_summary("h100", f"{plain}-cfg4.5")
            for tag in (f"{plain}-s{s}-{point}-ema", f"{plain}-s{s}-{point}"):
                r = gate_summary("h100", tag)
                if r and (r.get("ema") or "art" in plain):
                    return r
                if r and plain == "hps_nft":
                    return r
                if r and plain == "ocr_nft":
                    return r
            return None
        p = [plain_run(s) for s in seeds]
        gain = sum(r[reward]["mean"] for r in p) / len(p) - base_run
        pdiv = sum(r[div]["mean"] for r in p) / len(p)
        pdrift = (sum(r["drift"]["mean"] for r in p) / len(p)) if all("drift" in r for r in p) else None
        cells = []
        for g in ("0_0.96_1", "0_0.93_1"):
            r = [gate_summary("h100", f"{gated}-{g}-cfg4.5" if released else f"{gated}-s{s}-{point}-{g}") for s in seeds]
            kept = (sum(x[reward]["mean"] for x in r) / len(r) - base_run) / gain
            d = sum(x[div]["mean"] for x in r) / len(r) / pdiv - 1
            cells.append(f"{100 * kept:.0f}\\% & ${100 * d:+.0f}\\%$")
            if pdrift is not None:
                cells[-1] += f" & ${100 * (sum(x['drift']['mean'] for x in r) / len(r) / pdrift - 1):+.0f}\\%$"
            else:
                cells[-1] += " & --"
        lines.append(f"{label} & {len(seeds)} & " + " & ".join(cells) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"])


def diagnostics():
    d = json.loads((ROOT / "results" / "training_diagnostics.json").read_text())
    runs, base = d["runs"], d["base"]
    rows = (("NFT", ("nft-s42", "nft-s43"), "all", "all", "all"),
            ("Tilt only at $t > 0.85$", ("nft_highonly-s42",), "all", "all", "$t > 0.85$"),
            ("Rollouts gated at 0.96", ("nft_rg96-s42",), r"$t \le 0.96$", "all", "all"),
            ("Rollouts gated at 0.85", ("nft_rg85-s42",), r"$t \le 0.85$", "all", "all"),
            ("Tilt only at $t \\le 0.85$", ("nft_lowonly-s42",), "all", "all", r"$t \le 0.85$"),
            ("Interval $[0, 0.85]$", ("nft_i0_85-s42", "nft_i0_85-s43"), r"$t \le 0.85$", r"$t \le 0.85$", r"$t \le 0.85$"),
            ("Interval $[0.3, 0.85]$", ("nft_i30_85-s42", "nft_i30_85-s43"), r"$[0.3, 0.85]$", r"$[0.3, 0.85]$", r"$[0.3, 0.85]$"),
            ("Interval, lr $10^{-4}$", ("nft_i0_85_lr1e4-s42",), r"$t \le 0.85$", r"$t \le 0.85$", r"$t \le 0.85$"),
            ("Interval, state baseline", ("nft_i0_85_sb-s42",), r"$t \le 0.85$", r"$t \le 0.85$", r"$t \le 0.85$"),
            ("ART", ("art_lr15e5-s42",), "all", "visited", "all"),
            ("ART, interval", ("art_i0_85-s42",), r"$t \le 0.85$", "visited", r"$t \le 0.85$"))
    lines = [r"\begin{tabular}{llllr}", r"\toprule", r"Variant & Adapter in rollouts & Trained states & Reward tilt & Eval \\", r"\midrule",
             rf"Base model & -- & -- & -- & {base:.3f} \\"]
    for label, tags, roll, train, tilt in rows:
        values = [runs[t] for t in tags]
        lines.append(f"{label} & {roll} & {train} & {tilt} & {sum(values) / len(values):.3f}" + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"])


def recipe(base, taus=(0.98, 0.96)):
    """NFT at four values of beta, with and without late activation on the same checkpoints, small scale, one cluster
    (B200), rollout 300. The main paper shows taus 0.98 and 0.96, the supplement every tau that was evaluated."""
    groups = ((r"$\beta = 1$", "nft", (42, 43, 44, 45)), (r"$\beta = 0.5$", "nft_beta05", (42, 43, 44, 45)),
              (r"$\beta = 0.25$", "nft_beta025", (42, 43)), (r"$\beta = 2$", "nft_beta2", (42, 43)))
    keys = ("pickscore", "hpsv2", "clipscore", "diversity", "clip_diversity", "drift")
    digits = dict(pickscore=3, hpsv2=3, clipscore=2, diversity=3, clip_diversity=3, drift=3)
    lines = [r"\begin{tabular}{llcrrrrrr}", r"\toprule",
             r" & Sampling & $n$ & $\Delta$Pick & HPS & CLIP & Div. lat. & Div. CLIP & Drift \\", r"\midrule"]
    for group, run, seeds in groups:
        for tau in (None, *taus):
            tags = [f"{run}-s{s}-300" if tau is None else f"gate_{run}-s{s}-300-0_{tau}_1" for s in seeds]
            m = mean_metrics(tags, base, "b200")
            if m is None:
                continue
            # late activation acts on the full-path checkpoints of its group, so every row of a group has their seeds
            assert m["n"] == len(seeds), (run, tau, m["n"])
            label = "Full path" if tau is None else f"$\\tau = {tau}$"
            lines.append(f"{group if tau is None else ''} & {label} & {m['n']} & "
                         + " & ".join(f"{m[k]:.{digits[k]}f}" for k in keys) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"])


def rollout_gating(base):
    """Rollout-gated NFT against late activation on plain NFT, small scale, one cluster (H100)."""
    rows = (("NFT, full path", 300, ["nft-s42-300-ema", "nft-s43-300-ema", "nft-s44-300-ema", "nft-s45-300", "nft-s46-300"]),
            (r"NFT, $\tau = 0.98$", 300, [f"gate_nft-s{s}-300-0_0.98_1" for s in (42, 43, 44, 45, 46)]),
            (r"NFT, $\tau = 0.96$", 300, [f"gate_nft-s{s}-300-0_0.96_1" for s in (42, 43, 44, 45, 46)]),
            (r"Rollouts gated, $\tau = 0.96$", 150, [f"nft_rg96-s{s}-150" for s in (42, 43, 44)]),
            ("", 200, [f"nft_rg96-s{s}-200" for s in (42, 43, 44)]),
            ("", 300, [f"nft_rg96-s{s}-300" for s in (42, 43, 44)]))
    keys = ("pickscore", "hpsv2", "diversity", "clip_diversity", "drift")
    digits = dict(pickscore=3, hpsv2=3, diversity=3, clip_diversity=3, drift=3)
    lines = [r"\begin{tabular}{lccrrrrr}", r"\toprule",
             r"Run & Rollouts & $n$ & $\Delta$Pick & HPS & Div. lat. & Div. CLIP & Drift \\", r"\midrule"]
    for label, point, tags in rows:
        runs = [r for r in (gate_summary("h100", t) for t in tags) if r and (r.get("ema") or "gate" in tags[0] or "rg96" in tags[0])]
        m = {k: sum(r[k]["mean"] for r in runs) / len(runs) for k in keys}
        m["pickscore"] -= base
        lines.append(f"{label} & {point} & {len(runs)} & " + " & ".join(f"{m[k]:.{digits[k]}f}" for k in keys) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"])


def perceptual16():
    """Paper-scale NFT at rollout 500 with 16 seeds for each of 64 held-out prompts, by inference schedule; the last two
    rows scale the LoRA weights instead of the velocity."""
    rows = (("Base model", None), ("Full path", ""), (r"$\tau = 0.98$", "0_0.98_1"), (r"$\tau = 0.96$", "0_0.96_1"),
            (r"$\tau = 0.93$", "0_0.93_1"), (r"$\tau = 0.85$", "0_0.85_1"), (r"AIG-u, $p = 0.25$", "aigu_0.25"),
            (r"AIG-u, $p = 0.5$", "aigu_0.5"), (r"Weight $0.75$", "0_1_0.75"), (r"Weight $0.5$", "0_1_0.5"),
            (r"LoRA scale $0.75$", "lora_0_1_0.75"), (r"AIG-u on LoRA, $p = 0.25$", "lora_aigu_0.25"))
    keys = ("pickscore", "diversity", "clip_diversity", "dino_diversity", "clip_vendi", "dino_vendi")
    digits = dict(pickscore=3, diversity=3, clip_diversity=3, dino_diversity=3, clip_vendi=2, dino_vendi=2)
    base = gate_summary("h100", "s16_base")
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r" & & \multicolumn{3}{c}{Diversity} & \multicolumn{2}{c}{Vendi} \\",
             r"\cmidrule(lr){3-5} \cmidrule(lr){6-7}",
             r"Sampling & $\Delta$Pick & Lat. & CLIP & DINO & CLIP & DINO \\", r"\midrule"]
    for label, gate in rows:
        if gate is None:
            m = {k: base[k]["mean"] for k in keys}
            m["pickscore"] = 0.0
        else:
            tags = [f"s16_full_nft-s{s}-500" if not gate else f"s16_gate_full_nft-s{s}-500-{gate}" for s in (42, 43)]
            m = mean_metrics(tags, base["pickscore"]["mean"], keys=keys)
        lines.append(label + " & " + " & ".join(f"{m[k]:.{digits[k]}f}" for k in keys) + r" \\")
        if gate in (None, "0_0.85_1", "0_1_0.5"):
            lines.append(r"\midrule")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"])


def hps_recipe(base):
    """NFT tuned on HPSv2.1 at beta 1 and 0.5, with late activation, small scale, two seeds, rollout 300."""
    rows = ((r"$\beta = 1$", "Full path", "hps_nft-s{}-300"), ("", r"$\tau = 0.96$", "gate_hps_nft-s{}-300-0_0.96_1"),
            ("", r"$\tau = 0.93$", "gate_hps_nft-s{}-300-0_0.93_1"), ("", r"$\tau = 0.85$", "gate_hps_nft-s{}-300-0_0.85_1"),
            (r"$\beta = 0.5$", "Full path", "hps_nft_beta05-s{}-300"), ("", r"$\tau = 0.98$", "gate_hps_nft_beta05-s{}-300-0_0.98_1"),
            ("", r"$\tau = 0.96$", "gate_hps_nft_beta05-s{}-300-0_0.96_1"), ("", r"$\tau = 0.93$", "gate_hps_nft_beta05-s{}-300-0_0.93_1"))
    keys = ("hpsv2", "pickscore", "clipscore", "diversity", "clip_diversity", "drift")
    digits = dict(hpsv2=4, pickscore=3, clipscore=2, diversity=3, clip_diversity=3, drift=3)
    lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r" & Sampling & HPS & $\Delta$Pick & CLIP & Div.\ lat. & Div.\ CLIP & Drift \\", r"\midrule"]
    for group, label, tag in rows:
        m = mean_metrics([tag.format(s) for s in (42, 43)], base, keys=keys)
        lines.append(f"{group} & {label} & " + " & ".join(f"{m[k]:.{digits[k]}f}" for k in keys) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"])



def cfg_attribution():
    """Late activation with classifier-free guidance at sampling (scale 4.5) on the paper-scale NFT adapters, which were
    trained without it; drift is against the base model sampled with the same guidance. Two seeds, rollout 500."""
    keys = ("pickscore", "hpsv2", "clipscore", "diversity", "clip_diversity", "drift")
    digits = dict(pickscore=2, hpsv2=4, clipscore=2, diversity=3, clip_diversity=3, drift=3)
    lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r" & Sampling & PickScore & HPS & CLIP & Div.\ lat. & Div.\ CLIP & Drift \\", r"\midrule"]
    for group, suffix, base_tag in (("No CFG", "", "base-clip"), ("CFG 4.5", "-cfg4.5", "base-cfg4.5")):
        rows = (("Base model", [base_tag]), ("Full path", [f"full_nft-s{s}-500{suffix}" for s in (42, 43)]),
                (r"$\tau = 0.96$", [f"gate_full_nft-s{s}-500-0_0.96_1{suffix}" for s in (42, 43)]),
                (r"$\tau = 0.85$", [f"gate_full_nft-s{s}-500-0_0.85_1{suffix}" for s in (42, 43)]))
        for i, (label, tags) in enumerate(rows):
            m = mean_metrics(tags, 0.0, keys=keys)
            cells = [f"{m[k]:.{digits[k]}f}" if k in m else "0.000" for k in keys]  # the base model has no drift from itself
            lines.append(f"{group if i == 0 else ''} & {label} & " + " & ".join(cells) + r" \\")
        if suffix == "":
            lines.append(r"\midrule")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"])


def divergence_bands():
    """Direct, transport and total latent-entropy change of paper-scale adapters at rollout 500, by noise band (nats)."""
    div = ROOT / "results" / "divergence"
    base_path = json.loads((div / "full_nft-s42-500-basepath.json").read_text())["base"]["mean"]
    bands = ((0.96, 1.01), (0.85, 0.96), (0.5, 0.85), (0.0, 0.5))
    lines = [r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"Run & Term & $t > 0.96$ & $0.85$--$0.96$ & $0.5$--$0.85$ & $t \le 0.5$ & Total \\", r"\midrule"]
    for label, name in (("NFT, seed 42", "full_nft-s42-500"), ("NFT, seed 43", "full_nft-s43-500"),
                        ("ART, seed 42", "full_art-s42-500"), ("ART, seed 43", "full_art-s43-500")):
        d = json.loads((div / f"{name}.json").read_text())
        terms = (("Direct", [m * h for m, h in zip(d["displacement"]["mean"], d["dt"])]),
                 ("Transport", [-(b - bb) * h for b, bb, h in zip(d["base"]["mean"], base_path, d["dt"])]),
                 ("Total", [-(u - bb) * h for u, bb, h in zip(d["tuned"]["mean"], base_path, d["dt"])]))
        for i, (term, per_step) in enumerate(terms):
            cells = [sum(v for v, t in zip(per_step, d["t"]) if lo < t <= hi) for lo, hi in bands] + [sum(per_step)]
            lines.append((label if i == 0 else "") + f" & {term} & " + " & ".join(f"${c:+.0f}$" for c in cells) + r" \\")
        if name != "full_art-s43-500":
            lines.append(r"\midrule")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"])


def divergence_check():
    """Entropy budget of paper-scale NFT and ART seed 42 at rollout 500 on 16 of the 32 prompts, under other estimator
    settings: direct term, total change and the total's share below t = 0.5 (nats)."""
    div = ROOT / "results" / "divergence" / "check"
    settings = ((r"$\epsilon = 0.05$, 2 probes, 40 steps", "default"), (r"$\epsilon = 0.025$", "eps0.025"),
                (r"$\epsilon = 0.1$", "eps0.1"), ("8 probes", "probes8"), ("80 steps", "steps80"))
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Setting & NFT direct & NFT total & below $0.5$ & ART direct & ART total \\", r"\midrule"]

    def budget(run, setting):
        path = div / f"{run}-{setting}.json"
        if not path.exists():
            return None
        d = json.loads(path.read_text())
        base_path = json.loads((div / f"base-{setting}.json").read_text())["base"]["mean"]
        direct = sum(m * h for m, h in zip(d["displacement"]["mean"], d["dt"]))
        total = [-(u - b) * h for u, b, h in zip(d["tuned"]["mean"], base_path, d["dt"])]
        return direct, sum(total), sum(v for v, t in zip(total, d["t"]) if t <= 0.5) / sum(total)

    for label, setting in settings:
        nft, art = budget("nft", setting), budget("art", setting)
        cells = [f"${nft[0]:+.0f}$", f"${nft[1]:+.0f}$", f"${100 * nft[2]:.1f}\\%$"]
        cells += [f"${art[0]:+.0f}$", f"${art[1]:+.0f}$"] if art else ["--", "--"]
        lines.append(label + " & " + " & ".join(cells) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"])


def perceptual16_matched():
    """Table 2 of the main paper: the 16-seed evaluation of perceptual16, restricted to the schedules at about the reward
    of tau = 0.96, with network evaluations per step and the highest diversity among them in bold (ties at the printed
    precision are all bold); tau = 0.85 shows the far end. All schedules are in the supplement (perceptual16)."""
    groups = ((("Base model", None, 1), ("NFT, full path", "", 1)),
              ((r"Ours, $\tau = 0.96$", "0_0.96_1", 1), (r"AIG-u, $p = 0.25$", "aigu_0.25", 2),
               (r"Velocity weight $0.75$", "0_1_0.75", 2), (r"LoRA scale $0.75$", "lora_0_1_0.75", 1),
               (r"AIG-u on LoRA, $p = 0.25$", "lora_aigu_0.25", 1)),
              ((r"Ours, $\tau = 0.85$", "0_0.85_1", 1),))
    keys = ("pickscore", "diversity", "clip_diversity", "dino_diversity", "clip_vendi", "dino_vendi")
    digits = dict(pickscore=2, diversity=3, clip_diversity=3, dino_diversity=3, clip_vendi=2, dino_vendi=2)
    base = gate_summary("h100", "s16_base")
    lines = [r"\begin{tabular}{lcrrrrrr}", r"\toprule",
             r" & & & \multicolumn{3}{c}{Diversity} & \multicolumn{2}{c}{Vendi} \\",
             r"\cmidrule(lr){4-6} \cmidrule(lr){7-8}",
             r"Sampling & Passes & $\Delta$Pick & Lat. & CLIP & DINO & CLIP & DINO \\", r"\midrule"]
    for g, group in enumerate(groups):
        rows = []
        for label, gate, passes in group:
            if gate is None:
                m = {k: base[k]["mean"] for k in keys}
                m["pickscore"] = 0.0
            else:
                tags = [f"s16_full_nft-s{s}-500" if not gate else f"s16_gate_full_nft-s{s}-500-{gate}" for s in (42, 43)]
                m = mean_metrics(tags, base["pickscore"]["mean"], keys=keys)
            rows.append((label, passes, {k: f"{m[k]:.{digits[k]}f}" for k in keys}))
        best = {k: max(float(r[2][k]) for r in rows) for k in keys[1:]} if g == 1 else {}
        for label, passes, cells in rows:
            out = [rf"\textbf{{{cells[k]}}}" if k in best and float(cells[k]) == best[k] else cells[k] for k in keys]
            lines.append(f"{label} & {passes} & " + " & ".join(out) + r" \\")
        if g < len(groups) - 1:
            lines.append(r"\midrule")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"])


def latency():
    """Sampling cost per image on one H100, 40-step ODE only, paper-scale NFT seed 42 at rollout 500 (second of two rounds
    over all schedules, 8 prompts x 4 seeds each). Late activation runs as in the paper (adapter disabled through PEFT
    above tau) and with the adapter merged once at tau (merge+: precomputed merged weights swapped in at tau)."""
    res = json.loads((ROOT / "results" / "latency" / "nft-s42-500-all.json").read_text())["results"]
    rows = (("Adapter merged into the weights", "merged"), ("Adapter on the full path", "full"),
            ("Base model (adapter disabled)", "base"), (r"Late activation, $\tau = 0.98$", "0:0.98:1"),
            (r"Late activation, $\tau = 0.96$", "0:0.96:1"), (r"Late activation, $\tau = 0.85$", "0:0.85:1"),
            (r"\quad merged at $\tau = 0.98$", "merge+0:0.98:1"), (r"\quad merged at $\tau = 0.96$", "merge+0:0.96:1"),
            (r"\quad merged at $\tau = 0.85$", "merge+0:0.85:1"),
            ("Velocity weight $0.75$", "0:1:0.75"), (r"AIG-u, $p = 0.25$", "aigu:0.25"),
            (r"Ramp $0.93$--$0.99$", "ramp:0.93:0.99"), ("LoRA scale $0.75$", "lora+0:1:0.75"),
            (r"AIG-u on LoRA scale, $p = 0.25$", "lora+aigu:0.25"))
    ref = res["0:0.96:1"]["seconds_per_image"]
    lines = [r"\begin{tabular}{lrrr}", r"\toprule", r"Sampling & Evaluations / step & ms / image & vs.\ $\tau = 0.96$ \\",
             r"\midrule"]
    for label, gate in rows:
        r = res[gate]
        lines.append(f"{label} & {r['evaluations_per_step']:.2f} & {1000 * r['seconds_per_image']:.0f} & "
                     f"{r['seconds_per_image'] / ref:.2f} \\\\")
        if gate in ("base", "merge+0:0.85:1", "ramp:0.93:0.99"):
            lines.append(r"\midrule")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"])


def matched_ci(label):
    """Paired differences at matched reward, paper-scale NFT seeds 42 and 43 at rollout 500: late activation minus each
    schedule it is compared with in Sec. 6.2, mean over held-out prompts with a 95% bootstrap interval over prompts
    (scripts/analysis/matched_ci.py on the per-prompt records; label '4 seeds' = 256 prompts, '16 seeds' = 64 prompts)."""
    res = json.loads((ROOT / "results" / "review" / "matched_ci.json").read_text())[label]
    if label == "4 seeds":
        keys = (("pickscore", 2), ("clip_diversity", 3), ("diversity", 3), ("drift", 3))
        head = r"Late activation \vs & Seed & $\Delta$Pick & $\Delta$Div.\ CLIP & $\Delta$Div.\ latent & $\Delta$Drift \\"
        names = {"velocity 0.75": r"Weight $0.75$ ($\tau = 0.96$)", "early stop 200": r"Rollout 200 ($\tau = 0.96$)",
                 "AIG-u 0.25": r"AIG-u, $p = 0.25$ ($\tau = 0.96$)", "LoRA s 0.9 (vs tau 0.98)": r"LoRA scale $0.9$ ($\tau = 0.98$)",
                 "LoRA AIG-u 0.25": r"AIG-u on LoRA, $p = 0.25$ ($\tau = 0.96$)"}
    else:
        keys = (("pickscore", 2), ("diversity", 3), ("clip_diversity", 3), ("dino_diversity", 3), ("clip_vendi", 2),
                ("dino_vendi", 2))
        head = (r"Late activation \vs & Seed & $\Delta$Pick & $\Delta$Div.\ latent & $\Delta$Div.\ CLIP & $\Delta$Div.\ DINO"
                r" & $\Delta$Vendi CLIP & $\Delta$Vendi DINO \\")
        names = {"velocity 0.75": r"Weight $0.75$", "AIG-u 0.25": r"AIG-u, $p = 0.25$",
                 "LoRA AIG-u 0.25": r"AIG-u on LoRA, $p = 0.25$"}
    fmt = lambda v, d: f"{0:.{d}f}" if abs(v) < 0.5 * 10 ** -d else f"{v:+.{d}f}"  # no signed zeros
    lines = [r"\begin{tabular}{ll" + "r" * len(keys) + "}", r"\toprule", head, r"\midrule"]
    for name, seeds in res.items():
        for i, (seed, r) in enumerate(seeds.items()):
            cells = [f"${fmt(r[k]['diff'], d)}$ [${fmt(r[k]['lo'], d)}$, ${fmt(r[k]['hi'], d)}$]" for k, d in keys]
            lines.append((names[name] if i == 0 else "") + f" & {seed.removeprefix('s')} & " + " & ".join(cells) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"])


def main():
    OUT.mkdir(exist_ok=True)
    h100, b200 = load("h100"), load("b200")
    base_t = json.loads((RESULTS / "h100-base.summary.json").read_text())["pickscore"]["mean"]
    base_y = json.loads((RESULTS / "b200-base.summary.json").read_text())["pickscore"]["mean"]
    tables = {"paper_scale": paper_scale(h100, base_t), "small_budget": small_budget(h100, base_t),
              "long_horizon": long_horizon(h100, base_t), "screen": screen(b200, base_y),
              "attribution": attribution(base_t), "across": across(base_t), "diagnostics": diagnostics(),
              "recipe": recipe(base_y), "recipe_full": recipe(base_y, (0.98, 0.96, 0.93, 0.85)), "rollout_gating": rollout_gating(base_t), "perceptual16": perceptual16(), "perceptual16_matched": perceptual16_matched(),
              "hps_recipe": hps_recipe(base_t), "divergence_bands": divergence_bands(), "cfg_attribution": cfg_attribution(),
              "divergence_check": divergence_check(), "latency": latency(),
              "aig_definitions": aig_definitions(base_t),
              "matched_ci": matched_ci("4 seeds"), "matched_ci16": matched_ci("16 seeds")}
    for name, text in tables.items():
        (OUT / f"{name}.tex").write_text(text + "\n")
        print(name, "\n", text, "\n")


if __name__ == "__main__":
    main()

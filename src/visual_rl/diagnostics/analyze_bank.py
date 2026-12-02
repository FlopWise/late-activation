"""Offline comparison of sigma=1 guidance estimators on a sigma1_bank (Exp-2b).

Each prompt has 96 independent rollouts (two disjoint halves A and B of 48) and 48 antithetic pairs.
An estimator built from K rollouts drawn from one half is scored against the covariance G of the
other half, so <est, G_other> is unbiased for <est, g> with g = Cov(R, x0); <G_A, G_B> is unbiased
for |g|^2. Pooled over prompts and draws this gives the reliability-corrected cosine

  cos = sum_c <e_c, g_c> / sqrt(sum_c |e_c|^2 * sum_c |g_c|^2),

i.e. the alignment of a whole batch of per-prompt targets with the true tilts (prompts with larger
Cov(R, x0) count more, as in the KL-regularized optimum). Estimators:

  G         ART: unbiased covariance, RMS-normalized per prompt
  G_raw     unnormalized covariance (keeps the per-prompt magnitude)
  G_z       covariance of standardized rewards (GRPO-style advantages)
  G_rank    covariance of centered reward ranks, RMS-normalized
  rel       G times the split-half reliability of the K rollouts, clipped to [0, 1]
  js        G times the James-Stein factor 1 - tr Var(G) / |G|^2 (jackknife variance), clipped
  js_batch  as js, with the jackknife noise level averaged over the batch of prompts
  shared_l  G + l * (batch mean of G): a prompt-independent component shared across prompts
  blur_s    G smoothed by a Gaussian of s latent pixels
  anti      G from K/2 antithetic pairs (noise, -noise); anti_blur_s also smoothed
  oracle_w  G times the oracle per-prompt scale <G, g> / |G|^2, using the scoring half itself
            (an optimistic bound for any per-prompt reweighting)

Usage: python -m visual_rl.diagnostics.analyze_bank RUNS/bank/base/shard*.pt --out bank_summary.json
"""

import argparse
import json
import math
from collections import defaultdict

import torch


def cov(r, x):
    rc = r - r.mean()
    return rc @ (x - x.mean(0)) / (len(r) - 1)


def rms(v):
    return v.square().mean().sqrt().clamp_min(1e-12)


def blur(v, shape, s):
    radius = int(3 * s)
    k = torch.exp(-0.5 * (torch.arange(-radius, radius + 1, dtype=v.dtype) / s) ** 2)
    k = k / k.sum()
    x = v.reshape(1, *shape)
    c = shape[0]
    x = torch.nn.functional.conv2d(x, k.view(1, 1, 1, -1).expand(c, 1, 1, -1), padding=(0, radius), groups=c)
    x = torch.nn.functional.conv2d(x, k.view(1, 1, -1, 1).expand(c, 1, -1, 1), padding=(radius, 0), groups=c)
    return x.flatten()


def ranks(r):
    return torch.argsort(torch.argsort(r)).float()


def split_reliability(r, x, splits, gen):
    k = len(r)
    vals = []
    for _ in range(splits):
        p = torch.randperm(k, generator=gen)
        a, b = p[: k // 2], p[k // 2:]
        ga, gb = cov(r[a], x[a]), cov(r[b], x[b])
        vals.append(float(ga @ gb / (ga.norm() * gb.norm()).clamp_min(1e-12)))
    return sum(vals) / len(vals)


def jackknife_noise(r, x):
    k = len(r)
    loo = torch.stack([cov(r[torch.arange(k) != i], x[torch.arange(k) != i]) for i in range(k)])
    return float((k - 1) / k * (loo - loo.mean(0)).square().sum())


def load(paths):
    bank = {}
    for p in paths:
        bank.update(torch.load(p, map_location="cpu"))
    return bank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--ks", type=int, nargs="+", default=[2, 4, 8, 12, 24, 48])
    ap.add_argument("--draws", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16, help="prompts per simulated rollout batch")
    ap.add_argument("--blur", type=float, nargs="+", default=[1.0, 2.0, 4.0])
    ap.add_argument("--shared", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    args = ap.parse_args()
    bank = load(args.files)
    keys = sorted(bank)
    gen = torch.Generator().manual_seed(args.seed)
    shape = tuple(bank[keys[0]]["endpoints"].shape[1:])
    data = {}
    for key in keys:
        e = bank[key]["endpoints"].float().flatten(1)
        r = bank[key]["rewards"].float()
        n, pairs = bank[key]["independent"], bank[key]["antithetic_pairs"]
        h = n // 2
        ga, gb = cov(r[:h], e[:h]), cov(r[h:n], e[h:n])
        data[key] = {"e": e, "r": r, "n": n, "pairs": pairs, "G_half": (ga, gb), "G_all": cov(r[:n], e[:n]),
                     "signal": float(ga @ gb), "reward_std": float(r[:n].std())}
    # true tilts across prompts: corrected cosine between different prompts' g
    cross = []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            sa, sb = data[a]["signal"], data[b]["signal"]
            if sa > 0 and sb > 0:
                cross.append(float(data[a]["G_half"][0] @ data[b]["G_half"][1]) / math.sqrt(sa * sb))
    print(f"prompts {len(keys)}  signal>0 {sum(d['signal'] > 0 for d in data.values())}  "
          f"cross-prompt corrected cos of g: mean {sum(cross) / max(len(cross), 1):.3f}")
    # sums[(K, name)] = [sum <e, g>, sum |e|^2, sum |g|^2]
    sums = defaultdict(lambda: [0.0, 0.0, 0.0])
    batches = [keys[i:i + args.batch] for i in range(0, len(keys), args.batch)]
    for k in args.ks:
        for _ in range(args.draws):
            for batch in batches:
                est = defaultdict(dict)
                refs, extra = {}, {}
                for key in batch:
                    d = data[key]
                    h = d["n"] // 2
                    side = int(torch.randint(2, (1,), generator=gen))
                    pool = torch.arange(h) + side * h
                    pick = pool[torch.randperm(h, generator=gen)[:k]]
                    refs[key] = d["G_half"][1 - side]
                    r, x = d["r"][pick], d["e"][pick]
                    g = cov(r, x)
                    gn = g / rms(g)
                    est["G"][key] = gn
                    est["G_raw"][key] = g
                    est["G_z"][key] = cov((r - r.mean()) / r.std().clamp_min(1e-8), x)
                    gr = cov(ranks(r), x)
                    est["G_rank"][key] = gr / rms(gr)
                    est["oracle_w"][key] = gn * max(float(gn @ refs[key]) / float(gn @ gn), 0.0)
                    if k >= 4:
                        rel = split_reliability(r, x, 4, gen)
                        est["rel"][key] = gn * min(max(rel, 0.0), 1.0)
                        noise = jackknife_noise(r, x)
                        est["js"][key] = gn * min(max(1 - noise / float(g @ g), 0.0), 1.0)
                        extra[key] = (noise, float(g @ g))
                    for s in args.blur:
                        b = blur(g, shape, s)
                        est[f"blur_{s:g}"][key] = b / rms(b)
                    if k % 2 == 0 and k // 2 <= d["pairs"]:
                        n, p = d["n"], d["pairs"]
                        j = torch.randperm(p, generator=gen)[: k // 2]
                        idx = torch.cat([n + j, n + p + j])
                        ga = cov(d["r"][idx], d["e"][idx])
                        est["anti"][key] = ga / rms(ga)
                        for s in args.blur:
                            b = blur(ga, shape, s)
                            est[f"anti_blur_{s:g}"][key] = b / rms(b)
                if extra:
                    noise = sum(v[0] for v in extra.values()) / len(extra)
                    for key in batch:
                        est["js_batch"][key] = est["G"][key] * min(max(1 - noise / extra[key][1], 0.0), 1.0)
                mean = sum(est["G"][key] for key in batch) / len(batch)
                for lam in args.shared:
                    for key in batch:
                        v = est["G"][key] + lam * mean
                        est[f"shared_{lam:g}"][key] = v / rms(v)
                for name, per in est.items():
                    for key, v in per.items():
                        ref = data[key]["G_all"] if name.startswith("anti") else refs[key]
                        acc = sums[(k, name)]
                        acc[0] += float(v @ ref)
                        acc[1] += float(v @ v)
                        acc[2] += data[key]["signal"]
    table = {}
    names = sorted({n for _, n in sums}, key=lambda n: (n != "G", n))
    print("\ncorrected cosine with g = Cov(R, x0), pooled over prompts and draws")
    print("estimator   " + " ".join(f"K={k:<5d}" for k in args.ks))
    for name in names:
        row = []
        for k in args.ks:
            if (k, name) in sums:
                dot, n2, sig = sums[(k, name)]
                c = dot / math.sqrt(n2 * sig) if n2 > 0 and sig > 0 else float("nan")
                table[f"{name}|{k}"] = {"cos": c, "dot": dot, "est_n2": n2, "signal_n2": sig}
                row.append(f"{c:7.3f}")
            else:
                row.append("      -")
        print(f"{name:11s} " + " ".join(row))
    # does reward spread predict how informative a prompt's G is?
    by = sorted(keys, key=lambda q: data[q]["reward_std"])
    third = len(by) // 3
    for label, group in (("low", by[:third]), ("high", by[-third:])):
        sig = [data[q]["signal"] / data[q]["e"].shape[1] for q in group]
        print(f"reward-std {label:4s} third: mean std {sum(data[q]['reward_std'] for q in group) / len(group):.4f}, "
              f"mean |g|^2/D {sum(sig) / len(sig):.3e}")
    if args.out:
        json.dump({"table": table, "cross_prompt_cos": sum(cross) / max(len(cross), 1)}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()

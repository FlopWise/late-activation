"""Copy only the LoRA weights (and an optional evaluation EMA of them) out of a DDP shared.pt.

A DDP checkpoint holds the whole transformer and the optimizer (about 11 GB for SD3.5-M); held-out
evaluation on another cluster needs only the adapter. The checkpoint is memory-mapped, so this runs
on a login node.

Usage: python -m visual_rl.diagnostics.export_lora RUN/checkpoints/step-*/shared.pt out.lora.pt [--ema KEY]
"""

import argparse

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument("--ema", help="also export the EMA shadow stored under this replicated-state key")
    args = ap.parse_args()
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    out = {"model": {k: v.clone() for k, v in saved["model"].items() if "lora_" in k}, "counts": saved["counts"]}
    if not out["model"]:
        raise SystemExit("no LoRA weights found")
    if args.ema:
        out["ema"] = {k: v.clone() for k, v in saved["replicated_stateful"][args.ema].items()}
    torch.save(out, args.out)
    print("wrote", args.out, len(out["model"]), "tensors", sum(v.numel() for v in out["model"].values()), "params")


if __name__ == "__main__":
    main()

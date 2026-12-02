"""Turn a LoRA adapter saved by PEFT (adapter_config.json + adapter_model.safetensors, e.g. the SD3.5-M adapters that
Flow-GRPO's authors released) into the adapter-only .lora.pt that heldout_eval and latency load.

PEFT saves keys without the adapter name (...attn.to_q.lora_A.weight); the policy here holds them under "default"
(base_model.model....attn.to_q.lora_A.default.weight). heldout_eval refuses a .lora.pt that misses or adds LoRA keys, so
the target modules and rank are checked when it loads; lora_alpha only changes the scale, so it is checked here against
the evaluation config's finetune block (rank 32, alpha 64).

Usage: python -m visual_rl.diagnostics.import_peft_lora ADAPTER_DIR out.lora.pt [--rank 32 --alpha 64]
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adapter_dir")
    ap.add_argument("out")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=64)
    args = ap.parse_args()
    root = Path(args.adapter_dir)
    config = json.loads((root / "adapter_config.json").read_text())
    if config.get("peft_type") != "LORA" or config["r"] != args.rank or config["lora_alpha"] != args.alpha:
        raise SystemExit(f"adapter is {config.get('peft_type')} r={config['r']} alpha={config['lora_alpha']}, "
                         f"the evaluation policy r={args.rank} alpha={args.alpha}")
    if config.get("use_dora") or config.get("use_rslora") or config.get("bias", "none") != "none":
        raise SystemExit("DoRA, rsLoRA and LoRA biases are not supported")
    model = {}
    for key, value in load_file(root / "adapter_model.safetensors").items():
        name = key.removeprefix("base_model.model.").removeprefix("transformer.")
        if not name.endswith((".lora_A.weight", ".lora_B.weight")):
            raise SystemExit(f"unexpected tensor {key}")
        model["base_model.model." + name.removesuffix(".weight") + ".default.weight"] = value.float()
    torch.save({"model": model, "source": str(root), "adapter_config": config}, args.out)
    print("wrote", args.out, len(model), "tensors", sum(v.numel() for v in model.values()), "params",
          "targets", sorted(config["target_modules"]))


if __name__ == "__main__":
    main()

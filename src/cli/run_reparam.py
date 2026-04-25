#!/usr/bin/env python3
"""Phase 3: Run ShiftAddLLM Acc. mode reparameterization on Qwen3-0.6B.

Loads the FP16 model, runs block-wise reparameterization using the
ShiftAddLLM multi-objective BCQ optimizer, saves the result as a standard
HuggingFace checkpoint loadable via AutoModelForCausalLM.from_pretrained().

Usage:
    python src/cli/run_reparam.py --config configs/acc_3bit.yaml \\
        [--model Qwen/Qwen3-0.6B] [--device cuda] [--out results/qwen3_06b_acc_3bit]
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.adapter.reparameterize import reparameterize_qwen3


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="Path to YAML config")
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None,
                   help="Output directory. Defaults to results/qwen3_06b_<mode>_<wbits>bit")
    return p.parse_args()


def main():
    args = parse_args()

    import yaml
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    mode = cfg.get("mode", "acc")
    wbits = cfg.get("wbits", 3)
    out_dir = args.out or f"results/qwen3_06b_{mode}_{wbits}bit"
    log_path = f"results/reparam_log_{mode}_{wbits}bit.json"

    print(f"Loading {args.model} (FP16) …")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        device_map="cpu",          # keep on CPU; reparameterize moves blocks to GPU
        trust_remote_code=True,
    )
    model.eval()

    t0 = time.time()
    print(f"\nStarting {mode.upper()} {wbits}-bit reparameterization …")
    layer_errors = reparameterize_qwen3(
        model,
        config_path=args.config,
        device=args.device,
        log_path=log_path,
    )
    elapsed = time.time() - t0
    print(f"\nReparameterization complete in {elapsed/60:.1f} min.")

    # Summary stats
    finite_errors = [v for v in layer_errors.values() if v == v]  # filter NaN
    if finite_errors:
        avg_err = sum(finite_errors) / len(finite_errors)
        max_err = max(finite_errors)
        print(f"  Avg reconstruction error: {avg_err:.6f}")
        print(f"  Max reconstruction error: {max_err:.6f}")

    print(f"\nSaving reparameterized checkpoint → {out_dir}")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    # Verify it loads
    print("Verifying checkpoint loads …")
    test_model = AutoModelForCausalLM.from_pretrained(
        out_dir, torch_dtype=torch.float16, trust_remote_code=True
    )
    test_tok = AutoTokenizer.from_pretrained(out_dir, trust_remote_code=True)
    inputs = test_tok("Hello, world!", return_tensors="pt")
    with torch.no_grad():
        out = test_model.generate(**inputs, max_new_tokens=20, do_sample=False)
    generated = test_tok.decode(out[0], skip_special_tokens=True)
    print(f"  Sample generation: {generated!r}")

    summary = {
        "config": args.config,
        "model": args.model,
        "mode": mode,
        "wbits": wbits,
        "out_dir": out_dir,
        "elapsed_minutes": round(elapsed / 60, 1),
        "n_layers_processed": len(layer_errors),
        "avg_reconstruction_error": round(avg_err, 6) if finite_errors else None,
        "max_reconstruction_error": round(max_err, 6) if finite_errors else None,
        "sample_generation": generated,
    }
    summary_path = f"results/reparam_summary_{mode}_{wbits}bit.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary → {summary_path}")


if __name__ == "__main__":
    main()

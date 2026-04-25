#!/usr/bin/env python3
"""Phase 0: Measure FP16 Qwen3-0.6B baseline metrics.

Outputs results/baseline_fp16.json with:
  - wikitext2_ppl
  - arc_easy_acc  (%, 1000-sample zero-shot)
  - hellaswag_acc (%, 1000-sample zero-shot)
  - peak_vram_mb
  - param_mb
  - tokens_per_sec_bs1
  - tokens_per_sec_bs8

Usage:
    python src/cli/run_baseline.py [--model Qwen/Qwen3-0.6B] [--device cuda]
                                   [--skip-benchmarks] [--ppl-max-tokens 51200]
"""
import argparse
import json
import os
import sys
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.eval.memory import peak_vram_mb, reset_peak_vram, model_param_mb
from src.eval.perplexity import compute_perplexity
from src.eval.latency import measure_throughput


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--device", default="cuda")
    p.add_argument("--skip-benchmarks", action="store_true",
                   help="Skip lm-eval (ARC/HellaSwag) for faster iteration")
    p.add_argument("--ppl-max-tokens", type=int, default=None,
                   help="Cap tokens for PPL (e.g. 51200 for ~20× faster). None = full test set.")
    p.add_argument("--out", default="results/baseline_fp16.json")
    return p.parse_args()


def main():
    args = parse_args()
    device = args.device
    results = {"model": args.model, "mode": "fp16"}

    print(f"Loading {args.model} …")
    reset_peak_vram()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        device_map=device,
        trust_remote_code=True,
    )
    model.eval()
    results["peak_vram_after_load_mb"] = round(peak_vram_mb(), 1)
    results["param_mb"] = round(model_param_mb(model), 1)
    print(f"  Peak VRAM after load: {results['peak_vram_after_load_mb']} MB")
    print(f"  Param size: {results['param_mb']} MB")

    # --- Perplexity ---
    print("\nComputing WikiText-2 perplexity …")
    ppl = compute_perplexity(model, tokenizer, device=device,
                             max_tokens=args.ppl_max_tokens)
    results["wikitext2_ppl"] = round(ppl, 4)
    results["peak_vram_after_ppl_mb"] = round(peak_vram_mb(), 1)
    print(f"  PPL: {results['wikitext2_ppl']}")

    # --- Latency ---
    print("\nMeasuring throughput …")
    tput = measure_throughput(model, tokenizer, device=device, batch_sizes=(1, 8))
    results["tokens_per_sec_bs1"] = round(tput[1], 1)
    results["tokens_per_sec_bs8"] = round(tput[8], 1)
    print(f"  BS=1: {results['tokens_per_sec_bs1']} tok/s")
    print(f"  BS=8: {results['tokens_per_sec_bs8']} tok/s")

    # --- Benchmarks ---
    if not args.skip_benchmarks:
        from src.eval.benchmarks import run_lm_eval
        print("\nRunning ARC-easy + HellaSwag (limit=1000) …")
        bench = run_lm_eval(args.model, tasks=("arc_easy", "hellaswag"),
                            limit=1000, device=device)
        results["arc_easy_acc"] = bench["arc_easy"]
        results["hellaswag_acc"] = bench["hellaswag"]
        print(f"  ARC-easy: {results['arc_easy_acc']}%")
        print(f"  HellaSwag: {results['hellaswag_acc']}%")
    else:
        print("\n[Skipped benchmarks]")

    # --- Save ---
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved → {out_path}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

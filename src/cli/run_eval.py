#!/usr/bin/env python3
"""Phase 4/6: Evaluate a (possibly reparameterized) Qwen3 checkpoint.

Runs WikiText-2 PPL + ARC-easy + HellaSwag + latency + memory and writes
results to results/eval_<tag>.json.

Usage:
    # Baseline
    python src/cli/run_eval.py --model Qwen/Qwen3-0.6B --tag baseline_fp16

    # Acc. 3-bit checkpoint
    python src/cli/run_eval.py --model results/qwen3_06b_acc_3bit --tag acc_3bit

    # Skip slow benchmarks
    python src/cli/run_eval.py --model results/qwen3_06b_acc_3bit \\
        --tag acc_3bit --skip-benchmarks
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.eval.perplexity import compute_perplexity
from src.eval.memory import peak_vram_mb, reset_peak_vram, model_param_mb
from src.eval.latency import measure_throughput


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="HF model name or local path")
    p.add_argument("--tag", required=True, help="Label for output file, e.g. acc_3bit")
    p.add_argument("--device", default="cuda")
    p.add_argument("--skip-benchmarks", action="store_true")
    p.add_argument("--ppl-max-tokens", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    results = {"model": args.model, "tag": args.tag}

    reset_peak_vram()
    print(f"Loading {args.model} …")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        device_map=args.device,
        trust_remote_code=True,
    )
    model.eval()
    results["peak_vram_after_load_mb"] = round(peak_vram_mb(), 1)
    results["param_mb"] = round(model_param_mb(model), 1)

    print("WikiText-2 PPL …")
    ppl = compute_perplexity(model, tokenizer, device=args.device,
                             max_tokens=args.ppl_max_tokens)
    results["wikitext2_ppl"] = round(ppl, 4)
    print(f"  PPL: {results['wikitext2_ppl']}")

    print("Throughput …")
    tput = measure_throughput(model, tokenizer, device=args.device, batch_sizes=(1, 8))
    results["tokens_per_sec_bs1"] = round(tput[1], 1)
    results["tokens_per_sec_bs8"] = round(tput[8], 1)

    if not args.skip_benchmarks:
        from src.eval.benchmarks import run_lm_eval
        print("ARC-easy + HellaSwag …")
        bench = run_lm_eval(args.model, limit=1000, device=args.device)
        results["arc_easy_acc"] = bench["arc_easy"]
        results["hellaswag_acc"] = bench["hellaswag"]

    out = Path(f"results/eval_{args.tag}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved → {out}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

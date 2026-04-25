# ShiftAddLLM on Qwen3-0.6B

Applies [ShiftAddLLM](https://github.com/GATECH-EIC/ShiftAddLLM) (arXiv 2406.05981) post-training reparameterization to `Qwen/Qwen3-0.6B`.

## Quick start

```bash
# 1. Install deps
pip install -r env/requirements.txt

# 2. Init submodule
git submodule update --init --recursive

# 3. FP16 baseline (skip slow benchmarks for fast iteration)
python src/cli/run_baseline.py --skip-benchmarks --ppl-max-tokens 51200
# → results/baseline_fp16.json

# 4. Acc. 3-bit reparameterization
python src/cli/run_reparam.py --config configs/acc_3bit.yaml
# → results/qwen3_06b_acc_3bit/  (standard HF checkpoint)
# → results/reparam_log_acc_3bit.json  (per-layer reconstruction errors)

# 5. Evaluate reparameterized model
python src/cli/run_eval.py --model results/qwen3_06b_acc_3bit --tag acc_3bit --skip-benchmarks
# → results/eval_acc_3bit.json
```

## Success criteria

| Metric | Target |
|---|---|
| WikiText-2 PPL (acc 3-bit vs FP16) | ≤ +2.0 |
| ARC-easy / HellaSwag acc drop | ≤ 2 pp |
| Lat. mode VRAM reduction | ≥ 50% vs FP16 |

## Phase status

- [x] Phase 0 — environment + baseline script
- [x] Phase 1 — `qwen3_layer_map.py` (196 target modules)
- [x] Phase 2 — calibration data loader
- [x] Phase 3 — Acc. mode reparameterization driver
- [ ] Phase 4 — evaluate Acc. mode
- [ ] Phase 5 — build BCQ kernel + Lat. mode
- [ ] Phase 6 — final comparison table

## Architecture notes

Qwen3-0.6B: 28 layers, hidden=1024, FFN=4096, GQA (16Q/8KV heads), SwiGLU, RMSNorm+QK-Norm.

Reparameterized: 7 Linear layers per block × 28 = **196 modules**.  
Skipped: `embed_tokens`, `lm_head`, all norms, rotary buffers.

See [plan](../.claude/../../../.claude/plans/toasty-churning-raccoon.md) for full engineering spec.

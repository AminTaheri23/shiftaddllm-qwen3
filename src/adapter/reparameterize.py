"""Phase 3: Acc. mode block-wise ShiftAddLLM reparameterization for Qwen3.

Adapted from third_party/ShiftAddLLM/model/llama.py.

Key Qwen3-specific adaptations vs upstream llama.py:
  1. `cache_position` must be passed in every decoder-block forward call.
  2. QK-Norm (q_norm / k_norm) sits between q/k_proj and attention — we skip
     those RMSNorm modules; the Linear projections are still reparameterized.
  3. GQA: q_proj is [16*head_dim, hidden] while k/v_proj are [8*head_dim,
     hidden]. BCQuantizer operates column-wise on each independently, so
     asymmetric shapes are handled automatically.
  4. Tied embeddings: both embed_tokens and lm_head are in skip_layers and
     never touched.

Usage:
    python src/cli/run_reparam.py --config configs/acc_3bit.yaml
"""
from __future__ import annotations

import json
import os
import sys
import time
from argparse import Namespace
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import yaml

# ---- upstream ShiftAddLLM on sys.path ----
_UPSTREAM = str(Path(__file__).resolve().parents[3] / "third_party" / "ShiftAddLLM")
if _UPSTREAM not in sys.path:
    sys.path.insert(0, _UPSTREAM)

from quant_methods.shiftaddllm import ShiftAddLLM          # noqa: E402
from quantizers.bcq_quant.quantizer import BCQuantizer      # noqa: E402
from modelutils import find_layers                          # noqa: E402

from src.adapter.qwen3_layer_map import get_target_layers_by_block, TARGET_SUBNAMES
from src.adapter.calibration import load_calibration_set, make_dataloader


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_config(config_path: str) -> dict[str, Any]:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    return cfg


def _build_args(cfg: dict) -> Namespace:
    """Translate YAML config into the Namespace that ShiftAddLLM expects."""
    return Namespace(
        wbits=cfg["wbits"],
        groupsize=cfg.get("groupsize", -1),
        bcq_round=cfg.get("bcq_round", 50),
        nsamples=cfg.get("calibration_samples", 128),
        # Acc. mode flags
        lat=cfg.get("mode", "acc") == "lat",
        block_quant=cfg.get("block_quant", False),
        cust_group=cfg.get("cust_group", False),
        temp_storage=cfg.get("temp_storage", None),
        load_temp_storage=None,
        # Preproc flags (defaults from upstream)
        pre_gptqH=False,
        percdamp=0.01,
        pre_rescale=False,
        pre_proj=False,
        pre_proj_extra=0,
        # Other
        true_sequential=True,
        gptq=False,
        lut_eval=False,
        sym=False,
        trits=False,
        use_bst=False,
        apot_nums=1,
        quant_config=None,
        model="Qwen/Qwen3-0.6B",
        bcq=True,
        nearest=False,
        new_eval=False,
    )


# ---------------------------------------------------------------------------
# Activation capture (Qwen3-aware Catcher)
# ---------------------------------------------------------------------------

class _Catcher(nn.Module):
    """Wraps layer[0] to intercept the very first batch of hidden states.

    Qwen3 decoder blocks expect:
      (hidden_states, attention_mask, position_ids, cache_position, ...)
    We capture hidden_states + the keyword args for later replay.
    """

    def __init__(self, module, inps, cache):
        super().__init__()
        self.module = module
        self.inps = inps
        self.cache = cache

    def forward(self, inp, **kwargs):
        self.inps[self.cache["i"]] = inp
        self.cache["i"] += 1
        # Persist kwargs we need for block-wise replay
        for key in ("attention_mask", "position_ids", "cache_position"):
            if key in kwargs:
                self.cache[key] = kwargs[key]
        raise ValueError  # stop forward pass after first block


# ---------------------------------------------------------------------------
# Main reparameterization loop
# ---------------------------------------------------------------------------

@torch.no_grad()
def reparameterize_qwen3(
    model,
    config_path: str,
    device: str = "cuda",
    log_path: str | None = None,
) -> dict[str, float]:
    """Run block-wise ShiftAddLLM reparameterization on Qwen3.

    Args:
        model: Loaded Qwen3 FP16 model (eval mode).
        config_path: Path to YAML config (e.g. configs/acc_3bit.yaml).
        device: CUDA device string.
        log_path: Optional path to write per-layer reconstruction errors JSON.

    Returns:
        Dict mapping layer path → reconstruction error (float).
    """
    cfg = _load_config(config_path)
    args = _build_args(cfg)
    skip_layers: list[str] = cfg.get("skip_layers", ["lm_head", "model.embed_tokens"])

    dev = torch.device(device)
    layers = model.model.layers
    block_maps = get_target_layers_by_block(model)  # list of {name: Linear}
    n_layers = len(layers)

    # ------------------------------------------------------------------
    # Step 1: capture hidden states going into the first decoder block
    # ------------------------------------------------------------------
    use_cache = model.config.use_cache
    model.config.use_cache = False

    # Move only what's needed to GPU for capture pass
    model.model.embed_tokens = model.model.embed_tokens.to(dev)
    if hasattr(model.model, "norm"):
        model.model.norm = model.model.norm.to(dev)
    layers[0] = layers[0].to(dev)

    dtype = next(iter(model.parameters())).dtype
    nsamples = args.nsamples
    hidden_size = model.config.hidden_size
    seqlen = cfg.get("calibration_seqlen", 2048)

    inps = torch.zeros((nsamples, seqlen, hidden_size), dtype=dtype, device=dev)
    cache: dict[str, Any] = {"i": 0}

    catcher = _Catcher(layers[0], inps, cache)
    layers[0] = catcher

    cal_data = load_calibration_set(
        model_name=cfg.get("model_name", "Qwen/Qwen3-0.6B"),
        nsamples=nsamples,
        seqlen=seqlen,
        seed=cfg.get("seed", 42),
    )
    dataloader = make_dataloader(cal_data)

    for batch in dataloader:
        try:
            model(batch[0].to(dev))
        except ValueError:
            pass

    layers[0] = catcher.module
    layers[0] = layers[0].cpu()
    model.model.embed_tokens = model.model.embed_tokens.cpu()
    if hasattr(model.model, "norm"):
        model.model.norm = model.model.norm.cpu()
    torch.cuda.empty_cache()

    # Retrieve captured kwargs for block replay
    attention_mask = cache.get("attention_mask")
    position_ids = cache.get("position_ids")
    cache_position = cache.get("cache_position")

    outs = torch.zeros_like(inps)

    # ------------------------------------------------------------------
    # Step 2: block-wise reparameterization
    # ------------------------------------------------------------------
    layer_errors: dict[str, float] = {}

    for layer_idx in range(n_layers):
        layer = layers[layer_idx].to(dev)
        subset: dict[str, nn.Linear] = block_maps[layer_idx]  # {name: Linear}

        # Build ShiftAddLLM objects for each target in this block
        quant_method: dict[str, ShiftAddLLM] = {}
        for name, linear in subset.items():
            qm = ShiftAddLLM(linear)
            qm.quantizer = BCQuantizer(
                linear.weight.data.size(),
                groupsize=args.groupsize,
                wbits=args.wbits,
                rounds=args.bcq_round,
                use_bst=args.use_bst,
                apot_nums=args.apot_nums,
            )
            quant_method[name] = qm

        # Register forward hooks to collect activation statistics
        handles = []
        for name, linear in subset.items():
            def _add_batch(n):
                def _hook(_, inp, out):
                    quant_method[n].add_batch(inp[0].data, out.data)
                return _hook
            handles.append(linear.register_forward_hook(_add_batch(name)))

        # Run all calibration samples through this block
        _fwd_kwargs = dict(attention_mask=attention_mask, position_ids=position_ids)
        if cache_position is not None:
            _fwd_kwargs["cache_position"] = cache_position

        for j in range(nsamples):
            outs[j] = layer(inps[j].unsqueeze(0), **_fwd_kwargs)[0]

        for h in handles:
            h.remove()
        for qm in quant_method.values():
            qm.post_batch()

        # Quantize each module
        model_name_short = cfg.get("model_name", "Qwen/Qwen3-0.6B").split("/")[-1]
        for name, qm in quant_method.items():
            layer_path = f"model.layers.{layer_idx}.{name}"
            print(f"  [{layer_idx}/{n_layers-1}] {name}")
            qm.preproc(
                preproc_gptqH=args.pre_gptqH,
                percdamp=args.percdamp,
                preproc_rescale=args.pre_rescale,
                preproc_proj=args.pre_proj,
                preproc_proj_extra=args.pre_proj_extra,
            )
            qm.fasterquant(args, model_name=model_name_short, layer_name=f"{layer_idx}.{name}")

            # Record reconstruction error
            err = float(qm.error) if hasattr(qm, "error") else float("nan")
            layer_errors[layer_path] = err
            qm.free()

        # Recompute outputs with reparameterized weights for next block's input
        for j in range(nsamples):
            outs[j] = layer(inps[j].unsqueeze(0), **_fwd_kwargs)[0]

        layers[layer_idx] = layer.cpu()
        del layer, quant_method
        torch.cuda.empty_cache()

        inps, outs = outs, inps  # reparameterized outputs become next block's inputs

    model.config.use_cache = use_cache

    if log_path:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w") as f:
            json.dump(layer_errors, f, indent=2)
        print(f"[reparameterize] Per-layer errors → {log_path}")

    return layer_errors

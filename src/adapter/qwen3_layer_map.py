"""Enumerate reparameterization target Linear modules for Qwen3.

Qwen3-0.6B has 28 decoder layers. Each layer contains 7 target projections:
  self_attn: q_proj, k_proj, v_proj, o_proj
  mlp:       gate_proj, up_proj, down_proj

Explicitly skipped (left at FP16):
  - model.embed_tokens  (high sensitivity; tied with lm_head)
  - lm_head             (tied with embed_tokens)
  - All RMSNorm / QK-Norm modules
  - Rotary position buffers
"""
from __future__ import annotations

import torch.nn as nn

# The 7 sub-paths inside each decoder block we want to reparameterize.
_ATTN_PROJ_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj")
_MLP_PROJ_NAMES = ("gate_proj", "up_proj", "down_proj")
TARGET_SUBNAMES = _ATTN_PROJ_NAMES + _MLP_PROJ_NAMES  # 7 total


def get_target_layers(model) -> list[tuple[str, nn.Linear]]:
    """Return [(dotted_path, nn.Linear), ...] for all reparameterization targets.

    Expected count: 28 layers × 7 projections = 196.
    """
    targets: list[tuple[str, nn.Linear]] = []
    layers = model.model.layers  # ModuleList of Qwen3DecoderLayer

    for layer_idx, block in enumerate(layers):
        # --- attention projections ---
        attn = block.self_attn
        for name in _ATTN_PROJ_NAMES:
            module = getattr(attn, name)
            assert isinstance(module, nn.Linear), (
                f"Expected nn.Linear at layer {layer_idx} self_attn.{name}, "
                f"got {type(module)}"
            )
            path = f"model.layers.{layer_idx}.self_attn.{name}"
            targets.append((path, module))

        # --- MLP projections ---
        mlp = block.mlp
        for name in _MLP_PROJ_NAMES:
            module = getattr(mlp, name)
            assert isinstance(module, nn.Linear), (
                f"Expected nn.Linear at layer {layer_idx} mlp.{name}, "
                f"got {type(module)}"
            )
            path = f"model.layers.{layer_idx}.mlp.{name}"
            targets.append((path, module))

    return targets


def get_target_layers_by_block(model) -> list[dict[str, nn.Linear]]:
    """Return one dict per decoder block mapping short name → nn.Linear.

    Matches the structure ShiftAddLLM's llama_sequential uses: a `subset`
    dict of {name: Linear} that gets passed to ShiftAddLLM / BCQuantizer.
    """
    layers = model.model.layers
    result = []
    for block in layers:
        block_map: dict[str, nn.Linear] = {}
        for name in _ATTN_PROJ_NAMES:
            block_map[f"self_attn.{name}"] = getattr(block.self_attn, name)
        for name in _MLP_PROJ_NAMES:
            block_map[f"mlp.{name}"] = getattr(block.mlp, name)
        result.append(block_map)
    return result


def verify_target_count(model, expected: int = 196) -> None:
    """Assert the target layer count matches expectations."""
    targets = get_target_layers(model)
    actual = len(targets)
    if actual != expected:
        raise ValueError(
            f"Expected {expected} target Linear modules, found {actual}. "
            "Check model architecture or skip_layers config."
        )

    # Sanity: none should be in embeddings / lm_head / norms
    bad = [p for p, _ in targets
           if "embed_tokens" in p or "lm_head" in p
           or "norm" in p.lower() or "rotary" in p.lower()]
    if bad:
        raise ValueError(f"Forbidden modules found in targets: {bad}")

    print(f"[layer_map] verified {actual} target Linear modules across "
          f"{len(model.model.layers)} decoder blocks.")

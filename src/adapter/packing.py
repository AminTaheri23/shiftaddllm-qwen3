"""Save and load BCQ-format packed weights for Lat. mode.

In Acc. mode the reparameterized model is just a standard HuggingFace
checkpoint saved with model.save_pretrained(). No special packing needed.

In Lat. mode the BCQ CUDA kernel expects weights packed in the
`temp_storage` format produced by ShiftAddLLM's fasterquant(). This
module provides helpers to load those packed weights back into a model
wrapped with BCQLinear modules.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

_UPSTREAM = str(Path(__file__).resolve().parents[3] / "third_party" / "ShiftAddLLM")
if _UPSTREAM not in sys.path:
    sys.path.insert(0, _UPSTREAM)


def load_lat_weights(model, temp_storage_dir: str, model_name: str, wbits: int, groupsize: int):
    """Load BCQ packed weights produced by Lat. mode reparameterization.

    Delegates to ShiftAddLLM's own loader which handles the .pt shard files
    written by fasterquant() when args.temp_storage is set.
    """
    from lut_gemm.kernel import load_shiftaddllm_weight  # type: ignore
    load_shiftaddllm_weight(
        model,
        temp_storage_dir,
        model_name=model_name,
        wbits=wbits,
        groupsize=groupsize,
    )
    return model

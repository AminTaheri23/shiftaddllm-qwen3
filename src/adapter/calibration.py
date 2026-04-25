"""WikiText-2 calibration data loader.

Produces a deterministic [nsamples, seqlen] integer tensor suitable for
feeding into the block-wise activation-capture loop used by ShiftAddLLM.

Cache path: data/calibration/wikitext2_{nsamples}x{seqlen}.pt
"""
from __future__ import annotations

from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoTokenizer


_DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[3] / "data" / "calibration"


def load_calibration_set(
    model_name: str = "Qwen/Qwen3-0.6B",
    nsamples: int = 128,
    seqlen: int = 2048,
    seed: int = 42,
    cache_dir: Path | None = None,
) -> torch.Tensor:
    """Return int64 token tensor of shape [nsamples, seqlen].

    Loads from cache if available; otherwise tokenizes WikiText-2 train
    split and caches the result.
    """
    cache_dir = Path(cache_dir) if cache_dir else _DEFAULT_CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"wikitext2_{nsamples}x{seqlen}.pt"

    if cache_path.exists():
        print(f"[calibration] Loading cached calibration data from {cache_path}")
        data = torch.load(cache_path)
        assert data.shape == (nsamples, seqlen), (
            f"Cached shape {data.shape} != expected ({nsamples}, {seqlen}). "
            f"Delete {cache_path} and re-run."
        )
        return data

    print("[calibration] Building calibration set from WikiText-2 train split …")
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    text = "\n\n".join(t for t in dataset["text"] if t.strip())
    all_ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    # all_ids shape: [total_tokens]

    total_needed = nsamples * seqlen
    if all_ids.numel() < total_needed:
        raise ValueError(
            f"WikiText-2 train has {all_ids.numel()} tokens but need "
            f"{nsamples}×{seqlen}={total_needed}. Reduce nsamples or seqlen."
        )

    rng = torch.Generator()
    rng.manual_seed(seed)

    max_start = all_ids.numel() - seqlen
    starts = torch.randint(0, max_start, (nsamples,), generator=rng)
    data = torch.stack([all_ids[s : s + seqlen] for s in starts])  # [nsamples, seqlen]

    torch.save(data, cache_path)
    print(f"[calibration] Saved {nsamples}×{seqlen} = {data.numel():,} tokens → {cache_path}")
    return data


def make_dataloader(
    calibration_data: torch.Tensor,
    batch_size: int = 1,
) -> list[tuple[torch.Tensor]]:
    """Wrap calibration tensor into a simple list of (input_ids,) tuples.

    The upstream ShiftAddLLM code expects an iterable of batches where each
    batch is indexable as batch[0] for input_ids.
    """
    n = calibration_data.shape[0]
    batches = []
    for i in range(0, n, batch_size):
        chunk = calibration_data[i : i + batch_size]
        batches.append((chunk,))
    return batches

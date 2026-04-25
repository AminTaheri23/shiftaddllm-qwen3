"""WikiText-2 perplexity evaluation."""
import math
import torch
from datasets import load_dataset
from transformers import AutoTokenizer


def compute_perplexity(model, tokenizer, device="cuda", seqlen=2048, max_tokens=None):
    """Compute WikiText-2 test perplexity.

    Args:
        model: HuggingFace causal LM (eval mode expected).
        tokenizer: Matching tokenizer.
        device: Device string.
        seqlen: Context window used for stride evaluation.
        max_tokens: Cap total tokens for fast iteration (None = full test set).

    Returns:
        ppl (float)
    """
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(dataset["text"])
    encodings = tokenizer(text, return_tensors="pt")
    input_ids = encodings.input_ids.to(device)

    if max_tokens is not None:
        input_ids = input_ids[:, :max_tokens]

    seq_len = input_ids.size(1)
    stride = seqlen
    nlls = []

    model.eval()
    with torch.no_grad():
        for begin in range(0, seq_len - 1, stride):
            end = min(begin + seqlen, seq_len)
            target_len = end - begin
            chunk = input_ids[:, begin:end]
            target_ids = chunk.clone()
            target_ids[:, :-target_len] = -100

            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(chunk, labels=target_ids)
            nlls.append(out.loss.float() * target_len)

            if end == seq_len:
                break

    ppl = math.exp(torch.stack(nlls).sum() / (seq_len - 1))
    return ppl

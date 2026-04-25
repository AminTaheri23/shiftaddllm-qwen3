"""Token throughput benchmarking."""
import time
import torch


def measure_throughput(model, tokenizer, device="cuda", batch_sizes=(1, 8),
                       prompt="The quick brown fox", new_tokens=128, warmup=2, runs=5):
    """Measure tokens/sec for each batch size.

    Returns:
        dict[int, float]  batch_size -> tokens_per_sec
    """
    results = {}
    model.eval()

    for bs in batch_sizes:
        inputs = tokenizer([prompt] * bs, return_tensors="pt", padding=True).to(device)
        input_len = inputs.input_ids.shape[1]

        # warm up
        for _ in range(warmup):
            with torch.no_grad():
                model.generate(**inputs, max_new_tokens=new_tokens, do_sample=False)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            with torch.no_grad():
                model.generate(**inputs, max_new_tokens=new_tokens, do_sample=False)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        total_new = bs * new_tokens * runs
        results[bs] = total_new / elapsed

    return results

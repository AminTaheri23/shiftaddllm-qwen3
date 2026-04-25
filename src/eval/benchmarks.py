"""Zero-shot benchmark evaluation via lm-eval-harness."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def run_lm_eval(model_path: str, tasks=("arc_easy", "hellaswag"),
                num_fewshot=0, limit=1000, device="cuda") -> dict:
    """Run lm-eval-harness and return results dict.

    Uses subprocess so lm_eval's global state doesn't pollute our process.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        out_file = Path(tmpdir) / "results.json"
        cmd = [
            sys.executable, "-m", "lm_eval",
            "--model", "hf",
            "--model_args", f"pretrained={model_path},dtype=float16",
            "--tasks", ",".join(tasks),
            "--num_fewshot", str(num_fewshot),
            "--limit", str(limit),
            "--device", device,
            "--output_path", str(out_file),
            "--log_samples",
        ]
        subprocess.run(cmd, check=True)
        with open(out_file) as f:
            raw = json.load(f)

    # Extract acc_norm or acc per task
    out = {}
    for task in tasks:
        results = raw.get("results", {}).get(task, {})
        acc = results.get("acc_norm,none") or results.get("acc,none") or 0.0
        out[task] = round(acc * 100, 2)
    return out

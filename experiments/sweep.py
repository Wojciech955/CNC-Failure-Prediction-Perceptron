"""Simple grid sweep runner for experiments.

Loads a YAML config and runs combinations of hyperparameters by invoking
`experiments.run_experiment` programmatically.
"""

from __future__ import annotations

import argparse
import itertools
import subprocess
import yaml
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", help="Path to base YAML config")
    args = parser.parse_args(argv)
    cfg_path = Path(args.config)
    base = yaml.safe_load(cfg_path.read_text())

    lrs = [base.get("model", {}).get("lr", 0.001), 0.0005]
    hiddens = [[64], [128, 64]]
    batches = [base.get("model", {}).get("batch_size", 64), 128]

    out_dir = Path(base.get("output", "experiments/results"))
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    for i, (lr, hidden, batch) in enumerate(itertools.product(lrs, hiddens, batches), start=1):
        cfg = base.copy()
        cfg["model"]["lr"] = lr
        cfg["model"]["hidden_sizes"] = hidden
        cfg["model"]["batch_size"] = batch
        run_out = out_dir.with_name(f"{out_dir.name}_run{i}")
        cmd = ["python", "-m", "experiments.run_experiment", cfg["dataset"], "--epochs", str(cfg["model"]["epochs"]), "--batch-size", str(batch), "--lr", str(lr), "--out", str(run_out)]
        print("Running:", " ".join(cmd))
        subprocess.check_call(cmd)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

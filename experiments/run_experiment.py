"""Simple experiment runner: loads dataset, preprocesses, trains MLP, saves results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pm_cnc.data.loader import DataLoader
from pm_cnc.data.preprocessing import StandardScaler
from pm_cnc.model.mlp import MLP
from pm_cnc.training.runner import Runner


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("data", help="Path to dataset CSV")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out", default="experiments/results")
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    dl = DataLoader(args.data)
    df = dl.load()
    # simple feature engineering: drop non-numeric columns if any
    df_num = df.select_dtypes(include=["number"]).copy()
    if "target" not in df_num.columns and "machine_failure" in df.columns:
        df_num["target"] = df["machine_failure"].astype(int)
    X, y = dl.to_numpy(label_col="target")

    # scaling
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    (X_train, y_train), (X_val, y_val), (X_test, y_test) = DataLoader.split(X, y, train_frac=0.8, val_frac=0.1)

    model = MLP([X_train.shape[1], 64, 1])
    runner = Runner(model)
    hist = runner.fit((X_train, y_train), (X_val, y_val), epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    metrics = runner.evaluate(X_test, y_test)

    results = {"history": hist.history, "metrics": metrics}
    with open(out_dir.with_suffix(".json"), "w") as f:
        json.dump(results, f, indent=2)

    print("Experiment finished. Results saved to", out_dir.with_suffix(".json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

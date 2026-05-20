"""Generate a small synthetic dataset for quick local testing.

Creates a CSV with numeric features and a binary `target` column.
"""

from __future__ import annotations

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
import sys


def generate(n: int = 1000, features: int = 10, seed: int = 0):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, features)
    # create non-trivial target
    weights = rng.randn(features)
    logits = X.dot(weights) + 0.1 * rng.randn(n)
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (probs > 0.5).astype(int)
    cols = {f"f{i}": X[:, i] for i in range(features)}
    df = pd.DataFrame(cols)
    df["target"] = y
    return df


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/synthetic.csv")
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--features", type=int, default=10)
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = generate(n=args.n, features=args.features)
    df.to_csv(out, index=False)
    print("Wrote synthetic dataset to", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

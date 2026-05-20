"""Helper script to download dataset from Kaggle using `kaggle` CLI if available.

Usage:
  python -m scripts.kaggle_download --dataset shivamb/machine-predictive-maintenance-classification --output data/

This script assumes the user has the Kaggle CLI installed and configured.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
import sys


def main(argv: list[str] | None = None) -> int:
    argv = argv or sys.argv[1:]
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--output", default="data")
    args = p.parse_args(argv)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    cmd = ["kaggle", "datasets", "download", "-d", args.dataset, "-p", str(out), "--unzip"]
    print("Running:", " ".join(cmd))
    try:
        subprocess.check_call(cmd)
    except FileNotFoundError:
        print("kaggle CLI not found. Install it with `pip install kaggle` and configure API token.")
        return 2
    except subprocess.CalledProcessError as e:
        print("kaggle command failed:", e)
        return 3
    print("Download complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

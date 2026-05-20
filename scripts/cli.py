"""Simple CLI to run experiments. Usable with `uv run` if `uv` is configured to run module scripts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure `src` is on sys.path so imports like `pm_cnc` work when running scripts directly
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pm_cnc.data.loader import DataLoader  # noqa: E402
from pm_cnc.model.mlp import MLP  # noqa: E402
from pm_cnc.training.trainer import Trainer  # noqa: E402


def cmd_train(args: argparse.Namespace) -> int:
    dl = DataLoader(args.data)
    print("Loading data...")
    dl.load()
    X, y = dl.to_numpy(label_col=args.label)
    (X_train, y_train), (_, _), (_, _) = DataLoader.split(X, y, train_frac=0.8, val_frac=0.1, seed=1)
    print("Initializing model...")
    model = MLP([X_train.shape[1], 64, 1])
    trainer = Trainer(model)
    trainer.train(X_train, y_train, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = argv or sys.argv[1:]
    parser = argparse.ArgumentParser(prog="pm_cnc")
    sub = parser.add_subparsers(dest="cmd")
    p = sub.add_parser("train")
    p.add_argument("data", help="Path to CSV dataset")
    p.add_argument("--label", default="target")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args(argv)
    if args.cmd == "train":
        return cmd_train(args)
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

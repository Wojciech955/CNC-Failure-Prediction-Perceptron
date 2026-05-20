# Predictive Maintenance for CNC machines

Project scaffold for a university assignment: MLP implemented from scratch (NumPy), data pipeline, experiments and reporting.

## Quick start

- install dependencies: `pip install -r requirements.txt`
- download the Kaggle dataset and save CSV locally (see REPORT.md for link)
- run training (example):

```bash
python -m scripts.cli train path/to/dataset.csv --epochs 10 --batch-size 64
```

If you use an `uv` runner that executes module scripts, you can run similarly with `uv run` pointed at `scripts.cli`.

See REPORT.md and docs/ for detailed instructions and experiments.

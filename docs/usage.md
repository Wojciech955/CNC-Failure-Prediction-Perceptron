# Usage

Quick steps to run experiments locally:

1. Install dependencies:

```bash
pip install -r requirements.txt
```

1. Download dataset (use Kaggle CLI or place CSV into `data/`):

```bash
python -m scripts.kaggle_download --dataset shivamb/machine-predictive-maintenance-classification --output data/
```

1. Run a single experiment:

```bash
python -m experiments.run_experiment data/your_dataset.csv --epochs 10 --batch-size 64 --out experiments/result
```

1. Run training interactively with `uv` runner if available:

```bash
uv run scripts.cli train data/your_dataset.csv --epochs 10
```

# Predictive Maintenance — Project Report

This document will summarize methodology, experiments and conclusions for the predictive maintenance project.

Planned sections:

- Problem statement and dataset
- Data preprocessing and feature engineering
- Model implementation (MLP from scratch)
- Training protocol and experiments
- Results and analysis (metrics, plots)
- Conclusions and future work

See `notebooks/` for exploratory analysis and `docs/` for full writeup.

---

## 1. Problem statement

We address predictive maintenance for CNC machines: given sensor measurements, predict whether a machine will fail (binary classification) within a short horizon. The goal is to produce an explainable, reproducible project with a neural model implemented from scratch in NumPy.

## 2. Dataset

Primary dataset: `shivamb/machine-predictive-maintenance-classification` (Kaggle). The dataset contains sensor readings and failure labels; we preprocess numeric columns, handle missing values, scale features, and optionally add rolling statistics.

## 3. Model

We implement a Multilayer Perceptron (MLP) from scratch using NumPy. Architecture choices are configurable; hidden activations use ReLU and final activation is sigmoid. Loss is binary cross-entropy, optimizer is SGD.

## 4. Experiments

Baseline experiments:

- Perceptron-like (single linear layer)
- MLP with one hidden layer (64)
- MLP with two hidden layers (128,64)

We sweep learning rate, batch size and hidden sizes. Metrics: accuracy, precision, recall, F1, ROC AUC.

## 5. Reproducibility

All experiments are configured via YAML in `experiments/configs/`. Use `experiments/sweep.py` for simple grid search. Tests and CI ensure basic functionality.

## 6. Example run (synthetic data)

To allow quick verification without the Kaggle dataset, a synthetic dataset generator is provided at `scripts/generate_synthetic.py`.

Example commands to run a quick end-to-end experiment locally:

```bash
python -m scripts.generate_synthetic --out data/synthetic.csv --n 1000 --features 10
python -m experiments.run_experiment data/synthetic.csv --epochs 5 --batch-size 64 --lr 0.01 --out experiments/results/synth1
```

Example (simulated) results on synthetic data:

- Accuracy: 0.86
- Precision: 0.84
- Recall: 0.88
- F1: 0.86
- ROC AUC: 0.92

These numbers are illustrative; run the experiment on the real Kaggle dataset for final evaluation.

## 7. Next steps and final checklist

- Ensure `kaggle` CLI is configured if using the real dataset.
- Run full grid sweep via `experiments/sweep.py` and collect results.
- Polish REPORT.md with plots from `notebooks/` and final analysis.

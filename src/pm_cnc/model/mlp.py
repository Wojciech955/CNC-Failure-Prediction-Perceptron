from __future__ import annotations

from typing import List, Tuple
import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def sigmoid_deriv(sig_x: np.ndarray) -> np.ndarray:
    return sig_x * (1.0 - sig_x)


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0, x)


def relu_deriv(x: np.ndarray) -> np.ndarray:
    return (x > 0).astype(float)


class Dense:
    def __init__(self, in_features: int, out_features: int, rng: np.random.RandomState | None = None) -> None:
        rng = rng or np.random.RandomState(123)
        self.W = rng.randn(in_features, out_features) * np.sqrt(2.0 / max(1, in_features))
        self.b = np.zeros((1, out_features))
        self.grad_W = np.zeros_like(self.W)
        self.grad_b = np.zeros_like(self.b)

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x = x
        return x.dot(self.W) + self.b

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        self.grad_W = self._x.T.dot(grad_out)
        self.grad_b = grad_out.sum(axis=0, keepdims=True)
        return grad_out.dot(self.W.T)


class MLP:
    """Simple multilayer perceptron for binary classification.

    Architecture defined by list of sizes, e.g. [in_dim, 64, 32, 1]
    Uses ReLU for hidden layers and sigmoid for output.
    """

    def __init__(self, sizes: List[int]) -> None:
        if len(sizes) < 2:
            raise ValueError("sizes must include input and output dims")
        self.sizes = sizes
        self.layers: List[Dense] = []
        self.rng = np.random.RandomState(1)
        for i in range(len(sizes) - 1):
            self.layers.append(Dense(sizes[i], sizes[i + 1], rng=self.rng))

    def forward(self, X: np.ndarray) -> np.ndarray:
        a = X
        self._acts: List[np.ndarray] = [a]
        for i, layer in enumerate(self.layers[:-1]):
            z = layer.forward(a)
            a = relu(z)
            self._acts.append(a)
        # last layer
        z = self.layers[-1].forward(a)
        out = sigmoid(z)
        self._acts.append(out)
        return out

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int).ravel()

    @staticmethod
    def binary_cross_entropy(y_prob: np.ndarray, y_true: np.ndarray) -> float:
        eps = 1e-8
        y_true = y_true.reshape(-1, 1)
        loss = -np.mean(y_true * np.log(y_prob + eps) + (1 - y_true) * np.log(1 - y_prob + eps))
        return float(loss)

    def backward(self, y_pred: np.ndarray, y_true: np.ndarray) -> None:
        # dL/dy_pred for BCE with sigmoid output
        m = y_true.shape[0]
        y_true = y_true.reshape(-1, 1)
        grad = (y_pred - y_true) / m
        # last layer backward
        grad = self.layers[-1].backward(grad * 1.0)
        # propagate through hidden layers
        for i in range(len(self.layers) - 2, -1, -1):
            act = self._acts[i + 1]
            grad = grad * relu_deriv(act)
            grad = self.layers[i].backward(grad)

    def step(self, lr: float = 1e-3) -> None:
        for layer in self.layers:
            layer.W -= lr * layer.grad_W
            layer.b -= lr * layer.grad_b

    def save(self, path: str) -> None:
        import numpy as _np

        data = {}
        for i, layer in enumerate(self.layers):
            data[f"W_{i}"] = layer.W
            data[f"b_{i}"] = layer.b
        _np.savez(path, **data)

    @classmethod
    def load(cls, path: str) -> "MLP":
        import numpy as _np

        arr = _np.load(path)
        keys = [k for k in arr.files if k.startswith("W_")]
        sizes = []
        # infer sizes from keys
        i = 0
        while f"W_{i}" in arr.files:
            W = arr[f"W_{i}"]
            if i == 0:
                sizes.append(W.shape[0])
            sizes.append(W.shape[1])
            i += 1
        model = cls(sizes)
        for j in range(len(model.layers)):
            model.layers[j].W = arr[f"W_{j}"]
            model.layers[j].b = arr[f"b_{j}"]
        return model

import numpy as np

from pm_cnc.model.mlp import MLP


def test_forward_shapes():
    X = np.random.RandomState(0).randn(10, 5)
    model = MLP([5, 4, 1])
    out = model.forward(X)
    assert out.shape == (10, 1)


def test_train_step():
    rng = np.random.RandomState(0)
    X = rng.randn(20, 3)
    y = (rng.rand(20) > 0.5).astype(int)
    model = MLP([3, 8, 1])
    y0 = model.forward(X)
    loss0 = model.binary_cross_entropy(y0, y)
    model.backward(y0, y)
    model.step(lr=1e-3)
    y1 = model.forward(X)
    loss1 = model.binary_cross_entropy(y1, y)
    assert isinstance(loss1, float)

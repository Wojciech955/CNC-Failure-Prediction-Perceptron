import numpy as np

from pm_cnc.model.mlp import MLP
from pm_cnc.training.runner import Runner


def test_runner_fit_eval():
    rng = np.random.RandomState(0)
    X = rng.randn(200, 4)
    # create a simple linear separable target
    y = (X[:, 0] + X[:, 1] * 0.5 > 0).astype(int)
    (X_train, y_train) = (X[:150], y[:150])
    (X_val, y_val) = (X[150:175], y[150:175])
    (X_test, y_test) = (X[175:], y[175:])

    model = MLP([4, 8, 1])
    runner = Runner(model)
    hist = runner.fit((X_train, y_train), (X_val, y_val), epochs=2, batch_size=32, lr=1e-2)
    res = runner.evaluate(X_test, y_test)
    assert "accuracy" in res
    assert isinstance(res["accuracy"], float)

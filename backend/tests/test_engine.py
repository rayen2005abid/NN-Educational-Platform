"""Engine behaviour: shapes, generality, optimizers, learning."""
import numpy as np
import pytest

from cnn import Sequential, analyze_architecture, fit, make_optimizer
from cnn.errors import ShapeError
from cnn.optimizers import Adam, GradientDescent, Momentum, RMSprop
from imgdata import get_dataset, split_arrays

CONV = {"type": "conv", "filters": 4, "kernel_size": 3, "padding": "same", "activation": "relu"}
POOL = {"type": "maxpool", "pool_size": 2}


# ------------------------------------------------------------ shape rules
def test_output_size_formula_and_params():
    rep = analyze_architecture([{"type": "conv", "filters": 8, "kernel_size": 5, "stride": 2, "padding": 1,
                                 "activation": "relu"}, {"type": "flatten"}], (3, 28, 28), 10)
    assert rep["ok"]
    conv = rep["layers"][0]
    assert conv["output_shape"] == [8, 13, 13]                    # floor((28+2-5)/2)+1
    assert conv["params"] == 8 * 3 * 5 * 5 + 8
    assert rep["layers"][-2]["output_shape"] == [10]               # head sized from the classes
    assert rep["layers"][-1]["type"] == "softmax"


def test_dense_without_flatten_is_rejected_with_hint():
    rep = analyze_architecture([CONV, {"type": "dense", "units": 5}], (1, 8, 8), 4)
    assert not rep["ok"] and "Flatten" in rep["error"]


def test_kernel_larger_than_input_is_rejected():
    rep = analyze_architecture([{"type": "conv", "filters": 2, "kernel_size": 7}], (1, 5, 5), 3)
    assert not rep["ok"] and "larger than the input" in rep["error"]


def test_pooling_after_flatten_is_rejected():
    rep = analyze_architecture([{"type": "flatten"}, POOL], (1, 8, 8), 3)
    assert not rep["ok"]


def test_too_many_pools_detected():
    rep = analyze_architecture([POOL] * 4, (1, 8, 8), 3)
    assert not rep["ok"]


def test_from_blocks_raises_shape_error():
    with pytest.raises(ShapeError):
        Sequential.from_blocks([{"type": "dense", "units": 3}], (1, 8, 8), 4)


def test_receptive_field_grows():
    rep = analyze_architecture([CONV, POOL, CONV, POOL, {"type": "flatten"}], (1, 16, 16), 4)
    rfs = [r["receptive_field"] for r in rep["layers"] if r["type"] in ("conv", "maxpool")]
    assert rfs == sorted(rfs) and rfs[-1] > rfs[0]


# --------------------------------------------------------------- generality
@pytest.mark.parametrize("shape,classes", [((1, 28, 28), 10), ((3, 16, 16), 4), ((2, 12, 20), 7), ((4, 9, 9), 2)])
def test_nothing_is_hard_coded(shape, classes):
    """Input dims and class count only come from arguments."""
    m = Sequential.from_blocks([CONV, POOL, {"type": "gap"}], shape, classes, seed=0)
    x = np.random.default_rng(0).random((5,) + shape).astype(np.float32)
    p = m.predict_proba(x)
    assert p.shape == (5, classes)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, rtol=1e-4)


def test_custom_dataset_split_is_stratified():
    X = np.random.default_rng(0).random((300, 3, 10, 10)).astype(np.float32)
    y = np.repeat(np.arange(5), 60)
    ds = split_arrays(X, y, [str(i) for i in range(5)], "x", seed=1)
    assert ds.input_shape == (3, 10, 10) and ds.num_classes == 5
    assert len(ds.X_train) + len(ds.X_val) + len(ds.X_test) == 300
    for c in range(5):
        assert (ds.y_test == c).sum() == round(60 * 0.15)


def test_same_seed_same_weights():
    a = Sequential.from_blocks([CONV, {"type": "flatten"}], (1, 8, 8), 3, seed=5)
    b = Sequential.from_blocks([CONV, {"type": "flatten"}], (1, 8, 8), 3, seed=5)
    c = Sequential.from_blocks([CONV, {"type": "flatten"}], (1, 8, 8), 3, seed=6)
    assert all(np.array_equal(p, q) for p, q in zip(a.params(), b.params()))
    assert not np.array_equal(a.params()[0], c.params()[0])


# ----------------------------------------------------------------- optimizers
def _one_step(opt, steps=2):
    p, g = np.array([1.0, -2.0]), np.array([0.5, 0.25])
    for _ in range(steps):
        opt.step([p], [g])
    return p


def test_gradient_descent_update():
    np.testing.assert_allclose(_one_step(GradientDescent(lr=0.1), 2), [1 - 0.1, -2 - 0.05])


def test_momentum_update():
    # v1 = -lr*g ; v2 = mu*v1 - lr*g
    lr, mu = 0.1, 0.9
    g = np.array([0.5, 0.25])
    v1 = -lr * g
    v2 = mu * v1 - lr * g
    np.testing.assert_allclose(_one_step(Momentum(lr=lr, momentum=mu), 2), np.array([1.0, -2.0]) + v1 + v2)


def test_rmsprop_update():
    lr, rho, eps = 0.01, 0.9, 1e-8
    g = np.array([0.5, 0.25])
    s = (1 - rho) * g ** 2
    first = np.array([1.0, -2.0]) - lr * g / (np.sqrt(s) + eps)
    np.testing.assert_allclose(_one_step(RMSprop(lr=lr, rho=rho, eps=eps), 1), first)


def test_adam_first_step_is_lr_sign():
    """With bias correction the first Adam step is ~ lr * sign(g)."""
    p = _one_step(Adam(lr=0.01), 1)
    np.testing.assert_allclose(p, np.array([1.0, -2.0]) - 0.01, atol=1e-6)


def test_weight_decay_only_on_weights():
    opt = GradientDescent(lr=0.1, weight_decay=0.5)
    W, b = np.ones((2, 2)), np.ones(2)
    opt.step([W, b], [np.zeros((2, 2)), np.zeros(2)])
    np.testing.assert_allclose(W, 1 - 0.1 * 0.5)
    np.testing.assert_allclose(b, 1.0)


# ------------------------------------------------------------------ learning
@pytest.mark.parametrize("name,lr", [("gd", 0.1), ("momentum", 0.05), ("rmsprop", 0.003), ("adam", 0.01)])
def test_every_optimizer_reduces_loss(name, lr):
    ds = get_dataset("shapes", n_train=300)
    m = Sequential.from_blocks([CONV, POOL, {"type": "flatten"}], ds.input_shape, ds.num_classes, seed=0)
    h = fit(m, make_optimizer(name, lr=lr), ds.X_train, ds.y_train, ds.X_val, ds.y_val, epochs=4, batch_size=32)
    assert h["train_loss"][-1] < h["train_loss"][0]


def test_cnn_overfits_tiny_set_to_near_100():
    ds = get_dataset("shapes", n_train=64)
    m = Sequential.from_blocks([CONV, POOL, {"type": "flatten"}], ds.input_shape, ds.num_classes, seed=0)
    h = fit(m, make_optimizer("adam", lr=0.01), ds.X_train, ds.y_train, epochs=40, batch_size=16)
    assert h["train_acc"][-1] > 0.95


def test_stop_flag_stops_training():
    ds = get_dataset("shapes", n_train=200)
    m = Sequential.from_blocks([{"type": "flatten"}], ds.input_shape, ds.num_classes)
    calls = {"n": 0}

    def stop():
        calls["n"] += 1
        return calls["n"] > 3

    h = fit(m, make_optimizer("gd", lr=0.1), ds.X_train, ds.y_train, epochs=10, batch_size=16, should_stop=stop)
    assert len(h["epoch"]) <= 1

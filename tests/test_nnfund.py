from pathlib import Path
import numpy as np
import pytest
import torch
import torch.nn as nn

from ng.nnfund import (
    McCullochPitts,
    Linear,
    ReLU,
    Sigmoid,
    Tanh,
    Step,
    Dropout,
    SoftmaxCrossEntropy,
    Sequential,
    SGD,
    MomentumSGD,
    NesterovSGD,
    grad_check,
    build_numpy_baseline,
)


def test_mp_neuron_truth_tables():
    # 1. AND gate
    and_table = McCullochPitts.truth_table("and")
    assert and_table[(0, 0)] == 0
    assert and_table[(0, 1)] == 0
    assert and_table[(1, 0)] == 0
    assert and_table[(1, 1)] == 1

    # 2. OR gate
    or_table = McCullochPitts.truth_table("or")
    assert or_table[(0, 0)] == 0
    assert or_table[(0, 1)] == 1
    assert or_table[(1, 0)] == 1
    assert or_table[(1, 1)] == 1

    # 3. NOT gate
    not_table = McCullochPitts.truth_table("not")
    assert not_table[(0,)] == 1
    assert not_table[(1,)] == 0


def test_grad_check_relative_error_below_1e6():
    rng = np.random.RandomState(42)

    # 1. Linear layer
    x = rng.randn(4, 5).astype(np.float64)
    target = rng.randn(4, 3).astype(np.float64)
    layer = Linear(5, 3, rng=rng)

    def f_linear():
        out = layer.forward(x)
        return 0.5 * float(np.sum((out - target) ** 2))

    # Analytical gradient
    out = layer.forward(x)
    grad_out = (out - target)
    layer.backward(grad_out)

    err = grad_check(f_linear, layer.params, layer.grads, eps=1e-5)
    assert err < 1e-6, f"Linear grad_check failed with relative error: {err}"

    # 2. Sigmoid activation
    x_sig = rng.randn(4, 6).astype(np.float64)
    sig = Sigmoid()
    t_sig = rng.randn(4, 6).astype(np.float64)

    def f_sig():
        out = sig.forward(x_sig)
        return 0.5 * float(np.sum((out - t_sig) ** 2))

    out_s = sig.forward(x_sig)
    grad_x_s = sig.backward(out_s - t_sig)

    # Test numerical gradient on x_sig
    x_copy = [x_sig]
    err_sig = grad_check(f_sig, x_copy, [grad_x_s], eps=1e-5)
    assert err_sig < 1e-6, f"Sigmoid grad_check failed with relative error: {err_sig}"

    # 3. Tanh activation
    x_tanh = rng.randn(4, 6).astype(np.float64)
    tanh = Tanh()
    t_tanh = rng.randn(4, 6).astype(np.float64)

    def f_tanh():
        out = tanh.forward(x_tanh)
        return 0.5 * float(np.sum((out - t_tanh) ** 2))

    out_t = tanh.forward(x_tanh)
    grad_x_t = tanh.backward(out_t - t_tanh)
    err_tanh = grad_check(f_tanh, [x_tanh], [grad_x_t], eps=1e-5)
    assert err_tanh < 1e-6, f"Tanh grad_check failed with relative error: {err_tanh}"

    # 4. SoftmaxCrossEntropy
    logits = rng.randn(4, 6).astype(np.float64)
    y = np.array([0, 2, 5, 1], dtype=np.int64)
    criterion = SoftmaxCrossEntropy()

    def f_ce():
        return criterion.forward(logits, y)

    _ = criterion.forward(logits, y)
    grad_logits = criterion.backward()
    err_ce = grad_check(f_ce, [logits], [grad_logits], eps=1e-5)
    assert err_ce < 1e-6, f"SoftmaxCrossEntropy grad_check failed with relative error: {err_ce}"


def test_xor_solved_by_2_4_1_mlp():
    rng = np.random.RandomState(42)
    # Inputs and binary XOR targets
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    y = np.array([[0.0], [1.0], [1.0], [0.0]], dtype=np.float64)

    # Architecture: 2 -> 4 (Tanh) -> 1 (Sigmoid)
    l1 = Linear(2, 4, rng=rng)
    act1 = Tanh()
    l2 = Linear(4, 1, rng=rng)
    act2 = Sigmoid()

    net = Sequential(l1, act1, l2, act2)
    optimizer = MomentumSGD(net.params, lr=0.1, momentum=0.9)

    for step in range(800):
        out = net.forward(X)
        # MSE loss
        diff = (out - y)
        loss = 0.5 * float(np.mean(diff ** 2))
        grad_out = diff / 4.0
        net.backward(grad_out)
        optimizer.step(net.grads)
        net.zero_grad()

    preds = net.forward(X)
    rounded = (preds >= 0.5).astype(np.float64)
    np.testing.assert_array_equal(rounded, y)


def test_numpy_forward_equals_same_weight_pytorch_mlp():
    rng = np.random.RandomState(42)
    torch.manual_seed(42)

    # Define PyTorch model in double precision (float64)
    pt_l1 = nn.Linear(10, 8, dtype=torch.float64)
    pt_l2 = nn.Linear(8, 4, dtype=torch.float64)
    pt_mlp = nn.Sequential(pt_l1, nn.ReLU(), pt_l2)

    # Define NumPy Sequential
    np_l1 = Linear(10, 8, rng=rng)
    np_l2 = Linear(8, 4, rng=rng)
    np_mlp = Sequential(np_l1, ReLU(), np_l2)

    # Copy PyTorch weights to NumPy (note transpose on weight matrix)
    np_l1.W = pt_l1.weight.detach().numpy().T.copy()
    np_l1.b = pt_l1.bias.detach().numpy().copy()
    np_l2.W = pt_l2.weight.detach().numpy().T.copy()
    np_l2.b = pt_l2.bias.detach().numpy().copy()

    # Input tensor
    x_np = rng.randn(5, 10).astype(np.float64)
    x_pt = torch.tensor(x_np, dtype=torch.float64)

    np_out = np_mlp.forward(x_np)
    with torch.no_grad():
        pt_out = pt_mlp(x_pt).numpy()

    max_diff = np.max(np.abs(np_out - pt_out))
    assert max_diff < 1e-8, f"NumPy output deviated from PyTorch output: max_diff={max_diff}"


def test_baseline_architecture_and_save_load(tmp_path: Path):
    model = build_numpy_baseline(in_dim=262, hidden=(256, 128, 64), n_classes=6, dropout=0.3)
    x = np.random.randn(4, 262).astype(np.float64)

    model.eval()
    out1 = model.forward(x)
    assert out1.shape == (4, 6)

    # Save and reload
    save_file = tmp_path / "baseline.npz"
    model.save(save_file)
    assert save_file.exists()

    model2 = build_numpy_baseline(in_dim=262, hidden=(256, 128, 64), n_classes=6, dropout=0.3)
    model2.eval()
    model2.load(save_file)
    out2 = model2.forward(x)

    np.testing.assert_allclose(out1, out2, atol=1e-10)

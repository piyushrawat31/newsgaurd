"""Tests for learning rules: Hebbian, Oja's rule, LMS, competitive learning, and RBM."""

from __future__ import annotations
import numpy as np
import pytest

from ng.rules import (
    hebbian_learning,
    ojas_rule,
    perceptron_lms,
    competitive_learning,
    RestrictedBoltzmannMachine,
)


def test_hebbian_norm_grows():
    rng = np.random.RandomState(42)
    # Generate positively correlated data
    x = rng.randn(50, 10) + 1.0
    w_init = rng.randn(10) * 0.1
    norm_init = np.linalg.norm(w_init)

    w_final, history = hebbian_learning(x, w_init, lr=0.01, epochs=20)
    norm_final = np.linalg.norm(w_final)

    assert norm_final > norm_init
    assert history[-1] > history[0]


def test_ojas_rule_converges_to_first_principal_component():
    rng = np.random.RandomState(42)
    # Synthetic data with dominant principal axis along first coordinate
    cov = np.diag([5.0, 1.0, 0.5, 0.2, 0.1])
    x = rng.multivariate_normal(mean=np.zeros(5), cov=cov, size=500)
    # Mean-center the inputs
    x_centered = x - np.mean(x, axis=0)

    # First principal component via SVD
    _, _, vt = np.linalg.svd(x_centered, full_matrices=False)
    pc1 = vt[0]

    w_init = rng.randn(5)
    w_init = w_init / np.linalg.norm(w_init)

    w_oja = ojas_rule(x_centered, w_init, lr=0.01, epochs=50)

    # Cosine similarity magnitude must be > 0.95
    cosine_sim = abs(np.dot(w_oja, pc1)) / (np.linalg.norm(w_oja) * np.linalg.norm(pc1))
    assert cosine_sim > 0.95
    # Oja's rule enforces unit norm
    assert abs(np.linalg.norm(w_oja) - 1.0) < 0.05


def test_perceptron_lms_rule():
    rng = np.random.RandomState(42)
    # 6 forensic stats features
    x = rng.randn(100, 6)
    true_w = np.array([1.5, -2.0, 0.5, -1.0, 3.0, -0.5])
    y = np.dot(x, true_w) + rng.randn(100) * 0.05

    w_lms, losses = perceptron_lms(x, y, lr=0.01, epochs=40)
    assert len(w_lms) == 6
    assert losses[-1] < losses[0]


def test_competitive_learning_prototypes():
    rng = np.random.RandomState(42)
    # Generate 6 distinct clusters in 4D space
    centers = rng.randn(6, 4) * 5.0
    x_list = []
    for c in centers:
        x_list.append(c + rng.randn(20, 4) * 0.2)
    x = np.vstack(x_list)

    prototypes = competitive_learning(x, n_prototypes=6, lr=0.05, epochs=30, seed=42)
    assert prototypes.shape == (6, 4)

    # Each cluster center should have at least one close prototype
    for c in centers:
        dists = np.linalg.norm(prototypes - c, axis=1)
        assert np.min(dists) < 2.0


def test_rbm_free_energy_higher_on_edited_patches():
    rng = np.random.RandomState(42)
    # Train RBM on clean binary patterns (low entropy / clean textures)
    clean_patches = (rng.rand(100, 256) < 0.2).astype(np.float32)

    rbm = RestrictedBoltzmannMachine(n_visible=256, n_hidden=32, lr=0.05, rng=rng)
    rbm.train(clean_patches, epochs=20, batch_size=16)

    # Clean test patches vs noisy/edited patches (high entropy / tampered)
    clean_test = (rng.rand(20, 256) < 0.2).astype(np.float32)
    edited_test = (rng.rand(20, 256) < 0.7).astype(np.float32)

    fe_clean = rbm.free_energy(clean_test).mean()
    fe_edited = rbm.free_energy(edited_test).mean()

    # Edited patches have higher free energy (less probable under the model)
    assert fe_edited > fe_clean


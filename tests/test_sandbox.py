"""Tests for sandbox demonstrations: broadcasting, inner products, SVD, and gradient checks."""

from __future__ import annotations
from pathlib import Path
import pytest

from ng.sandbox import (
    demo_broadcasting,
    demo_inner_products_and_reshape,
    demo_svd_scree,
    demo_grad_check_plot,
    run_all_sandbox_demos,
)


def test_sandbox_demos_create_all_figures():
    out_dir = Path("docs/fig")
    out_dir.mkdir(parents=True, exist_ok=True)

    f1 = demo_broadcasting(out_dir=out_dir)
    assert f1.exists()
    assert f1.name == "sandbox_broadcasting.png"

    f2 = demo_inner_products_and_reshape(out_dir=out_dir)
    assert f2.exists()
    assert f2.name == "sandbox_inner_products.png"

    f3 = demo_svd_scree(out_dir=out_dir)
    assert f3.exists()
    assert f3.name == "sandbox_svd_scree.png"

    f4 = demo_grad_check_plot(out_dir=out_dir)
    assert f4.exists()
    assert f4.name == "sandbox_grad_check.png"


def test_run_all_sandbox_demos():
    figs = run_all_sandbox_demos()
    assert len(figs) == 4
    for p in figs:
        assert p.exists()


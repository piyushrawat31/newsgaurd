import random
import time
import numpy as np
import torch
import pytest

from ng.utils import seed_everything, get_device, Timer


def test_seed_everything_determinism():
    seed_everything(123)
    py_val1 = random.random()
    np_val1 = np.random.rand(5)
    torch_val1 = torch.rand(5)

    seed_everything(123)
    py_val2 = random.random()
    np_val2 = np.random.rand(5)
    torch_val2 = torch.rand(5)

    assert py_val1 == py_val2
    np.testing.assert_allclose(np_val1, np_val2)
    assert torch.equal(torch_val1, torch_val2)


def test_get_device():
    dev = get_device("cpu")
    assert isinstance(dev, torch.device)
    assert dev.type == "cpu"

    dev_auto = get_device("auto")
    assert isinstance(dev_auto, torch.device)
    assert dev_auto.type in ("cuda", "mps", "cpu")


def test_timer_context():
    with Timer() as t:
        time.sleep(0.05)
    assert t.elapsed >= 0.04
    assert isinstance(t.elapsed, float)

"""From-scratch NumPy deep learning fundamentals: Linear, ReLU, Dropout, SoftmaxCrossEntropy, SGD/Momentum/Nesterov."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import numpy as np


class McCullochPitts:
    """McCulloch-Pitts artificial neuron with binary threshold activation."""

    def __init__(self, weights: Union[List[float], np.ndarray], threshold: float) -> None:
        self.weights = np.asarray(weights, dtype=np.float64)
        self.threshold = float(threshold)

    def activate(self, inputs: Union[List[int], np.ndarray]) -> int:
        """Compute binary activation: 1 if weighted sum >= threshold else 0."""
        x = np.asarray(inputs, dtype=np.float64)
        total = np.dot(self.weights, x)
        return int(total >= self.threshold)

    def __call__(self, inputs: Union[List[int], np.ndarray]) -> int:
        return self.activate(inputs)

    @classmethod
    def and_gate(cls) -> McCullochPitts:
        """AND gate: 2 inputs, weights [1, 1], threshold 2."""
        return cls(weights=[1.0, 1.0], threshold=2.0)

    @classmethod
    def or_gate(cls) -> McCullochPitts:
        """OR gate: 2 inputs, weights [1, 1], threshold 1."""
        return cls(weights=[1.0, 1.0], threshold=1.0)

    @classmethod
    def not_gate(cls) -> McCullochPitts:
        """NOT gate: 1 input, weight [-1], threshold 0."""
        return cls(weights=[-1.0], threshold=0.0)

    @classmethod
    def truth_table(cls, gate_type: str = "and") -> Dict[Tuple[int, ...], int]:
        """Generate full truth table for the specified standard gate."""
        if gate_type.lower() == "and":
            gate = cls.and_gate()
            inputs = [(0, 0), (0, 1), (1, 0), (1, 1)]
        elif gate_type.lower() == "or":
            gate = cls.or_gate()
            inputs = [(0, 0), (0, 1), (1, 0), (1, 1)]
        elif gate_type.lower() == "not":
            gate = cls.not_gate()
            inputs = [(0,), (1,)]
        else:
            raise ValueError(f"Unknown gate type: {gate_type}")

        return {inp: gate(inp) for inp in inputs}


class Layer:
    """Abstract base class for all neural network layers."""

    def __init__(self) -> None:
        self.training: bool = True

    def forward(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @property
    def params(self) -> List[np.ndarray]:
        return []

    @property
    def grads(self) -> List[np.ndarray]:
        return []


class Linear(Layer):
    """Fully connected linear layer with He (Kaiming normal) initialization."""

    def __init__(self, in_dim: int, out_dim: int, rng: Optional[np.random.RandomState] = None) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        generator = rng if rng is not None else np.random.RandomState()

        # He normal initialization: std = sqrt(2 / in_dim)
        std = np.sqrt(2.0 / in_dim)
        self.W = generator.normal(0.0, std, size=(in_dim, out_dim)).astype(np.float64)
        self.b = np.zeros(out_dim, dtype=np.float64)

        self.grad_W = np.zeros_like(self.W)
        self.grad_b = np.zeros_like(self.b)
        self.x: Optional[np.ndarray] = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = np.asarray(x, dtype=np.float64)
        return self.x @ self.W + self.b

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        grad_out = np.asarray(grad_output, dtype=np.float64)
        grad_x = grad_out @ self.W.T
        self.grad_W = self.x.T @ grad_out
        self.grad_b = np.sum(grad_out, axis=0)
        return grad_x

    @property
    def params(self) -> List[np.ndarray]:
        return [self.W, self.b]

    @property
    def grads(self) -> List[np.ndarray]:
        return [self.grad_W, self.grad_b]


class ReLU(Layer):
    """Rectified Linear Unit activation."""

    def __init__(self) -> None:
        super().__init__()
        self.x: Optional[np.ndarray] = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = np.asarray(x, dtype=np.float64)
        return np.maximum(0.0, self.x)

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        grad_out = np.asarray(grad_output, dtype=np.float64)
        return grad_out * (self.x > 0.0).astype(np.float64)


class Sigmoid(Layer):
    """Sigmoid activation with clipping for numerical stability."""

    def __init__(self) -> None:
        super().__init__()
        self.out: Optional[np.ndarray] = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        clipped = np.clip(np.asarray(x, dtype=np.float64), -500.0, 500.0)
        self.out = 1.0 / (1.0 + np.exp(-clipped))
        return self.out

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        grad_out = np.asarray(grad_output, dtype=np.float64)
        return grad_out * self.out * (1.0 - self.out)


class Tanh(Layer):
    """Hyperbolic tangent activation."""

    def __init__(self) -> None:
        super().__init__()
        self.out: Optional[np.ndarray] = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.out = np.tanh(np.asarray(x, dtype=np.float64))
        return self.out

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        grad_out = np.asarray(grad_output, dtype=np.float64)
        return grad_out * (1.0 - self.out ** 2)


class Step(Layer):
    """Heaviside step activation (threshold at 0.0)."""

    def __init__(self, threshold: float = 0.0) -> None:
        super().__init__()
        self.threshold = threshold

    def forward(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=np.float64) >= self.threshold).astype(np.float64)

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        # Zero gradient almost everywhere
        return np.zeros_like(grad_output, dtype=np.float64)


class Dropout(Layer):
    """Inverted dropout layer."""

    def __init__(self, p: float = 0.3, rng: Optional[np.random.RandomState] = None) -> None:
        super().__init__()
        self.p = float(p)
        self.generator = rng if rng is not None else np.random.RandomState()
        self.mask: Optional[np.ndarray] = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if not self.training or self.p <= 0.0:
            self.mask = None
            return arr
        # Inverted dropout: keep probability is (1 - p)
        keep_prob = 1.0 - self.p
        self.mask = (self.generator.uniform(0.0, 1.0, size=arr.shape) >= self.p).astype(np.float64) / keep_prob
        return arr * self.mask

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        grad_out = np.asarray(grad_output, dtype=np.float64)
        if not self.training or self.mask is None:
            return grad_out
        return grad_out * self.mask


class SoftmaxCrossEntropy:
    """Softmax with categorical cross-entropy loss."""

    def __init__(self) -> None:
        self.probs: Optional[np.ndarray] = None
        self.targets: Optional[np.ndarray] = None
        self.class_weights: Optional[np.ndarray] = None

    def forward(
        self,
        logits: np.ndarray,
        targets: np.ndarray,
        class_weights: Optional[np.ndarray] = None,
    ) -> float:
        """Compute softmax probabilities and categorical cross-entropy loss.

        Args:
            logits: Unnormalized logits of shape (N, C).
            targets: Class labels of shape (N,) with integer values 0 <= y < C.
            class_weights: Optional class weighting array of shape (C,).

        Returns:
            float: Scalar mean loss.
        """
        z = np.asarray(logits, dtype=np.float64)
        shift = z - np.max(z, axis=-1, keepdims=True)
        exp_shift = np.exp(shift)
        self.probs = exp_shift / np.sum(exp_shift, axis=-1, keepdims=True)

        self.targets = np.asarray(targets, dtype=np.int64)
        self.class_weights = np.asarray(class_weights, dtype=np.float64) if class_weights is not None else None

        n_samples = z.shape[0]
        correct_conf = self.probs[np.arange(n_samples), self.targets]
        log_probs = np.log(np.maximum(correct_conf, 1e-15))

        if self.class_weights is not None:
            sample_w = self.class_weights[self.targets]
            loss = -np.sum(sample_w * log_probs) / (np.sum(sample_w) + 1e-12)
        else:
            loss = -np.mean(log_probs)

        return float(loss)

    def backward(self) -> np.ndarray:
        """Compute gradient with respect to logits."""
        n_samples = self.probs.shape[0]
        grad = self.probs.copy()
        grad[np.arange(n_samples), self.targets] -= 1.0

        if self.class_weights is not None:
            sample_w = self.class_weights[self.targets][:, None]
            grad = grad * sample_w / (np.sum(self.class_weights[self.targets]) + 1e-12)
        else:
            grad /= float(n_samples)

        return grad


class Sequential:
    """Sequential container of neural network layers."""

    def __init__(self, *layers: Layer) -> None:
        self.layers: List[Layer] = list(layers)

    def add(self, layer: Layer) -> None:
        self.layers.append(layer)

    def train(self, mode: bool = True) -> None:
        """Set training mode for all layers (e.g. Dropout)."""
        for layer in self.layers:
            layer.training = mode

    def eval(self) -> None:
        """Set evaluation mode for all layers."""
        self.train(False)

    def forward(self, x: np.ndarray) -> np.ndarray:
        out = x
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x)

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        grad = grad_output
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    @property
    def params(self) -> List[np.ndarray]:
        res = []
        for layer in self.layers:
            res.extend(layer.params)
        return res

    @property
    def grads(self) -> List[np.ndarray]:
        res = []
        for layer in self.layers:
            res.extend(layer.grads)
        return res

    def zero_grad(self) -> None:
        for p, g in zip(self.params, self.grads):
            g.fill(0.0)

    def save(self, filepath: Union[str, Path]) -> None:
        """Save model parameters to an npz file."""
        arrays = {f"param_{i}": p for i, p in enumerate(self.params)}
        np.savez(filepath, **arrays)

    def load(self, filepath: Union[str, Path]) -> None:
        """Load model parameters from an npz file."""
        data = np.load(filepath)
        for i, p in enumerate(self.params):
            key = f"param_{i}"
            if key in data:
                np.copyto(p, data[key])


class Optimizer:
    """Base class for NumPy optimizers."""

    def __init__(self, params: List[np.ndarray], lr: float = 0.01, weight_decay: float = 0.0) -> None:
        self.params = params
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)

    def step(self, grads: List[np.ndarray]) -> None:
        raise NotImplementedError


class SGD(Optimizer):
    """Standard Stochastic Gradient Descent."""

    def step(self, grads: List[np.ndarray]) -> None:
        for p, g in zip(self.params, grads):
            d_p = g + self.weight_decay * p
            p -= self.lr * d_p


class MomentumSGD(Optimizer):
    """Stochastic Gradient Descent with Classical Momentum."""

    def __init__(
        self,
        params: List[np.ndarray],
        lr: float = 0.01,
        momentum: float = 0.9,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(params, lr, weight_decay)
        self.momentum = float(momentum)
        self.velocities = [np.zeros_like(p) for p in params]

    def step(self, grads: List[np.ndarray]) -> None:
        for p, g, v in zip(self.params, grads, self.velocities):
            d_p = g + self.weight_decay * p
            v[:] = self.momentum * v + d_p
            p -= self.lr * v


class NesterovSGD(Optimizer):
    """Stochastic Gradient Descent with Nesterov Accelerated Gradient."""

    def __init__(
        self,
        params: List[np.ndarray],
        lr: float = 0.01,
        momentum: float = 0.9,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(params, lr, weight_decay)
        self.momentum = float(momentum)
        self.velocities = [np.zeros_like(p) for p in params]

    def step(self, grads: List[np.ndarray]) -> None:
        for p, g, v in zip(self.params, grads, self.velocities):
            d_p = g + self.weight_decay * p
            v[:] = self.momentum * v + d_p
            nesterov_update = d_p + self.momentum * v
            p -= self.lr * nesterov_update


def grad_check(
    f: Callable[[], float],
    params: List[np.ndarray],
    grads: List[np.ndarray],
    eps: float = 1e-5,
) -> float:
    """Verify analytic gradients via central finite differences in float64.

    Args:
        f: Scalar loss function returning current loss.
        params: List of parameter arrays to check.
        grads: List of analytic gradient arrays.
        eps: Finite difference step size.

    Returns:
        float: Maximum relative gradient error across all parameters.
    """
    max_rel_error = 0.0

    for p, g in zip(params, grads):
        num_g = np.zeros_like(p, dtype=np.float64)
        it = np.nditer(p, flags=["multi_index"], op_flags=["readwrite"])

        while not it.finished:
            idx = it.multi_index
            old_val = float(p[idx])

            # Forward step
            p[idx] = old_val + eps
            loss_pos = f()

            # Backward step
            p[idx] = old_val - eps
            loss_neg = f()

            # Restore original value
            p[idx] = old_val

            num_g[idx] = (loss_pos - loss_neg) / (2.0 * eps)
            it.iternext()

        abs_diff = np.abs(num_g - g)
        scale = np.maximum(np.abs(num_g), np.abs(g)) + 1e-12
        rel_errors = abs_diff / scale
        param_max = float(np.max(rel_errors))
        if param_max > max_rel_error:
            max_rel_error = param_max

    return max_rel_error


def build_numpy_baseline(
    in_dim: int = 262,
    hidden: Tuple[int, ...] = (256, 128, 64),
    n_classes: int = 6,
    dropout: float = 0.3,
    rng: Optional[np.random.RandomState] = None,
) -> Sequential:
    """Build the from-scratch NumPy fusion MLP baseline: 262 -> 256 -> 128 -> 64 -> 6.

    Features: 128 PCA of image vector + 128 SVD of TF-IDF title + 6 forensic stats = 262.

    Args:
        in_dim: Total input feature dimension (default 262).
        hidden: Hidden layer dimensions (default 256, 128, 64).
        n_classes: Number of classification categories (default 6).
        dropout: Inverted dropout probability (default 0.3).
        rng: Optional RandomState for deterministic initialization.

    Returns:
        Sequential: Initialized NumPy MLP model.
    """
    layers: List[Layer] = []
    prev_dim = in_dim

    for h_dim in hidden:
        layers.append(Linear(prev_dim, h_dim, rng=rng))
        layers.append(ReLU())
        if dropout > 0.0:
            layers.append(Dropout(dropout, rng=rng))
        prev_dim = h_dim

    layers.append(Linear(prev_dim, n_classes, rng=rng))
    return Sequential(*layers)

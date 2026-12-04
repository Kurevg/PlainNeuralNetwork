"""The :class:`Network` class: structure, parameters and forward pass.

The network follows the column-vector convention of DOCS.md 9: samples are the
columns of a matrix, layer ``l`` computes ``a_l = W_l x_{l-1} + b_l`` and
``z_l = f_l(a_l)``. The output activation and the loss form a fixed pair
(DOCS.md 1.3), so the loss name is derived from the output activation.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from plainnn.core.activations import (
    HIDDEN_ACTIVATIONS,
    OUTPUT_ACTIVATIONS,
    sigmoid,
    softmax,
)
from plainnn.core.initializers import INIT_NAMES, init_weights, resolve_init, zero_bias
from plainnn.core.losses import LOSS_FOR_OUTPUT, compute_loss, output_delta

__all__ = ["Network"]

_OUTPUT_FUNCTIONS: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "sigmoid": sigmoid,
    "softmax": softmax,
}

_LOSS_LABELS: Dict[str, str] = {
    "mse": "MSE",
    "cross_entropy": "cross-entropy",
}


class Network:
    """A fully connected feed-forward network.

    The class owns the parameters of the network and evaluates the forward
    pass. The backward pass and the plain gradient descent step live here as
    well; the training loop and the persistence are separate
    responsibilities and are not implemented here.
    """

    def __init__(
        self,
        layer_sizes: Sequence[int],
        hidden_activation: str = "sigmoid",
        output_activation: str = "sigmoid",
        init: str = "auto",
        rng: Optional[np.random.Generator] = None,
        weights: Optional[Sequence[np.ndarray]] = None,
        biases: Optional[Sequence[np.ndarray]] = None,
    ) -> None:
        """Create a network and initialize (or accept) its parameters.

        Args:
            layer_sizes: Sizes of the layers, input layer first. At least two
                positive integers are required.
            hidden_activation: Name of the hidden activation, one of
                ``"sigmoid"``, ``"tanh"`` or ``"relu"``.
            output_activation: Name of the output activation, ``"sigmoid"`` or
                ``"softmax"``. It selects the loss of the fixed pair.
            init: Name of the weight initializer, ``"auto"``, ``"xavier"`` or
                ``"he"``. The resolved name is stored in :attr:`init_name`.
            rng: Random generator used for the initialization. A fresh
                ``numpy.random.default_rng()`` is created when it is ``None``.
            weights: Optional list of weight matrices with shape
                ``(fan_out, fan_in)``, used when loading a model.
            biases: Optional list of bias vectors with shape ``(fan_out, 1)``,
                used when loading a model.

        Raises:
            ValueError: If any argument is invalid.
        """
        self.layer_sizes = self._validate_layer_sizes(layer_sizes)
        self.hidden_activation = self._validate_hidden_activation(hidden_activation)
        self.output_activation = self._validate_output_activation(output_activation)
        self.init_name = self._validate_init(init)
        self.loss_name = LOSS_FOR_OUTPUT[self.output_activation]

        generator = np.random.default_rng() if rng is None else rng
        if weights is not None or biases is not None:
            self.weights, self.biases = self._accept_parameters(weights, biases)
        else:
            self.weights, self.biases = self._initialize_parameters(generator)

        self.pre_activations: List[np.ndarray] = []
        self.activations: List[np.ndarray] = []
        self.last_input: Optional[np.ndarray] = None

    def _validate_layer_sizes(self, layer_sizes: Sequence[int]) -> List[int]:
        """Return the validated layer sizes as a list of integers."""
        try:
            raw = list(layer_sizes)
        except TypeError as error:
            raise ValueError("layer_sizes must be a sequence of integers") from error
        if len(raw) < 2:
            raise ValueError("layer_sizes must contain at least two layer sizes")
        sizes: List[int] = []
        for size in raw:
            if isinstance(size, bool) or not isinstance(size, (int, np.integer)):
                raise ValueError("every layer size must be a positive integer")
            value = int(size)
            if value <= 0:
                raise ValueError("every layer size must be a positive integer")
            sizes.append(value)
        return sizes

    def _validate_hidden_activation(self, name: str) -> str:
        """Return the validated hidden activation name."""
        key = str(name).strip().lower()
        if key not in HIDDEN_ACTIVATIONS:
            raise ValueError("unknown hidden activation: {0!r}".format(name))
        return key

    def _validate_output_activation(self, name: str) -> str:
        """Return the validated output activation name."""
        key = str(name).strip().lower()
        if key not in OUTPUT_ACTIVATIONS:
            raise ValueError("unknown output activation: {0!r}".format(name))
        return key

    def _validate_init(self, name: str) -> str:
        """Return the resolved initializer name."""
        key = str(name).strip().lower()
        if key not in INIT_NAMES:
            raise ValueError("unknown initializer: {0!r}".format(name))
        return resolve_init(key, self.hidden_activation)

    def _initialize_parameters(
        self, generator: np.random.Generator
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Return freshly initialized weights and zero biases."""
        weights: List[np.ndarray] = []
        biases: List[np.ndarray] = []
        for index in range(len(self.layer_sizes) - 1):
            fan_in = self.layer_sizes[index]
            fan_out = self.layer_sizes[index + 1]
            weights.append(init_weights(self.init_name, fan_in, fan_out, generator))
            biases.append(zero_bias(fan_out))
        return weights, biases

    def _accept_parameters(
        self,
        weights: Optional[Sequence[np.ndarray]],
        biases: Optional[Sequence[np.ndarray]],
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Return the given weights and biases after checking their shapes."""
        layer_count = len(self.layer_sizes) - 1
        if weights is None or biases is None:
            raise ValueError("weights and biases must be given together")
        if len(weights) != layer_count or len(biases) != layer_count:
            raise ValueError(
                "weights and biases must contain {0} entries".format(layer_count)
            )
        checked_weights: List[np.ndarray] = []
        checked_biases: List[np.ndarray] = []
        for index in range(layer_count):
            fan_in = self.layer_sizes[index]
            fan_out = self.layer_sizes[index + 1]
            weight = np.asarray(weights[index], dtype=float)
            bias = np.asarray(biases[index], dtype=float)
            if weight.shape != (fan_out, fan_in):
                raise ValueError(
                    "weights[{0}] must have shape {1}, got {2}".format(
                        index, (fan_out, fan_in), weight.shape
                    )
                )
            if bias.shape != (fan_out, 1):
                raise ValueError(
                    "biases[{0}] must have shape {1}, got {2}".format(
                        index, (fan_out, 1), bias.shape
                    )
                )
            checked_weights.append(weight)
            checked_biases.append(bias)
        return checked_weights, checked_biases

    def _check_input(self, x: np.ndarray) -> np.ndarray:
        """Return ``x`` as a float matrix after checking its shape."""
        matrix = np.asarray(x, dtype=float)
        if matrix.ndim != 2:
            raise ValueError("x must be a matrix of shape (features, m)")
        if matrix.shape[0] != self.layer_sizes[0]:
            raise ValueError(
                "x must have {0} rows, got {1}".format(
                    self.layer_sizes[0], matrix.shape[0]
                )
            )
        return matrix

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Run the forward pass and return the output of the last layer.

        The pre-activations ``a_l`` and the activations ``z_l`` of every layer
        are stored for the later backward pass.

        Args:
            x: Input matrix of shape ``(features, m)``; one column per sample.

        Returns:
            The network output of shape ``(classes, m)``.

        Raises:
            ValueError: If ``x`` is not a matrix or has the wrong number of rows.
        """
        matrix = self._check_input(x)
        hidden = HIDDEN_ACTIVATIONS[self.hidden_activation][0]
        output = _OUTPUT_FUNCTIONS[self.output_activation]

        pre_activations: List[np.ndarray] = []
        activations: List[np.ndarray] = []
        current = matrix
        last = len(self.weights) - 1
        for index, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            a = weight @ current + bias
            z = (output if index == last else hidden)(a)
            pre_activations.append(a)
            activations.append(z)
            current = z

        self.pre_activations = pre_activations
        self.activations = activations
        self.last_input = matrix
        return current

    def backward(self, y: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Compute the gradients of the loss with respect to the parameters.

        The caches of the last :meth:`forward` call are used, so the forward
        pass must run before this method. The output delta comes from
        :func:`plainnn.core.losses.output_delta` (DOCS.md 9.3), the hidden
        deltas apply the derivative of the layer's own activation at every
        layer (DOCS.md 9.4) and the gradients are averaged over the batch
        (DOCS.md 9.5).

        Args:
            y: Target matrix of shape ``(classes, m)``; one column per sample.

        Returns:
            A tuple ``(grad_weights, grad_biases)``. The lists have one
            entry per layer and the entries have the shapes of
            :attr:`weights` and :attr:`biases`.

        Raises:
            RuntimeError: If no forward pass has been run yet.
            ValueError: If the shape of ``y`` does not match the output of the
                last forward pass.
        """
        if self.last_input is None or not self.activations:
            raise RuntimeError("backward() requires a preceding forward() call")
        targets = np.asarray(y, dtype=float)
        y_hat = self.activations[-1]
        if targets.shape != y_hat.shape:
            raise ValueError(
                "y must have shape {0}, got {1}".format(y_hat.shape, targets.shape)
            )

        layer_count = len(self.weights)
        m = int(y_hat.shape[1])
        hidden_prime = HIDDEN_ACTIVATIONS[self.hidden_activation][1]

        deltas: List[Optional[np.ndarray]] = [None] * layer_count
        deltas[layer_count - 1] = output_delta(
            self.output_activation,
            self.pre_activations[-1],
            y_hat,
            targets,
        )
        for index in range(layer_count - 2, -1, -1):
            propagated = self.weights[index + 1].T @ deltas[index + 1]
            deltas[index] = propagated * hidden_prime(self.pre_activations[index])

        inputs = [self.last_input] + list(self.activations[:-1])
        grad_weights: List[np.ndarray] = []
        grad_biases: List[np.ndarray] = []
        for index in range(layer_count):
            delta = deltas[index]
            if delta is None:
                raise RuntimeError("the backward pass did not produce all deltas")
            grad_weights.append((delta @ inputs[index].T) / m)
            grad_biases.append(delta.sum(axis=1, keepdims=True) / m)
        return grad_weights, grad_biases

    def apply_gradients(
        self,
        grad_weights: Sequence[np.ndarray],
        grad_biases: Sequence[np.ndarray],
        lr: float,
    ) -> None:
        """Apply one plain gradient descent step to the parameters.

        The parameters are updated in place:
        ``W_l <- W_l - lr * dJ/dW_l`` and ``b_l <- b_l - lr * dJ/db_l``.

        Args:
            grad_weights: Gradients of the weights, as returned by
                :meth:`backward`.
            grad_biases: Gradients of the biases, as returned by
                :meth:`backward`.
            lr: Learning rate.

        Raises:
            ValueError: If the number of gradients does not match the number
                of layers or if a gradient has the wrong shape.
        """
        layer_count = len(self.weights)
        if len(grad_weights) != layer_count or len(grad_biases) != layer_count:
            raise ValueError(
                "gradients must contain {0} entries".format(layer_count)
            )
        rate = float(lr)
        for index in range(layer_count):
            weight_gradient = np.asarray(grad_weights[index], dtype=float)
            bias_gradient = np.asarray(grad_biases[index], dtype=float)
            if weight_gradient.shape != self.weights[index].shape:
                raise ValueError(
                    "grad_weights[{0}] must have shape {1}, got {2}".format(
                        index, self.weights[index].shape, weight_gradient.shape
                    )
                )
            if bias_gradient.shape != self.biases[index].shape:
                raise ValueError(
                    "grad_biases[{0}] must have shape {1}, got {2}".format(
                        index, self.biases[index].shape, bias_gradient.shape
                    )
                )
            self.weights[index] -= rate * weight_gradient
            self.biases[index] -= rate * bias_gradient

    def loss(self, y_hat: np.ndarray, y: np.ndarray) -> float:
        """Return the loss of the network's fixed activation/loss pair.

        Args:
            y_hat: Predictions of shape ``(classes, m)``.
            y: Targets of shape ``(classes, m)``.

        Returns:
            The loss averaged over the samples.
        """
        return compute_loss(self.output_activation, y_hat, y)

    def predict_scores(self, x: np.ndarray) -> np.ndarray:
        """Return the network output without keeping the forward caches.

        A one dimensional input vector is accepted and produces a one
        dimensional result; a matrix produces a matrix.

        Args:
            x: Input vector of shape ``(features,)`` or matrix of shape
                ``(features, m)``.

        Returns:
            The network output with the same rank as the input.

        Raises:
            ValueError: If ``x`` has the wrong number of rows.
        """
        array = np.asarray(x, dtype=float)
        is_vector = array.ndim == 1
        matrix = array.reshape(-1, 1) if is_vector else array
        result = self._forward_without_cache(self._check_input(matrix))
        return result.reshape(-1) if is_vector else result

    def _forward_without_cache(self, x: np.ndarray) -> np.ndarray:
        """Run the forward pass without touching the stored caches."""
        hidden = HIDDEN_ACTIVATIONS[self.hidden_activation][0]
        output = _OUTPUT_FUNCTIONS[self.output_activation]
        current = x
        last = len(self.weights) - 1
        for index, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            a = weight @ current + bias
            current = (output if index == last else hidden)(a)
        return current

    def parameter_count(self) -> int:
        """Return the total number of trainable parameters."""
        return int(
            sum(int(weight.size) for weight in self.weights)
            + sum(int(bias.size) for bias in self.biases)
        )

    def describe(self) -> str:
        """Return the three line configuration block of DOCS.md 4.4."""
        sizes = " -> ".join(str(size) for size in self.layer_sizes)
        loss_label = _LOSS_LABELS.get(self.loss_name, self.loss_name)
        lines = [
            "Network:            {0}".format(sizes),
            "Hidden activation:  {0}".format(self.hidden_activation),
            "Output:             {0} + {1} loss (fixed pair)".format(
                self.output_activation, loss_label
            ),
        ]
        return "\n".join(lines)

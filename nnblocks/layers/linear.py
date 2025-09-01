import numpy as np
from typing_extensions import override

from .base import Layer


class Linear(Layer):
    """
    Fully connected (dense) layer.

    :param input_dim: Number of input features
    :param output_dim: Number of output features
    """
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.weights = np.random.randn(input_dim, output_dim) * 0.01
        self.bias = np.zeros((1, output_dim))

        self.params = [(self.weights, self.bias)]
        self.grads = [np.zeros_like(self.weights), np.zeros_like(self.bias)]

    @override
    def forward(self, x):
        self.input = x
        return x @ self.weights + self.bias

    @override
    def backward(self, grad_output):
        grad_input = grad_output @ self.weights.T
        self.grads[0][...] = self.input.T @ grad_output
        self.grads[1][...] = np.sum(grad_output, axis=0, keepdims=True)
        return grad_input

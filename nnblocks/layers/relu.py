import numpy as np
from typing_extensions import override

from .base import Layer


class ReLU(Layer):
    """
    ReLU activation layer.
    ReLU(x) = max(0, x)
    """
    def __init__(self):
        super().__init__()
        self.input = None

    @override
    def forward(self, x):
        self.input = x
        return np.maximum(0, x)

    @override
    def backward(self, grad_output):
        grad_input = grad_output * (self.input > 0)
        return grad_input

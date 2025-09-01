import numpy as np
from typing_extensions import override

from .base import Loss


class MSE(Loss):
    def __init__(self):
        super().__init__()
        self.prediction = None
        self.target = None

    @override
    def forward(self, prediction, target):
        self.prediction = prediction
        self.target = target
        return np.mean((prediction - self.target) ** 2)

    @override
    def backward(self):
        n = self.prediction.shape[0]
        grad_input = (2 / n) * (self.prediction - self.target)
        return grad_input

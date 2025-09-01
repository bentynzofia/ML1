class Loss:
    def forward(self, prediction, target):
        """
        Compute the output of the layer for given input.
        """
        raise NotImplementedError("Forward method not implemented.")

    def backward(self):
        """
        Compute the gradient of the loss w.r.t the prediction.

        """
        raise NotImplementedError("Backward method not implemented.")


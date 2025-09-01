class Layer:
    def __init__(self):
        self.params = []
        self.grads = []

    def forward(self, input):
        """
        Compute the output of the layer for given input.
        Should be overridden by subclasses.
        """
        raise NotImplementedError("Forward method not implemented.")

    def backward(self, grads):
        """
        Compute the gradient of the loss w.r.t input, given output gradient.
        Should be overridden by subclasses.
        """
        raise NotImplementedError("Backward method not implemented.")

    def get_parameters(self):
        """
        :return: list of trainable parameters (weights, biases)
        """
        return self.params

    def get_grads(self):
        """
        :return: lists of gradients corresponding to parameters.
        """
        return self.grads

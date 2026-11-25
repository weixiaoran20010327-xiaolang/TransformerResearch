import numpy as np


class SGD:

    def __init__(self, parameters, lr=0.01):
        if lr <= 0:
            raise ValueError("Learning rate must be positive.")

        self.parameters = list(parameters)
        self.lr = lr

    def zero_grad(self):
        for p in self.parameters:
            p.grad = np.zeros_like(p.data)

    def step(self):
        for p in self.parameters:
            p.data -= self.lr * p.grad

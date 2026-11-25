import numpy as np


class Momentum:

    def __init__(self, parameters, lr=0.01, beta=0.9):
        if lr <= 0:
            raise ValueError("Learning rate must be positive.")

        if not (0 <= beta < 1):
            raise ValueError("Momentum coefficient must be in [0, 1).")

        self.parameters = list(parameters)
        self.lr = lr
        self.beta = beta

        self.velocity = [np.zeros_like(p.data) for p in self.parameters]

    def zero_grad(self):
        for p in self.parameters:
            p.grad = np.zeros_like(p.data)

    def update_velocity(self):
        for i in range(len(self.velocity)):
            self.velocity[i] = self.beta * self.velocity[i] + self.parameters[i].grad

    def step(self):
        self.update_velocity()

        for i in range(len(self.parameters)):
            self.parameters[i].data -= self.lr * self.velocity[i]
import numpy as np


class Adam:

    def __init__(self, parameters, lr=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        if lr <= 0:
            raise ValueError("Learning rate must be positive.")

        self.parameters = list(parameters)
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon

        self.momentum = [np.zeros_like(p.data) for p in self.parameters]
        self.velocity = [np.zeros_like(p.data) for p in self.parameters]
        self.t = 0

    def zero_grad(self):
        for p in self.parameters:
            if p.grad is not None:
                p.grad.fill(0.0)

    def update_mv(self):
        for i in range(len(self.momentum)):
            self.momentum[i] = self.beta1 * self.momentum[i] + (1 - self.beta1) * self.parameters[i].grad

        for i in range(len(self.velocity)):
            self.velocity[i] = (self.beta2 * self.velocity[i] +
                                (1 - self.beta2) * self.parameters[i].grad * self.parameters[i].grad)

        self.t += 1.0

    def step(self):
        self.update_mv()

        for i in range(len(self.parameters)):

            momentum_bar = (self.momentum[i] / (1 - self.beta1 ** self.t))
            velocity_bar = (self.velocity[i] / (1 - self.beta2 ** self.t))

            self.parameters[i].data -= self.lr * momentum_bar / (np.sqrt(velocity_bar) + self.epsilon)

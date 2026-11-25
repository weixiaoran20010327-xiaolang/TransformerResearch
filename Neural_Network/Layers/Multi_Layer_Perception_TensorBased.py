import numpy as np

from Neural_Network.Layers.Linear_Layer import Linear_Layer

class Tensor_based_MLP:

    def __init__(self, n_inputs, layer_sizes, activation="tanh"):

        # Validate input dimension
        if not isinstance(n_inputs, int) or isinstance(n_inputs, bool) or n_inputs <= 0:
            raise ValueError("n_inputs must be a positive integer.")

        # Validate layer sizes
        if not isinstance(layer_sizes, (list, tuple)) or len(layer_sizes) == 0:
            raise ValueError("layer_sizes must be a non-empty list or tuple.")

        if any(
                not isinstance(m, int) or isinstance(m, bool) or m <= 0
                for m in layer_sizes
        ):
            raise ValueError("Each layer size must be a positive integer.")

        # Validate activation function
        if activation not in ("tanh", "relu", "sigmoid"):
            raise ValueError("Unsupported activation function.")

        self.n_inputs = n_inputs
        self.layer_sizes = layer_sizes
        self.activation = activation

        self.layers = []

        n = self.n_inputs
        for m in self.layer_sizes:

            layer = Linear_Layer(n, m)

            self.layers.append(layer)

            n = m

    def forward(self, x):

        for i, layer in enumerate(self.layers):

            x = layer.forward(x)

            if i < len(self.layers) - 1:

                if self.activation == "tanh":
                    x = x.tanh()

                elif self.activation == "relu":
                    x = x.relu()

                elif self.activation == "sigmoid":
                    x = x.sigmoid()

        return x

    def parameters(self):

        parameters = []
        for layer in self.layers:
            parameters.extend(layer.parameters())

        return parameters

    def zero_grad(self):
        for p in self.parameters():
            p.grad = np.zeros_like(p.data)




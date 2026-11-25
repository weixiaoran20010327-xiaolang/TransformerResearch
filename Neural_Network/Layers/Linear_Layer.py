import numpy as np

from Auto_Diff.Tensor import Tensor

# in the linear layer we only implement the xW + b, the activation function would be chosen by MLP

class Linear_Layer:

    def __init__(self, input_size, output_size):
        self.input_size = input_size
        self.output_size = output_size

        # Xavier initialization
        std = np.sqrt(2.0 / (input_size + output_size))

        self.W = Tensor(np.random.randn(input_size, output_size) * std, requires_grad=True)

        # Initialize biases to zero
        self.b = Tensor(np.zeros((1, output_size)), requires_grad=True)

    def forward(self, inputs):
        inputs = inputs if isinstance(inputs, Tensor) else Tensor(inputs, requires_grad=False)

        return inputs @ self.W + self.b

    def parameters(self):
        return [self.W, self.b]



if __name__ == "__main__":

    import numpy as np

    layer = Linear_Layer(3, 16)

    X = np.random.randn(200, 3)

    Y = layer.forward(X)

    print("Output shape:", Y.data.shape)

    loss = Y.mean()
    loss.backward()

    print("W gradient shape:", layer.W.grad.shape)
    print("b gradient shape:", layer.b.grad.shape)
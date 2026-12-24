import numpy as np
import math

class Value:

    def __init__(self, data, _parents=()):
        self.data = float(data)
        self.grad = 0.0
        self._prev = set(_parents)
        self._backward = lambda out_grad: None

    ## overload operator
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)

        out = Value(self.data + other.data, (self, other))

        def _backward(out_grad):
            self.grad += out_grad; other.grad += out_grad
        out._backward = _backward

        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)

        out = Value(self.data * other.data, (self, other))

        def _backward(out_grad):
            self.grad += out_grad * other.data; other.grad += out_grad * self.data
        out._backward = _backward

        return out

    def __pow__(self, other):

        # Case 1: Constant exponent
        if not isinstance(other, Value):

            p = float(other)

            if self.data < 0 and not p.is_integer():
                raise ValueError("Negative base requires integer exponent.")

            if self.data == 0 and p <= 0:
                raise ValueError("Invalid power at zero.")

            out = Value(self.data ** p, (self,))

            def _backward(out_grad):
                self.grad += out_grad * p * self.data ** (p - 1)

            out._backward = _backward

            return out

        # Case 2: Differentiable exponent
        else:

            if self.data <= 0:
                raise ValueError("Base must be positive for differentiable exponent.")

            out = Value(self.data ** other.data, (self, other))

            saved_output = out.data

            def _backward(out_grad):
                self.grad += (out_grad * other.data * self.data ** (other.data - 1))

                other.grad += (out_grad * saved_output * np.log(self.data))

            out._backward = _backward

            return out

    def __neg__(self):
        return self * (-1)

    def __sub__(self, other):
        return self + (-other)

    def __truediv__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return self * (other ** (-1))

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __rsub__(self, other):
        return other + (-self)

    def __rtruediv__(self, other):
        return Value(other) / self

    def exp(self):
        out = Value(np.exp(self.data), (self,))

        saved_output = out.data

        def _backward(out_grad):
            self.grad += out_grad * saved_output
        out._backward = _backward

        return out

    def log(self):
        if self.data <= 0:
            raise ValueError("log is only defined for positive real numbers.")

        out = Value(np.log(self.data), (self,))

        def _backward(out_grad):
            self.grad += out_grad / self.data
        out._backward = _backward

        return out

    def sin(self):
        out = Value(np.sin(self.data), (self,))

        def _backward(out_grad):
            self.grad += out_grad * np.cos(self.data)
        out._backward = _backward

        return out

    def cos(self):
        out = Value(np.cos(self.data), (self,))

        def _backward(out_grad):
            self.grad -= out_grad * np.sin(self.data)
        out._backward = _backward

        return out

    ################## Activation Function ##################
    # ReLU
    def relu(self):
        out = Value(max(0.0, self.data), (self,))

        def _backward(out_grad):
            self.grad += out_grad * (1.0 if self.data > 0 else 0.0)

        out._backward = _backward

        return out

    # Tanh
    def tanh(self):
        out = Value(np.tanh(self.data), (self,))

        saved_output = out.data

        def _backward(out_grad):
            self.grad += out_grad * (1.0 - saved_output ** 2)

        out._backward = _backward

        return out

    # Sigmoid
    def sigmoid(self):
        if self.data >= 0:
            s = 1.0 / (1.0 + np.exp(-self.data))
        else:
            e = np.exp(self.data)
            s = e / (1.0 + e)

        out = Value(s, (self,))

        saved_output = out.data

        def _backward(out_grad):
            self.grad += out_grad * saved_output * (1.0 - saved_output)

        out._backward = _backward

        return out

    def backward(self):

        topological_order = []
        visited = set()

        def build_topological_order(v):

            if v not in visited:
                visited.add(v)

                for parent in v._prev:
                    build_topological_order(parent)
                # 直到遇到某个元素例如 x，x._pre = set()，从而 for 循环被打断，开始执行 topological_order.append(x)
                topological_order.append(v)

        build_topological_order(self)

        for node in topological_order:
            node.grad = 0.0

        self.grad = 1.0

        for node in reversed(topological_order):
            node._backward(node.grad)


if __name__ == "__main__":
    x = Value(2.0)
    y = Value(3.0)

    L = (x * y + x) ** 2
    L.backward()

    print(L.data)
    print(x.grad)
    print(y.grad)


"""
TensorAD: Unified Forward-Mode and Reverse-Mode Automatic Differentiation.

This class supports tensor-based automatic differentiation by combining
forward-mode and reverse-mode AD within a single computational graph.

Supported differentiation modes:
    - Reverse-mode AD: First-order gradients.
    - Reverse-over-Reverse (RR): Higher-order derivatives and Hessians.
    - Forward-over-Reverse (FR): Hessian-vector products (HVPs).

Reverse-mode constructs differentiable gradient graphs, while forward-mode
propagates directional derivatives through the computational graph.

Both modes share the same tensor operations and computational graph.
"""

import numpy as np
import math

def unbroadcast(grad, original_shape):

    if grad.data.shape == original_shape:
        return grad

    # Sum over extra leading dimensions introduced by broadcasting
    while grad.data.ndim > len(original_shape):
        grad = grad.sum(axis=0)

    # Sum over dimensions expanded from size 1, preserving their original shape
    for axis, size in enumerate(original_shape):
        if size == 1 and grad.data.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)

    return grad


class TensorAD:

    def __init__(self, data, _parents=(), _op='', requires_grad=True):

        self._initialize(np.array(data, dtype=float, copy=True), _parents, _op, requires_grad)

    def _initialize(self, data, _parents, _op, requires_grad):
        self.data = data
        self.requires_grad = requires_grad

        self.grad = None
        self.tangent = None

        self._prev = set(_parents)
        self._op = _op

        self._backward = lambda out_grad: None
        self._forward  = lambda out: None

    ##########################################################
    def __add__(self, other):

        other = other if isinstance(other, TensorAD) else TensorAD(other, requires_grad=False)

        out_data = self.data + other.data
        out_requires_grad = self.requires_grad or other.requires_grad
        out = TensorAD(out_data, (self, other), _op="add", requires_grad=out_requires_grad)

        def _backward(out_grad):
            if self.requires_grad:
                self.grad += unbroadcast(out_grad, self.data.shape)
            if other.requires_grad:
                other.grad += unbroadcast(out_grad, other.data.shape)

        def _forward(out):
            out.tangent = self.tangent + other.tangent

        out._backward = _backward
        out._forward  = _forward

        return out

    #######################################################################
    ###### Overloading the operator of Multiplication point by point ######
    #######################################################################
    def __mul__(self, other):

        other = other if isinstance(other, TensorAD) else TensorAD(other, requires_grad=False)

        out_data = self.data * other.data
        out_requires_grad = self.requires_grad or other.requires_grad
        out = TensorAD(out_data, (self, other), _op="mul", requires_grad=out_requires_grad)

        def _backward(out_grad):
            if self.requires_grad:
                self.grad += unbroadcast(out_grad * other, self.data.shape)
            if other.requires_grad:
                other.grad += unbroadcast(out_grad * self, other.data.shape)

        def _forward(out):
            out.tangent = self.tangent * other.data + other.tangent * self.data

        out._backward = _backward
        out._forward  = _forward

        return out

    #######################################################################
    ########## Overloading the operator of Matrix Multiplication ##########
    #######################################################################
    # Currently supports only 2D matrix multiplication.
    # Batched matrix multiplication will be implemented in future versions.
    def __matmul__(self, other):

        other = other if isinstance(other, TensorAD) else TensorAD(other, requires_grad=False)

        if self.data.ndim != 2 or other.data.ndim != 2:
            raise ValueError("Matrix multiplication requires 2D tensors.")

        if self.data.shape[1] != other.data.shape[0]:
            raise ValueError("Incompatible matrix dimensions.")

        out_data = self.data @ other.data
        out_requires_grad = self.requires_grad or other.requires_grad
        out = TensorAD(out_data, (self, other), _op="matmul", requires_grad=out_requires_grad)

        def _backward(out_grad):
            if self.requires_grad:
                self.grad += out_grad @ other.T
            if other.requires_grad:
                other.grad += self.T @ out_grad

        def _forward(out):
            out.tangent = (self.tangent @ other.data + self.data @ other.tangent)

        out._backward = _backward
        out._forward  = _forward

        return out

    ##########################################################
    def transpose(self):

        if self.data.ndim != 2:
            raise ValueError("Transpose requires a 2D tensor.")

        out_data = self.data.T

        out = TensorAD(out_data, (self,), _op="transpose", requires_grad=self.requires_grad)

        def _backward(out_grad):
            if self.requires_grad:
                self.grad += out_grad.T

        def _forward(out):
            out.tangent = self.tangent.T

        out._backward = _backward
        out._forward = _forward

        return out

    # Allow .T to access the differentiable transpose without parentheses
    @property
    def T(self):
        return self.transpose()

    ##########################################################
    def __neg__(self):
        return self * (-1)

    ##########################################################
    def __sub__(self, other):
        other = other if isinstance(other, TensorAD) else TensorAD(other, requires_grad=False)
        return self + (-other)

    ##########################################################
    def __pow__(self, power):

        # Only support constant scalar exponents
        if not isinstance(power, (int, float, np.integer, np.floating)):
            raise TypeError("Power must be a scalar constant.")

        # Forward propagation
        out_data = self.data ** power
        out = TensorAD(out_data,(self,), _op="pow", requires_grad=self.requires_grad)

        # Backward propagation
        def _backward(out_grad):
            if self.requires_grad:
                self.grad += out_grad * power * (self ** (power - 1))

        def _forward(out):
            out.tangent = self.tangent * power * (self.data ** (power - 1))

        out._backward = _backward; out._forward = _forward

        return out

    ##########################################################
    def __truediv__(self, other):
        other = other if isinstance(other, TensorAD) else TensorAD(other, requires_grad=False)
        return self * (other ** -1)

    #######################################################################
    ################ Reverse Arithmetic Operators #########################
    #######################################################################

    def __radd__(self, other):
        return self + other

    ##########################################################
    def __rmul__(self, other):
        return self * other

    ##########################################################
    def __rsub__(self, other):
        return (-self) + other

    ##########################################################
    def __rtruediv__(self, other):
        return other * (self ** -1)

    ##########################################################
    def __rmatmul__(self, other):
        other = other if isinstance(other, TensorAD) else TensorAD(other, requires_grad=False)
        return other @ self

    ##########################################################
    def sum(self, axis=None, keepdims=False):

        out_data = np.sum(self.data, axis=axis, keepdims=keepdims)
        out = TensorAD(out_data, (self,), _op="sum",
                       requires_grad=self.requires_grad)

        def _backward(out_grad):
            if self.requires_grad:
                grad = out_grad

                if axis is not None and not keepdims:
                    axes = (axis,) if isinstance(axis, int) else axis
                    axes = tuple(a % self.data.ndim for a in axes)
                    shape = list(self.data.shape)

                    for a in axes:
                        shape[a] = 1

                    grad = grad.reshape(tuple(shape))

                self.grad += TensorAD(np.ones_like(self.data), requires_grad=False) * grad

        def _forward(out):
            out.tangent = np.sum(self.tangent, axis=axis, keepdims=keepdims)

        out._backward = _backward; out._forward = _forward

        return out

    ##########################################################
    def mean(self):
        return self.sum() / self.data.size

    ##########################################################
    def reshape(self, shape):

        out_data = self.data.reshape(shape)

        out = TensorAD(out_data, requires_grad=self.requires_grad)

        out._prev = {self}
        original_shape = self.data.shape

        def _backward(out_grad):
            if self.requires_grad:
                self.grad += out_grad.reshape(original_shape)

        def _forward(out):
            out.tangent = self.tangent.reshape(out.data.shape)

        out._backward = _backward; out._forward = _forward

        return out

    ##############################################################
    ################ Nonlinear Operators #########################
    ##############################################################
    def exp(self):

        out_data = np.exp(self.data)
        return self._exp_from_output(np.asarray(out_data, dtype=float))

    # Rebuild a differentiable node over the saved array for higher derivatives.
    # The original output must never be retained by its own backward callback.
    def _saved_unary_output(self, saved_output, op):
        out = TensorAD.__new__(TensorAD)
        out._initialize(saved_output, (self,), op, self.requires_grad)
        return out

    def _exp_from_output(self, saved_output):
        out = self._saved_unary_output(saved_output, "exp")

        def _backward(out_grad):
            if self.requires_grad:
                self.grad += out_grad * self._exp_from_output(saved_output)

        def _forward(out):
            out.tangent = out.data * self.tangent

        out._backward = _backward; out._forward = _forward

        return out

    ##########################################################
    def log(self):

        if np.any(self.data <= 0):
            raise ValueError("log() requires all tensor elements to be positive.")

        out_data = np.log(self.data)
        out = TensorAD(out_data, (self,), _op="log", requires_grad=self.requires_grad)

        def _backward(out_grad):
            if self.requires_grad:
                self.grad += out_grad * self ** (-1)

        def _forward(out):
            out.tangent = self.data ** (-1) * self.tangent

        out._backward = _backward; out._forward = _forward

        return out

    ##########################################################
    def sin(self):

        out_data = np.sin(self.data)
        out = TensorAD(out_data, (self,), _op="sin", requires_grad=self.requires_grad)

        def _backward(out_grad):
            if self.requires_grad:
                self.grad += out_grad * self.cos()

        def _forward(out):
            out.tangent = np.cos(self.data) * self.tangent

        out._backward = _backward; out._forward = _forward

        return out

    ##########################################################
    def cos(self):

        out_data = np.cos(self.data)
        out = TensorAD(out_data, (self,), _op="cos", requires_grad=self.requires_grad)

        def _backward(out_grad):
            if self.requires_grad:
                self.grad -= out_grad * self.sin()

        def _forward(out):
            out.tangent = -np.sin(self.data) * self.tangent

        out._backward = _backward; out._forward = _forward

        return out

    ##############################################################
    ################ Activation Function #########################
    ##############################################################
    def tanh(self):

        out_data = np.tanh(self.data)
        return self._tanh_from_output(np.asarray(out_data, dtype=float))

    def _tanh_from_output(self, saved_output):
        out = self._saved_unary_output(saved_output, "tanh")

        def _backward(out_grad):
            if self.requires_grad:
                y = self._tanh_from_output(saved_output)
                self.grad += out_grad * (1 - y * y)

        def _forward(out):
            out.tangent = (1 - out.data ** 2) * self.tangent

        out._backward = _backward; out._forward = _forward

        return out

    def sigmoid(self):
        return 1 / (1 + (-self).exp())

    def softplus(self):
        return (1 + self.exp()).log()

    def relu(self):

        out_data = np.maximum(0, self.data)
        out = TensorAD(out_data, (self,), _op="relu",
                       requires_grad=self.requires_grad)

        mask = (self.data > 0).astype(float)

        def _backward(out_grad):
            if self.requires_grad:
                self.grad += out_grad * TensorAD(mask, requires_grad=False)

        def _forward(out):
            out.tangent = mask * self.tangent

        out._backward = _backward; out._forward = _forward

        return out

    def softmax(self):
        
        # Subtract the maximum value along the last axis 
        # to prevent exponential overflow and improve numerical stability.
        shifted = self.data - np.max(self.data, axis=-1, keepdims=True)
        exp_shifted = np.exp(shifted)

        out_data = exp_shifted / np.sum(exp_shifted, axis=-1, keepdims=True)
        
        return self._softmax_from_output(np.asarray(out_data, dtype=float))

    def _softmax_from_output(self, saved_output):
        out = self._saved_unary_output(saved_output, "softmax")

        def _backward(out_grad):
            if self.requires_grad:
                p = self._softmax_from_output(saved_output)
                g = out_grad

                dot = (p * g).sum(axis=-1, keepdims=True)
                grad_x = p * (g - dot)

                self.grad += grad_x

        def _forward(out):
            p = out.data
            v = self.tangent

            dot = np.sum(p * v, axis=-1, keepdims=True)
            out.tangent = p * (v - dot)

        out._backward = _backward
        out._forward  = _forward

        return out

    ##########################################################
    ################## Backward Propagation ##################
    ##########################################################
    def backward(self, inputs=None, create_graph=False):

        if self.data.size != 1:
            raise RuntimeError("backward() requires a scalar output.")

        topological_order = []
        visited = set()

        def build_topological_order(v):

            if v not in visited:
                visited.add(v)

                for parent in v._prev:
                    build_topological_order(parent)

                topological_order.append(v)

        build_topological_order(self)

        for node in topological_order:
            if node.requires_grad:
                if create_graph:
                    node.grad = TensorAD(np.zeros_like(node.data), requires_grad=False)
                else:
                    node.grad = np.zeros_like(node.data)

        if inputs is not None:
            for p in inputs:
                if p not in visited:
                    p.grad = TensorAD(np.zeros_like(p.data), requires_grad=False)

        self.grad = TensorAD(np.ones_like(self.data), requires_grad=False)

        for node in reversed(topological_order):
            if node.requires_grad:
                node._backward(node.grad)

    ##########################################################
    ################## Forward Propagation ###################
    ##########################################################
    def forward(self, inputs, direction):

        topological_order = []
        visited = set()

        def build_topological_order(v):

            if v not in visited:
                visited.add(v)

                for parent in v._prev:
                    build_topological_order(parent)

                topological_order.append(v)

        build_topological_order(self)

        # Reset tangents in the computational graph
        for node in topological_order:
            node.tangent = np.zeros_like(node.data, dtype=float)

        if len(inputs) != len(direction):
            raise ValueError("Inputs and direction must have the same length.")

        # Initialize input tangents with the given direction
        for x, v in zip(inputs, direction):
            v = np.asarray(v, dtype=float)

            if v.shape != x.data.shape:
                raise ValueError("Direction shape mismatch.")

            x.tangent = v

        # Propagate tangents in topological order
        for node in topological_order:
            node._forward(node)

        return self.tangent


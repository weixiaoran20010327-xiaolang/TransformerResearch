import numpy as np
import math

from Auto_Diff.Grad_Mode import is_grad_enabled



def unbroadcast(grad, original_shape):

    if grad.shape == original_shape:
        return grad

    while grad.ndim > len(original_shape):
        grad = grad.sum(axis=0)

    for axis, size in enumerate(original_shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)

    return grad



class Tensor:

    @staticmethod
    def _requires_grad(*tensors):
        return (
            is_grad_enabled()
            and any(t.requires_grad for t in tensors)
        )

    def __init__(self, data, _parents=(), _op='', requires_grad=True):

        self.data = np.array(data, dtype=float, copy=True)

        self.requires_grad = requires_grad

        self.grad = (np.zeros_like(self.data) if self.requires_grad else None)

        self._prev = set(_parents) if self.requires_grad else set()
        self._op = _op if self.requires_grad else ""
        self._backward = lambda out_grad: None

    def __add__(self, other):
        other = (other if isinstance(other, Tensor) else Tensor(other, requires_grad=False))

        out_data = self.data + other.data

        out_requires_grad = Tensor._requires_grad(self, other)

        out = Tensor(out_data, (self, other), _op="add", requires_grad=out_requires_grad)

        if not out.requires_grad:
            return out

        def _backward(out_grad):
            if self.requires_grad:
                self.grad += unbroadcast(out_grad, self.data.shape)

            if other.requires_grad:
                other.grad += unbroadcast(out_grad, other.data.shape)

        out._backward = _backward

        return out

    def __radd__(self, other):
        return self.__add__(other)

    ## 逐点相乘的定义 __mul__
    def __mul__(self, other):

        other = other if isinstance(other, Tensor) else Tensor(other, requires_grad=False)

        out_data = self.data * other.data
        out_requires_grad = Tensor._requires_grad(self, other)
        out = Tensor(out_data, (self, other), _op="mul", requires_grad=out_requires_grad)

        if not out.requires_grad:
            return out

        def _backward(out_grad):
            if self.requires_grad:
                self.grad += unbroadcast(out_grad * other.data, self.data.shape)
            if other.requires_grad:
                other.grad += unbroadcast(out_grad * self.data, other.data.shape)

        out._backward = _backward

        return out

    def __rmul__(self, other):
        return self.__mul__(other)

    # Support batched matrix multiplication with broadcasting.
    # In MHA, compute Q @ K^T and A @ V for all attention heads
    # simultaneously by treating the leading dimensions as batch dimensions.
    # Backward propagation transposes only the last two axes
    # and reduces gradients along broadcasted dimensions.
    def __matmul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other, requires_grad=False)

        if self.data.ndim < 2 or other.data.ndim < 2:
            raise ValueError("Matrix multiplication requires at least 2D tensors.")
        
        if self.data.shape[-1] != other.data.shape[-2]:
            raise ValueError("Incompatible matrix dimensions.")

        out_data = self.data @ other.data
        out_requires_grad = Tensor._requires_grad(self, other)
        out = Tensor(out_data, (self, other), _op="matmul", requires_grad=out_requires_grad)

        if not out.requires_grad:
            return out

        def _backward(out_grad):
            if self.requires_grad:
                self.grad += unbroadcast(out_grad @ np.swapaxes(other.data, -1, -2), self.data.shape)
            if other.requires_grad:
                other.grad += unbroadcast(np.swapaxes(self.data, -1, -2) @ out_grad, other.data.shape)

        out._backward = _backward

        return out


    def __neg__(self):
        return self * (-1)

    def __sub__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other, requires_grad=False)
        return self + (-other)

    def __rsub__(self, other):
        return (-self).__add__(other)

    def __pow__(self, power):

        # Only support constant scalar exponents
        if not isinstance(power, (int, float, np.integer, np.floating)):
            raise TypeError("Power must be a scalar constant.")

        # Forward propagation
        out_data = self.data ** power
        out_requires_grad = Tensor._requires_grad(self)
        out = Tensor(out_data, (self,), _op="pow", requires_grad=out_requires_grad)

        if not out.requires_grad:
            return out

        # Backward propagation
        def _backward(out_grad):
            if power == 0:
                return

            if self.requires_grad:
                self.grad += out_grad * power * (self.data ** (power - 1))

        out._backward = _backward

        return out

    def __truediv__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other, requires_grad=False)
        return self * (other ** -1)

    def __rtruediv__(self, other):
        return (self ** -1).__mul__(other)

    def sum(self, axis=None, keepdims=False):

        # Forward propagation
        out_data = np.sum(self.data, axis=axis, keepdims=keepdims)
        out_requires_grad = Tensor._requires_grad(self)
        out = Tensor(out_data, (self,), _op="sum", requires_grad=out_requires_grad)

        if not out.requires_grad:
            return out

        def _backward(out_grad):
            if self.requires_grad:
                grad = out_grad

                # Restore reduced dimensions if necessary
                if axis is not None and not keepdims and grad.ndim < self.data.ndim:
                    grad = np.expand_dims(grad, axis)

                # Broadcast the gradient to the original shape
                self.grad += np.broadcast_to(grad, self.data.shape)

        out._backward = _backward

        return out

    def mean(self, axis=None, keepdims=False):
        
        if axis is None:
            return self.sum(keepdims=keepdims) / self.data.size

        axes = axis if isinstance(axis, tuple) else (axis,)
        total = self.sum(axis=axes, keepdims=keepdims)
        count = math.prod(self.data.shape[dim] for dim in axes)
        
        return total / count

    @property
    def T(self):
        return self.transpose()

    @property
    def is_leaf(self):
        return not self._prev

    ##### some operation for Multi-Head Attention
    # Split the projected feature dimension into multiple attention heads.
    # In MHA, Q and K are reshaped from (T, d_model)
    # to (T, num_heads, d_k), where d_model = num_heads * d_k.
    def reshape(self, *shape):        
        out_data = self.data.reshape(*shape)

        out_requires_grad = Tensor._requires_grad(self)
        out = Tensor(out_data, (self,), _op="reshape", requires_grad=out_requires_grad)

        if not out.requires_grad:
            return out

        original_shape = self.data.shape

        def _backward(out_grad):
            if self.requires_grad:
                self.grad += out_grad.reshape(original_shape)

        out._backward = _backward

        return out

    # Permute tensor axes to enable batched matrix multiplication in MHA.
    # Q and K: (T, num_heads, d_k) -> (num_heads, T, d_k).
    # K is further transposed to (num_heads, d_k, T)
    # to compute attention scores Q @ K^T for all heads simultaneously.
    def transpose(self, *axes):
        if not axes:
            axes = tuple(reversed(range(self.data.ndim)))

        out_data = self.data.transpose(*axes)
        
        out_requires_grad = Tensor._requires_grad(self)
        out = Tensor(out_data, (self,), _op="transpose", requires_grad=out_requires_grad)

        if not out.requires_grad:
            return out

        ndim = self.data.ndim
        normalized_axes = tuple(a + ndim if a < 0 else a for a in axes)
        inverse_axes = np.argsort(normalized_axes)

        def _backward(out_grad):
            if self.requires_grad:
                self.grad += out_grad.transpose(inverse_axes)

        out._backward = _backward

        return out

    # self.data.shape = (M, d), indices.shape = (B, T)
    # out.data.shape  = (B, T, d)
    def gather(self, indices):
        
        # Validate the input tensor
        if self.data.ndim != 2:
            raise ValueError("Gather requires a 2D input tensor.")

        # Convert indices to a NumPy array
        indices = np.asarray(indices)

        # Validate the shape of indices
        if indices.ndim != 2:
            raise ValueError("Indices must have shape (B, T).")

        # Validate the data type of indices
        if not np.issubdtype(indices.dtype, np.integer):
            raise TypeError("Indices must contain integers.")

        # Validate the index range
        if np.any(indices < 0) or np.any(indices >= self.data.shape[0]):
            raise IndexError("Gather indices are out of bounds.")

        out_data = self.data[indices]

        out_requires_grad = Tensor._requires_grad(self)
        out = Tensor(out_data, (self,), _op="gather", requires_grad=out_requires_grad)

        if not out.requires_grad:
            return out

        # Preserve indices for backward propagation
        indices = indices.copy()

        def _backward(out_grad):
            if self.requires_grad:
                np.add.at(self.grad, indices, out_grad)

        out._backward = _backward

        return out


    @staticmethod
    def concat(tensors, axis=0):
        
        tensors = tuple(tensors)

        if not tensors:
            raise ValueError("At least one tensor is required.")

        if not all(isinstance(t, Tensor) for t in tensors):
            raise TypeError("All inputs must be Tensor objects.")

        if (
            not isinstance(axis, (int, np.integer))
            or isinstance(axis, (bool, np.bool_))
        ):
            raise TypeError("Axis must be an integer.")

        ndim = tensors[0].data.ndim

        if ndim == 0:
            raise ValueError("Cannot concatenate scalar tensors.")

        if any(t.data.ndim != ndim for t in tensors):
            raise ValueError("All tensors must have the same number of dimensions.")

        axis = int(axis)

        if not -ndim <= axis < ndim:
            raise ValueError("Axis is out of bounds.")

        # Normalize negative axis.
        axis %= ndim

        # Validate non-concatenation dimensions.
        reference_shape = tensors[0].data.shape

        for t in tensors[1:]:
            for dim in range(ndim):
                if dim != axis and t.data.shape[dim] != reference_shape[dim]:
                    raise ValueError(
                        "Tensor shapes must match along all "
                        "non-concatenation dimensions."
                    )

        out_data = np.concatenate([t.data for t in tensors], axis=axis)
        out_requires_grad = Tensor._requires_grad(*tensors)
        out = Tensor(out_data, tensors, _op="concat", requires_grad=out_requires_grad)

        if not out.requires_grad:
            return out

        # Split at the original boundaries, including repeated inputs.
        boundaries = np.cumsum([t.data.shape[axis] for t in tensors[:-1]])

        def _backward(out_grad):
            for t, grad in zip(tensors, np.split(out_grad, boundaries, axis=axis)):
                if t.requires_grad:
                    t.grad += grad

        out._backward = _backward
        return out

    ################## Activation Function ##################

    def relu(self):
        out_requires_grad = Tensor._requires_grad(self)
        out = Tensor(np.maximum(0.0, self.data), (self,), _op="relu", requires_grad=out_requires_grad)

        if not out.requires_grad:
            return out

        def _backward(out_grad):
            if self.requires_grad:
                self.grad += out_grad * (self.data > 0)
        out._backward = _backward

        return out

    def tanh(self):
        out_requires_grad = Tensor._requires_grad(self)
        out = Tensor(np.tanh(self.data), (self,), _op="tanh", requires_grad=out_requires_grad)

        if not out.requires_grad:
            return out

        saved_output = out.data

        def _backward(out_grad):
            if self.requires_grad:
                self.grad += out_grad * (1.0 - saved_output ** 2)
        out._backward = _backward

        return out

    def sigmoid(self):
        out_data = 1.0 / (1.0 + np.exp(-self.data))
        out_requires_grad = Tensor._requires_grad(self)
        out = Tensor(out_data, (self,), _op="sigmoid", requires_grad=out_requires_grad)

        if not out.requires_grad:
            return out

        saved_output = out.data

        def _backward(out_grad):
            if self.requires_grad:
                self.grad += out_grad * saved_output * (1.0 - saved_output)
        out._backward = _backward

        return out

    def softmax(self, axis=-1):       
        # Subtract the maximum value along the last axis 
        # to prevent exponential overflow and improve numerical stability.
        shifted = self.data - np.max(self.data, axis=axis, keepdims=True)
        exp_shifted = np.exp(shifted)

        out_data = exp_shifted / np.sum(exp_shifted, axis=axis, keepdims=True)
        
        out_requires_grad = Tensor._requires_grad(self)
        out = Tensor(out_data, (self,), _op="softmax", requires_grad=out_requires_grad)

        if not out.requires_grad:
            return out

        saved_output = out.data

        def _backward(out_grad):
            if self.requires_grad:
                p = saved_output
                g = out_grad

                dot = (p * g).sum(axis=axis, keepdims=True)
                grad_x = p * (g - dot)

                self.grad += grad_x
                
        out._backward = _backward

        return out

    ################## Backward and Topological Order ##################
    
    """
    Perform reverse-mode automatic differentiation.

    Compute the pullback Df(x)'[cotangent] and accumulate
    the resulting gradients into leaf tensors.

    Parameters
    ----------
    cotangent : Tensor or array-like, optional
        Coordinates of an output cotangent.
        Its shape must exactly match the output shape.
        Defaults to one for single-element outputs.

    Notes
    -----
    Leaf gradients accumulate across backward() calls.
    Intermediate gradients are reset before each backward pass.
    """

    def backward(self, cotangent=None):
        
        if not self.requires_grad:
            raise RuntimeError(
                "Cannot call backward() on a tensor that does not require gradients."
            )

        if cotangent is None:
            if self.data.size != 1:
                raise RuntimeError(
                    "backward() requires an explicit cotangent for outputs with multiple or zero elements."
                )
            cotangent = np.ones_like(self.data)
        else:
            if isinstance(cotangent, Tensor):
                cotangent = cotangent.data
            cotangent = np.array(cotangent, dtype=self.data.dtype, copy=True)
            if cotangent.shape != self.data.shape:
                raise ValueError("Cotangent shape must match output shape.")
            if not np.isfinite(cotangent).all():
                raise ValueError("Cotangent must not contain NaN or Inf.")

        topological_order = []
        visited = set()
        stack = [(self, False)]

        while stack:
            node, expanded = stack.pop()

            if expanded:
                # 所有父节点都已处理，按后序加入拓扑序列
                topological_order.append(node)
                continue

            if node in visited:
                continue

            visited.add(node)

            # 先压入退出操作，再逆序压入父节点，保持原递归的访问顺序
            stack.append((node, True))
            for parent in reversed(tuple(node._prev)):
                stack.append((parent, False))

        for node in topological_order:
            if node.requires_grad and not node.is_leaf:
                node.grad.fill(0.0)

        self.grad += cotangent

        for node in reversed(topological_order):
            node._backward(node.grad)


    # def backward(self, cotangent=None):

    #     if not self.requires_grad:
    #         raise RuntimeError(
    #             "Cannot call backward() on a tensor that does not require gradients."
    #         )

    #     if cotangent is None:
    #         if self.data.size != 1:
    #             raise RuntimeError(
    #                 "backward() requires an explicit cotangent for outputs with multiple or zero elements."
    #             )
    #         cotangent = np.ones_like(self.data)
    #     else:
    #         if isinstance(cotangent, Tensor):
    #             cotangent = cotangent.data
    #         cotangent = np.array(cotangent, dtype=self.data.dtype, copy=True)
    #         if cotangent.shape != self.data.shape:
    #             raise ValueError("Cotangent shape must match output shape.")
    #         if not np.isfinite(cotangent).all():
    #             raise ValueError("Cotangent must not contain NaN or Inf.")

    #     topological_order = []
    #     visited = set()

    #     def build_topological_order(v):

    #         if v not in visited:
    #             visited.add(v)

    #             for parent in v._prev:
    #                 build_topological_order(parent)
    #             # 直到遇到某个元素例如 x，x._pre = set()，从而 for 循环被打断，开始执行 topological_order.append(x)
    #             topological_order.append(v)

    #     build_topological_order(self)

    #     for node in topological_order:
    #         if node.requires_grad and not node.is_leaf:
    #             node.grad.fill(0.0)

    #     self.grad += cotangent

    #     for node in reversed(topological_order):
    #         node._backward(node.grad)





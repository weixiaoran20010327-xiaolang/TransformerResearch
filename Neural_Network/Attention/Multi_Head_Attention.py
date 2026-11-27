import numpy as np

from Auto_Diff.Tensor import Tensor

class Multi_Head_Attention:

    def __init__(self, d_model, num_heads, d_k, d_v, causal=False):
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_k
        self.d_v = d_v
        self.causal = causal

        std_qk = np.sqrt(2.0 / (d_model + num_heads * d_k))
        std_v  = np.sqrt(2.0 / (d_model + num_heads * d_v))
        std_o  = np.sqrt(2.0 / (num_heads * d_v + d_model))

        self.W_Q = Tensor(
            np.random.randn(d_model, num_heads * d_k) * std_qk,
            requires_grad=True
        )

        self.W_K = Tensor(
            np.random.randn(d_model, num_heads * d_k) * std_qk,
            requires_grad=True
        )

        self.W_V = Tensor(
            np.random.randn(d_model, num_heads * d_v) * std_v,
            requires_grad=True
        )

        self.W_O = Tensor(
            np.random.randn(num_heads * d_v, d_model) * std_o,
            requires_grad=True
        )

    def forward(self, inputs):
        inputs = inputs if isinstance(inputs, Tensor) else Tensor(inputs, requires_grad=False)

        if inputs.data.ndim != 3:
            raise ValueError("Input must be a 3D tensor (B, T, d_model).")
        
        if inputs.data.shape[-1] != self.d_model:
            raise ValueError("Input feature dimension must match d_model.")

        B, T, _ = inputs.data.shape

        if T == 0:
            raise ValueError("Sequence length must be positive.")

        Q = inputs @ self.W_Q
        K = inputs @ self.W_K
        V = inputs @ self.W_V

        Q = Q.reshape(B, T, self.num_heads, self.d_k).transpose(0, 2, 1, 3)
        
        K = K.reshape(B, T, self.num_heads, self.d_k)
        K = K.transpose(0, 2, 3, 1)
        
        V = V.reshape(B, T, self.num_heads, self.d_v).transpose(0, 2, 1, 3)

        S = (Q @ K) / np.sqrt(self.d_k)

        if self.causal:
            C = np.triu(np.full((T, T), -np.inf), k=1)
            S = S + Tensor(C, requires_grad=False)

        A = S.softmax(axis=-1)

        Z = A @ V
        Z = Z.transpose(0, 2, 1, 3).reshape(B, T, self.num_heads * self.d_v)
        O = Z @ self.W_O

        return O

    def parameters(self):
        return [self.W_Q, self.W_K, self.W_V, self.W_O]
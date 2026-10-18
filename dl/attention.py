import torch.nn as nn
import torch
import math

class SingleHeadAttention(nn.Module):
    def __init__(self, d_in: int, d_out: int, causal_mask: bool):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.causal_mask = causal_mask
        self.W_K = nn.Linear(d_in, d_in)
        self.W_Q = nn.Linear(d_in, d_in)
        self.W_V = nn.Linear(d_in, d_out)

    # inputs should have shape [B, L, d_in]
    # where B is # of batches, L is # of vectors, and D is dim of each vector
    def forward(self, inputs):
        B, L, d_in = inputs.shape
        K = self.W_K(inputs) # Shape of K is [B, L, d_in]
        Q = self.W_Q(inputs) # Shape of Q is [B, L, d_in]
        V = self.W_V(inputs) # Shape of V is [B, L, d_out]
        S = Q @ K.transpose(1, 2) # Shape of S is [B, L, L]
        S_scaled = S / math.sqrt(self.d_in)
        if self.causal_mask:
            S_scaled *= torch.ones([L, L]).triu()
        A = torch.softmax(S_scaled, dim=2) # Shape of A is [B, L, L]
        O = A @ V # Shape of O is [B, L, d_out]
        return O

class MultiHeadAttention(nn.Module):
    def __init__(self, d_in: int, num_heads: int, causal_mask: bool):
        assert d_in % num_heads == 0, "num_heads should be divisor of d,the input dimension"
        super().__init__()
        self.d_in = d_in
        self.d_out = d_in // num_heads
        self.h = num_heads
        self.causal_mask = causal_mask
        self.heads = nn.ModuleList(SingleHeadAttention(d_in, self.d_out, causal_mask) for i in range(num_heads))
        self.W_O = nn.Linear(d_in, d_in)

    def forward(self, inputs): # inputs has shape [B, L, d_in]
        head_outputs = [head(inputs) for head in self.heads]
        O = torch.cat(head_outputs, dim=2)
        O = self.W_O(O)
        return O
import torch.nn as nn
import torch.nn.functional as F
import torch
from attention import MultiHeadAttention

class MLP(nn.Module):
    def __init__(self, d_in: int, d_proj: int, gate=F.gelu):
        super().__init__()
        self.d_in = d_in
        self.d_proj = d_proj
        self.W_in = nn.Linear(d_in, d_proj)
        self.W_out = nn.Linear(d_proj, d_in)
        self.gate = gate

    def forward(self, inputs):
        projections = self.gate(self.W_in(inputs))
        outputs = self.W_out(projections)
        return outputs


class TransformerBlock(nn.Module):
    def __init__(self, 
                 d_in: int, 
                 num_heads: int, 
                 causal_mask: bool, 
                 d_proj: int, 
                 gate=F.gelu,
                 norm1=nn.LayerNorm,
                 norm2=nn.LayerNorm,
                 prenorm=True):
        super().__init__()
        self.d_in = d_in
        self.num_heads = num_heads
        self.causal_mask = causal_mask
        self.d_proj = d_proj
        self.attention = MultiHeadAttention(d_in, num_heads, causal_mask)
        self.mlp = MLP(d_in, d_proj, gate)
        self.norm1 = norm1(d_in)
        self.norm2 = norm2(d_in)
        self.prenorm = prenorm

    def forward(self, inputs):
        x = self.norm1(self.attention(inputs)) + inputs if self.prenorm else self.norm(self.attention(inputs) + inputs)
        outputs = self.norm2(self.mlp(x)) + x if self.prenorm else self.norm(self.mlp(x) + x)
        return outputs

class Transformer(nn.Module):
    def __init__(self, num_blocks: int,
                vocab_size: int,
                d_in: int, 
                num_heads: int, 
                causal_mask: bool, 
                d_proj: int, 
                gate=F.gelu,
                norm1=nn.LayerNorm,
                norm2=nn.LayerNorm,
                prenorm=True):
        super().__init__()
        self.d_in = d_in
        self.num_heads = num_heads
        self.causal_mask = causal_mask
        self.d_proj = d_proj
        self.norm1 = norm1(d_in)
        self.norm2 = norm2(d_in)
        self.prenorm = prenorm
        self.embedding = nn.Embedding(vocab_size, d_in)
        self.W_O = nn.Linear(d_in, vocab_size, bias=False)
        self.blocks = nn.ModuleList([TransformerBlock(d_in, 
                                                      num_heads, 
                                                      causal_mask, 
                                                      d_proj, gate, 
                                                      norm1, 
                                                      norm2, 
                                                      prenorm) for i in range(num_blocks)])
        
    def forward(self, ids):
        x = self.embedding(ids)
        for block in self.blocks:
            x = block(x)
        logits = self.W_O(x)
        return logits
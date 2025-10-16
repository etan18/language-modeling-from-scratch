import math
from typing import Optional
from jaxtyping import Float, Bool

import torch
import torch.nn as nn
from cs336_basics.models import RotaryPositionalEmbedding

def softmax(v: torch.Tensor, dim):
    stable_v = torch.sub(v, torch.max(v, dim=dim, keepdim=True).values)
    exp_v = torch.exp(stable_v)
    return exp_v / torch.sum(exp_v, dim=dim, keepdim=True)

def scaled_dot_product_attention(
        query: Float[torch.Tensor, "batch_size ... seq_len d_k"], 
        key: Float[torch.Tensor, "batch_size ... seq_len d_k"],
        value: Float[torch.Tensor, "batch_size ... seq_len d_v"],
        mask: Optional[Bool[torch.Tensor, "seq_len seq_len"]] = None
        )->Float[torch.Tensor, "batch_size ... seq_len d_v"]:
    
    d_k = key.size(-1)
    pre_softmax = torch.einsum('b...ik,b...jk->b...ij', query, key) / math.sqrt(d_k)

    if mask is not None:
        pre_softmax.masked_fill_(~mask, float('-inf'))

    attention = softmax(pre_softmax, dim=-1)
    return torch.matmul(attention, value)

class MultiheadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()

        self.num_heads = num_heads
        self.d_k = d_model // self.num_heads

        # self.W_q = nn.Parameter(torch.ones(num_heads*self.d_k, d_model))
        # self.W_k = nn.Parameter(torch.ones(num_heads*self.d_k, d_model))
        # self.W_v = nn.Parameter(torch.ones(num_heads*self.d_k, d_model))
        # self.W_o = nn.Parameter(torch.ones(d_model, num_heads*self.d_k))

        self.W_q = nn.Linear(num_heads*self.d_k, d_model)
        self.W_k = nn.Linear(num_heads*self.d_k, d_model)
        self.W_v = nn.Linear(num_heads*self.d_k, d_model)
        self.W_o = nn.Linear(d_model, num_heads*self.d_k)

    def split_heads(self, x: torch.Tensor):
        batch_size, seq_len, d_model = x.size()
        assert d_model // self.num_heads == self.d_k

        return x.view(batch_size, seq_len, self.num_heads, self.d_k)

    def merge_heads(self, x: torch.Tensor):
        batch_size, seq_len, num_heads, d_k = x.size()
        assert num_heads == self.num_heads
        assert d_k == self.d_k

        return x.view(batch_size, seq_len, self.d_k*self.num_heads)

    def forward(self, x: Float[torch.Tensor, "batch_size ... seq_len"], rope=False):
        Q = self.split_heads(torch.matmul(self.W_q, x))
        K = self.split_heads(torch.matmul(self.W_k, x))
        V = self.split_heads(torch.matmul(self.W_v, x))

        batch_size, seq_len, num_heads, d_k = Q.size()

        if rope:            
            pos_embeddings = RotaryPositionalEmbedding(10, self.d_k, seq_len)
            Q = pos_embeddings(Q)
            K = pos_embeddings(K)

        mask = torch.triu(torch.ones(seq_len, d_k, dtype=bool))
        attention = scaled_dot_product_attention(Q, K, V, mask=mask)
        return torch.matmul(self.W_o, self.merge_heads(attention))
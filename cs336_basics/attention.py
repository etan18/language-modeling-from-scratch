import math
from typing import Optional
from jaxtyping import Float, Bool

import torch
import torch.nn as nn
from cs336_basics.models import RotaryPositionalEmbedding, RMSNorm, SwiGLU, Embedding, Linear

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
    def __init__(self, d_model: int, num_heads: int, rope=False, max_seq_len=None, theta=None):
        super().__init__()

        self.num_heads = num_heads
        self.d_k = d_model // self.num_heads

        self.W_q = nn.Linear(num_heads*self.d_k, d_model, bias=False)
        self.W_k = nn.Linear(num_heads*self.d_k, d_model, bias=False)
        self.W_v = nn.Linear(num_heads*self.d_k, d_model, bias=False)
        self.W_o = nn.Linear(d_model, num_heads*self.d_k, bias=False)

        if rope:       
            self.RoPE = RotaryPositionalEmbedding(theta=theta, d_k=self.d_k, max_seq_len=max_seq_len)
        else:
            self.RoPE = None

    def split_heads(self, x: torch.Tensor):
        batch_size, seq_len, d_model = x.size()
        assert d_model // self.num_heads == self.d_k

        return x.view(batch_size, seq_len, self.num_heads, self.d_k)

    def merge_heads(self, x: torch.Tensor):
        batch_size, seq_len, num_heads, d_k = x.size()
        assert num_heads == self.num_heads
        assert d_k == self.d_k

        return x.reshape(batch_size, seq_len, self.d_k*self.num_heads)

    def forward(self, x: Float[torch.Tensor, "batch_size ... seq_len"], rope=False):
        Q = self.split_heads(self.W_q(x))
        K = self.split_heads(self.W_k(x))
        V = self.split_heads(self.W_v(x))

        # swap num_heads and seq_len dims
        Q = torch.transpose(Q, 1, 2)
        K = torch.transpose(K, 1, 2)
        V = torch.transpose(V, 1, 2)

        batch_size, num_heads, seq_len, d_k = Q.size()

        if self.RoPE:          
            self.token_positions = torch.arange(0, seq_len, device=x.device).unsqueeze(0).unsqueeze(0)
            Q = self.RoPE(Q,token_positions=self.token_positions)
            K = self.RoPE(K,token_positions=self.token_positions)

        mask = torch.tril(torch.ones(seq_len, seq_len, dtype=bool))
        attention = scaled_dot_product_attention(Q, K, V, mask=mask)

        attention = torch.transpose(attention, 1, 2)

        return self.W_o(self.merge_heads(attention))

class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, rope=False, theta=None, max_seq_len=None, device=None, dtype=None):
        super().__init__()
        kwargs = {'device': device, 'dtype': dtype}

        self.RMS1 = RMSNorm(d_model=d_model)
        self.MHSA = MultiheadAttention(d_model=d_model, num_heads=num_heads, rope=rope, theta=theta, max_seq_len=max_seq_len)
        self.RMS2 = RMSNorm(d_model=d_model)
        self.FFN = SwiGLU(d_model=d_model, d_ff=d_ff)

    def forward(self, x):
        y = self.MHSA(self.RMS1(x))
        y += x

        out = self.FFN(self.RMS2(y))
        out += y
        return out

class TransformerLM(nn.Module):
    """
    Follow our description of the embedding in Section 3.1.1
    feed this into num_layers Transformer blocks,
    and then pass that into the three output layers to obtain a distribution over the vocabulary.
    """
    def __init__(self, d_model, num_heads, d_ff, vocab_size, context_length, num_layers, rope=False, theta=None, device=None, dtype=None):
        super().__init__()
        kwargs = {'device': device, 'dtype': dtype}

        self.embedding = Embedding(vocab_size, d_model, **kwargs)
        self.transformer_blocks = nn.ModuleList([TransformerBlock(d_model, num_heads, d_ff, rope=rope, theta=theta, max_seq_len=context_length, **kwargs) for _ in range(num_layers)])
        self.norm = RMSNorm(d_model, **kwargs)

        self.output_embedding = Linear(d_model, vocab_size, **kwargs)
    
    def forward(self, x: torch.Tensor):
        x = self.embedding(x)
        for transformer_block in self.transformer_blocks:
            x = transformer_block(x)
        x = self.norm(x)
        logits = self.output_embedding(x)
        return logits

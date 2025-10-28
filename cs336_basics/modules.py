import torch.nn as nn
import torch

from jaxtyping import Float

from cs336_basics.utils import scaled_dot_product_attention

class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()
        kwargs = {'device': device, 'dtype': dtype}

        weights = torch.empty(out_features, in_features, **kwargs)
        sig = 2 / (in_features+out_features)
        self.weights = nn.Parameter(torch.nn.init.trunc_normal_(weights, mean=0.0, std=sig, a=-3*sig, b=3*sig))

    def forward(self, x: torch.Tensor):
        return x @ self.weights.T

class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        kwargs = {'device': device, 'dtype': dtype}

        weights = torch.empty(num_embeddings, embedding_dim, **kwargs)
        self.weights = nn.Parameter(torch.nn.init.trunc_normal_(weights, mean=0.0, std=1, a=-3, b=3))

    def forward(self, token_ids):
        return self.weights[token_ids]

class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-5, device=None, dtype=None):
        super().__init__()
        kwargs = {'device': device, 'dtype': dtype}

        weights = torch.ones(d_model, **kwargs)
        self.weights = nn.Parameter(weights)
        self.eps = eps
    
    def _rms(self, x: torch.Tensor):
        return torch.sqrt(torch.mean(x**2, dim=-1, keepdim=True) + self.eps)
    
    def forward(self, x: torch.Tensor):
        in_dtype = x.dtype
        x = x.to(torch.float32)
        result = (x / self._rms(x)) * self.weights
        return result.to(in_dtype)
    
class Silu(nn.Module):
    def __init__(self, device=None, dtype=None):
        kwargs = {'device': device, 'dtype': dtype}
        super().__init__()

    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(x)

class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff, device=None, dtype=None):
        kwargs = {'device': device, 'dtype': dtype}
        super().__init__()

        if d_ff is None:
            d_ff = int((8/3) * d_model)

        self.linear1 = Linear(d_model, d_ff, **kwargs)
        self.silu = Silu()
        self.linear2 = Linear(d_ff, d_model, **kwargs)
        self.linear3 = Linear(d_model, d_ff, **kwargs)

    def forward(self, x: torch.Tensor):
        r1 = self.linear1(x)
        r1 = self.silu(r1)

        r3 = self.linear3(x)
        r2 = self.linear2(r1 * r3)
        return r2

class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        kwargs = {'device': device}
        super().__init__()

        self.d_k = d_k
        self.theta = theta
        self.max_seq_len = max_seq_len

        def _theta(i, k):
            th =  i / (self.theta**((2*k) / d_k))
            return torch.as_tensor(th, device=device)
        def _get_rotation_block(i, k):
            th = _theta(i, k)
            c = torch.cos(th)
            s = torch.sin(th)

            return torch.stack([
                        torch.stack([ c, -s ]),
                        torch.stack([ s,  c ])
                    ])


        self.register_buffer("rotation_matrix", torch.zeros(self.max_seq_len, d_k // 2, 2, 2), persistent=False)
        for i in range(self.max_seq_len):
            for k in range(d_k // 2):
                self.rotation_matrix[i, k] = _get_rotation_block(i, k)
    
    def forward(self, x: torch.Tensor, token_positions: torch.Tensor):
        *prefix, seq_len, d_k = x.shape

        assert seq_len <= self.max_seq_len
        assert d_k == self.d_k

        x_pairs = x.view(*prefix, seq_len, self.d_k // 2, 2).unsqueeze(-1)
        x_rot_pairs = (self.rotation_matrix[token_positions] @ x_pairs).squeeze(-1)  
        
        return x_rot_pairs.reshape(*prefix, seq_len, self.d_k)
    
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


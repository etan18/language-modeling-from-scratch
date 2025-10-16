import torch.nn as nn
import torch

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
            th =  i / (self.theta**((2*k - 2) / d_k))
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
            for k in range(int(d_k / 2)):
                self.rotation_matrix[i, k] = _get_rotation_block(i, k)
    
    def forward(self, x: torch.Tensor, token_positions: torch.Tensor):
        *prefix, seq_len, d_k = x.shape

        assert seq_len == self.max_seq_len
        assert d_k == self.d_k

        x_pairs = x.view(*prefix, self.max_seq_len, self.d_k // 2, 2).unsqueeze(-1)
        x_rot_pairs = (self.rotation_matrix[token_positions] @ x_pairs).squeeze(-1)  
        
        return x_rot_pairs.reshape(*prefix, self.max_seq_len, self.d_k)


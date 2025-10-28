import os
import math
from typing import Optional, BinaryIO, IO
from jaxtyping import Float, Bool

import torch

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

def cross_entropy_loss(logits, targets):
    stable_logits = torch.sub(logits, torch.max(logits, dim=-1, keepdim=True).values)

    # https://gregorygundersen.com/blog/2020/02/09/log-sum-exp/
    log_sum_exp = torch.log(torch.sum(torch.exp(stable_logits), dim=-1, keepdim=True))
    log_probs = stable_logits - log_sum_exp

    target_log_probs = torch.gather(log_probs, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    return -torch.mean(target_log_probs)


def cosine_annealing_with_warmup(t: int, lr_max: float, lr_min: float, warmup: int, T_c: int):
    if t < warmup:
        return (t / warmup) * lr_max
    elif t > T_c: 
        return lr_min
    
    it = t - warmup
    total_it = T_c - warmup
    cosine = 1 + math.cos(math.pi * (it / total_it))
    return lr_min + 0.5 * (lr_max - lr_min) * cosine

def gradient_clipping(params, max_norm, eps: float=1e-6):
    running_norm = 0.0
    with torch.no_grad():
        for p in params:
            if p.grad is None:
                continue
            running_norm += torch.linalg.vector_norm(p.grad.data) ** 2
    
        running_norm = running_norm ** 0.5
        if running_norm > max_norm:
            scale = max_norm / (running_norm + eps)
            for p in params:
                if p.grad is None:
                    continue

                p.grad.data = scale * p.grad.data

def get_batch(x, batch_size, context_length, device=None):
    """
    Arguments:
    x: np.ndarray, integer array of token IDs,
    batch_size: int,
    context_length: int,

    Returns:
    (inputs, targets): a tuple of tensors where each tensor has shape (batch_size, context_length)
    """
    x = torch.from_numpy(x).to(device)

    idx = torch.randperm(len(x) - context_length)[:batch_size].unsqueeze(-1)
    offsets = torch.arange(context_length)

    inputs = x[idx + offsets]
    targets = x[idx + offsets + 1]

    return (inputs, targets)

class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr: Float, betas: tuple[Float, Float]=(0.9, 0.999), eps: Float = 1e-8, weight_decay: Float = 1.0):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        super().__init__(params=params, defaults={"lr": lr})

        self.alpha = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay

        self.t = 1

    def step(self):

        alpha_t = self.alpha * (math.sqrt(1 - self.beta2**self.t) / (1 - self.beta1**self.t))
        self.t += 1

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                
                state = self.state[p]
                grad = p.grad.data

                first_moment = state.get('first_moment', torch.zeros_like(grad))
                second_moment = state.get('second_moment', torch.zeros_like(grad))

                state.update({
                    'first_moment': self.beta1 * first_moment + (1 - self.beta1) * grad,
                    'second_moment': self.beta2 * second_moment + (1 - self.beta2) * grad**2
                })

                p.data -= alpha_t * (state.get('first_moment') / (torch.sqrt(state.get('second_moment')) + self.eps))
                p.data -= self.alpha * self.weight_decay * p.data

def save_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer, iteration: int, out: str | os.PathLike | BinaryIO | IO[bytes]):
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'iteration': iteration
    }
    torch.save(checkpoint, out)

def load_checkpoint(src: str | os.PathLike | BinaryIO | IO[bytes], model: torch.nn.Module, optimizer: torch.optim.Optimizer):
    checkpoint = torch.load(src)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['iteration']
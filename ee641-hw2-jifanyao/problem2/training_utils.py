"""
Training utilities for hierarchical VAE (Problem 2).
KL annealing / temperature annealing / free-bits helpers.
"""

import math
import torch

def kl_annealing_schedule(epoch, method='cyclical', T=100, cycles=4, ratio=0.5):
    """
    Return beta in [0,1] for current epoch.
    method: 'linear' | 'sigmoid' | 'cyclical'
    - linear: beta = min(1, epoch / T)
    - sigmoid: smoother warmup
    - cyclical: cosine cycles (Fu et al., cyclical annealing)
    """
    if method == 'linear':
        return float(min(1.0, epoch / max(1, T)))
    elif method == 'sigmoid':
        k, x0 = 0.1, T / 2
        return float(1 / (1 + math.exp(-k * (epoch - x0))))
    elif method == 'cyclical':
        # split [0..T] into "cycles" warmup windows; in each window beta ramps 0->1
        if cycles < 1: cycles = 1
        period = max(1, T // cycles)
        phase = epoch % period
        # cosine warmup 0->1
        return float(0.5 * (1 - math.cos(math.pi * min(1.0, phase / max(1, int(period * ratio))))))
    else:
        return 1.0

def temperature_annealing_schedule(epoch, min_temp=0.6, max_temp=1.2, T=100):
    """
    Anneal temperature from max_temp -> min_temp for sharper Bernoulli logits.
    """
    p = min(1.0, epoch / max(1, T))
    return float(max_temp + (min_temp - max_temp) * p)

def apply_free_bits(kl_vec, free_bits_nats=0.5):
    """
    Free-bits: clamp per-dimension KL to a minimum to avoid posterior collapse.
    kl_vec: [B, D] or [D]; returns scalar KL with free-bits applied.
    """
    if kl_vec.dim() == 2:
        kl_per_dim = kl_vec.mean(0)
    else:
        kl_per_dim = kl_vec
    kl_fb = torch.clamp(kl_per_dim, min=free_bits_nats).sum()
    return kl_fb

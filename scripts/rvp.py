import numpy as np 
import torch

def glitch_mask(step, onset, duration):
    return (step >= onset) & (step < onset + duration)

def blank_frames(img, on):
    img_copy = img.clone()
    img_copy[on] = 0.0
    return img_copy

def step_candidates(chunks):
    candidates = []
    k = len(chunks)
    for i, chunk in enumerate(chunks):
        candidates.append(chunk[:, k - 1 - i])

    return torch.stack(candidates, dim=0)

def combine(candidates, rule, bad=None, coeff=0.01):
    k = candidates.shape[0]
    if rule == "mean":
        i = torch.arange(k)
        w = torch.exp(-coeff * i)
        w = w / w.sum()
        return  (w[:, None, None] * candidates).sum(0)
    elif rule == "even":
        return candidates.mean(0)
    elif rule == "median":
        return candidates.median(dim=0).values
    elif rule == "oracle":
        keep = (~bad).float()
        n = keep.sum(0)
        clean_total = (keep[:, :, None] * candidates).sum(0)
        clean_avg = clean_total / n.clamp(min=1)[:, None]
        return torch.where((n>0)[:, None], clean_avg, candidates.mean(0))


import numpy as np 
import torch
import os

def glitch_mask(step, onsets, duration):
    return (step >= onsets) & (step < onsets + duration)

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

class Hook:
    def __init__(self):
        self.rule = os.environ.get("RVP_RULE") or None
        self.duration = int(os.environ.get("RVP_DURATION", "0"))
        self.onset = os.environ.get("RVP_ONSET") or None
        self.glitch_seed = int(os.environ.get("RVP_GLITCH_SEED", "1234"))
        self.batch = -1
        self.plans = []
        self.bad = None

    def corrupt(self, obs, step):   
        if step == 0:
            self.batch = self.batch + 1
            n = obs["observation.state"].shape[0]
            if self.onset is not None:
                self.onsets = np.full(n, int(self.onset))
            else:
                rng = np.random.default_rng([1234, self.batch])
                self.onsets = rng.integers(0, (400 - self.duration + 1), n)
            self.plans = []
            print("hook is running, onsets: ", self.onsets)      
         
        mask = glitch_mask(step, self.onsets, self.duration)
        self.bad = torch.from_numpy(mask)
        if not mask.any():
            return obs, None
        clean = dict(obs)
        img = obs["observation.images.top"]
        obs["observation.images.top"] = blank_frames(img, self.bad)

        return obs, clean

    def set_clean(self, clean, envp, prep):   # stage 5
        pass

    def aggregate(self, policy, actions):     # stage 3
        raise NotImplementedError

    def on_reward(self, reward):          # stage 4
        pass

    def save(self):                       # stage 4
        pass

RVP = Hook()                              # the one shared object LeRobot will use




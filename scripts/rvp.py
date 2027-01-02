import numpy as np 
import torch
import os
import atexit
from detector import freeze_frames, block_frames 
from detector import image_stats, simple_flag, small, jump_step, plan_score, plan_flag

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
        w = w.to(candidates.device)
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
        self.glitch_flags = []
        self.out = os.environ.get("RVP_OUT") or None
        self.cur = None
        self.done = []
        if self.out:
            atexit.register(self.save)
        self.cf = (os.environ.get("RVP_CF") == "1")
        self.clean_batch = None
        self.clean_plans = []
        self.kind = os.environ.get("RVP_KIND") or "blank"
        self.held = None
        self.save_plans = os.environ.get("RVP_PLANS", "0") == "1"
        self.prev = None
        self.simple_now = None
        self.simple_flags = []
        self.trusted = None
        self.jump_now = None
        self.jump_flags = []
        self.plan_flags = []
        self.scores = []

    def damage(self, img):                
        if self.kind == "blank":
            return blank_frames(img, self.bad)
        if self.kind == "freeze":
            return freeze_frames(img, self.bad, self.held)
        if self.kind == "block":
            return block_frames(img, self.bad)
        raise ValueError(f"unknown RVP_KIND {self.kind}")

    def corrupt(self, obs, step):   
        if step == 0:
            self.end_batch()
            self.batch = self.batch + 1
            n = obs["observation.state"].shape[0]
            if self.onset is not None:
                self.onsets = np.full(n, int(self.onset))
            else:
                rng = np.random.default_rng([self.glitch_seed, self.batch])
                self.onsets = rng.integers(0, (400 - self.duration + 1), n)
            self.plans = []
            self.glitch_flags = []
            self.clean_plans = []
            print("hook is running, onsets: ", self.onsets)      
            self.cur = {"onset": self.onsets, "glitched": [], "state": [], "reward": [], "share": [], 
                        "action_error": [], "shared": []}
            self.prev = None
            self.simple_flags = []
            self.trusted = torch.full((n, 12, 16), float("nan"))
            self.jump_flags = []
            self.plan_flags = []
            self.scores = []
            for name in ("bright", "change", "center", "flagged_simple", "flagged_plan",
                         "score_plan", "dropped", "plans", "score_jump", "flagged_jump", "pic"):
                self.cur[name] = []
            print("settings: kind", self.kind, "duration", self.duration, "rule", self.rule, "cf", self.cf)
            self.held = obs["observation.images.top"].clone()
                     
        mask = glitch_mask(step, self.onsets, self.duration)
        self.bad = torch.from_numpy(mask)
        self.cur["glitched"].append(mask)
        self.cur["state"].append(obs["observation.state"].detach().cpu().numpy())
        img = obs["observation.images.top"]
        self.held = torch.where(self.bad[:, None, None, None], self.held, img)
        seen = self.damage(img) if mask.any() else img
        bright, change = image_stats(seen, self.prev)
        self.simple_now = simple_flag(bright, change)
        self.prev = seen.clone()
        self.cur["bright"].append(bright.cpu().numpy())
        self.cur["change"].append(change.cpu().numpy())
        middle = seen[:, :, seen.shape[2] // 2, seen.shape[3] // 2].mean(1)
        self.cur["center"].append(middle.cpu().numpy())
        self.cur["flagged_simple"].append(self.simple_now.cpu().numpy())
        pic = small(seen)
        jump, self.jump_now, self.trusted = jump_step(pic, self.trusted, self.simple_now)
        self.cur["score_jump"].append(jump.cpu().numpy())
        self.cur["flagged_jump"].append(self.jump_now.cpu().numpy())
        if self.save_plans:
            self.cur["pic"].append(pic.cpu().numpy())
        if not mask.any():
            return obs, None
        clean = dict(obs)
        obs["observation.images.top"] = seen
        return obs, clean

    def set_clean(self, clean, envp, prep):   
        if clean is None:
            self.clean_batch = None
        else:
            self.clean_batch = prep(envp(clean))

    def aggregate(self, policy, actions):   
        self.plans.append(actions)
        self.glitch_flags.append(self.bad.to(actions.device))
        self.simple_flags.append(self.simple_now.to(actions.device))
        self.jump_flags.append(self.jump_now.to(actions.device))
        if len(self.plans) > 100:
            self.plans.pop(0)
            self.glitch_flags.pop(0)
            self.simple_flags.pop(0)
            self.jump_flags.pop(0)
            self.plan_flags.pop(0)

        if self.plan_flags:
            older = torch.stack(self.plan_flags)
        else:
            older = torch.zeros(0, len(actions), dtype=torch.bool, device=actions.device)
        score = plan_score(self.plans, older)
        self.scores.append(score)
        flag = plan_flag(torch.stack(self.scores))
        self.plan_flags.append(flag)
        self.cur["score_plan"].append(score.cpu().numpy())
        self.cur["flagged_plan"].append(flag.cpu().numpy())
        if self.save_plans:
            self.cur["plans"].append(actions.cpu().numpy())
        cands = step_candidates(self.plans)
        bad_k = torch.stack(self.glitch_flags)
        self.cur["share"].append(bad_k.float().mean(0).detach().cpu().numpy())
        if self.rule == "simple":
            rule, drop = "oracle", torch.stack(self.simple_flags)
        elif self.rule == "jump":
            rule, drop = "oracle", torch.stack(self.jump_flags)
        elif self.rule == "plan":
            rule, drop = "oracle", torch.stack(self.plan_flags)
        else:
            rule, drop = self.rule, bad_k
        self.cur["dropped"].append(drop.float().mean(0).cpu().numpy())
        real = combine(cands, rule, drop)
        if not self.cf:
            return real
        if self.clean_batch is not None:
            clean_actions = policy.predict_action_chunk(self.clean_batch)
        else:
            clean_actions = actions
        self.clean_plans.append(clean_actions)
        if len(self.clean_plans) > 100:
            self.clean_plans.pop(0)
        clean_cands = step_candidates(self.clean_plans)
        ideal = combine(clean_cands, rule, drop)
        err = (real - ideal).abs().mean(-1)
        self.cur["action_error"].append(err.detach().cpu().numpy())
 
        diff = cands - clean_cands
        m = bad_k.unsqueeze(-1).float()
        count = m.sum(0)
        avg_size = ((diff * m).sum(0) / count).abs().sum(-1)
        size_avg = ((diff.abs() * m).sum(0) / count).sum(-1)
        shared = avg_size / size_avg
        self.cur["shared"].append(shared.detach().cpu().numpy())
        return real

    def on_reward(self, reward):          # stage 4
        if self.cur is not None:
            self.cur["reward"].append(reward)
    
    def end_batch(self):
        if self.cur is None:    
            return
        batch = {"onset": self.cur.pop("onset")}
        for name, steps in self.cur.items():
            if not steps:                 
                continue
            a = np.stack(steps, axis=1)
            missing = 400 - a.shape[1]
            pad = [(0, 0), (0, missing)] + [(0, 0)] * (a.ndim - 2)                                 
            batch[name] = np.pad(a, pad)
        self.done.append(batch)
        self.cur = None

    def save(self):                     
        self.end_batch()
        if not self.out or not self.done:
            return
        arrays = {name: np.concatenate([b[name] for b in self.done], axis=0) for name in self.done[0]}
        np.savez_compressed(self.out, **arrays)

RVP = Hook()                            


import numpy as np
import torch
import torch.nn.functional as F

BLACK = 0.01
SAME= 0
JUMP = 0.03                         
THRESHOLD = 1.0

def plan_score(plans, flagged):
    return torch.zeros(plans[-1].shape[0], device=plans[-1].device)

def plan_flag(scores):
    return scores[-1] > THRESHOLD

def small(img):
    gray = img.mean(dim=1)
    return F.adaptive_avg_pool2d(gray, (12, 16))

def jump_step(pic, trusted, simple):
    score = torch.nan_to_num((pic - trusted).abs().mean(dim=(1,2)))
    flag = simple | (score > JUMP)
    trusted = torch.where(flag[:, None, None], trusted, pic)
    return score, flag, trusted

def image_stats(img, prev):
    bright = img.mean(dim=(1,2,3))
    if prev is None:                      
        return bright, torch.ones_like(bright)
    change = (img - prev).abs().mean(dim=(1,2,3))
    return bright, change

def simple_flag(bright, change):
    return (bright < BLACK) | (change <= SAME)

def freeze_frames(img, on, held):
    on = on[:, None, None, None]
    return torch.where(on, held, img)

def block_frames(img, on):
    out = img.clone()
    h, w = img.shape[-2:]
    box = out[:, :, h // 4:3 * h // 4, w // 4:3 * w // 4]
    box[on] = 0.5
    return out

def live_steps(reward):
    won = reward == 4
    before = np.cumsum(won, axis=1) - won
    return before == 0

def detector_scores(pred, true):
    hits = (pred & true).sum()
    false_alarms = (pred & ~true).sum()
    def share(a, b):
        return float(a / b) if b else 0.0
    return {"precision": share(hits, pred.sum()),
            "recall": share(hits, true.sum()),
            "false_alarm_rate": share(false_alarms, (~true).sum())}

def glitch_delays(pred, true):
    out = []
    for p, g in zip(pred, true):
        if not g.any():
            continue
        hit = p & g
        start = np.argmax(g)
        out.append(np.argmax(hit) - start if hit.any() else np.nan)
    return np.array(out)

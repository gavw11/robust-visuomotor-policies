import numpy as np
import torch

def freeze_frames(img, on, held):
    on = on[:, None, None, None]
    return torch.where(on, held, img)

def block_frames(img, on):
    out = img.clone()
    h, w = img.shape[-2:]
    box = out[:, :, h // 4:3 * h // 4, w // 4:3 * w // 4]
    box[on] = 0.5
    return out

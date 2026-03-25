import torch
import torch.nn.functional as F
import numpy as np
from decoder import decode_torch_batch

# batch_size is the expected value, not the true size
def generate_batch(batch_size, threshold=0.01, device="cuda"):
    # 1. Initial random generation
    modified_batch_size = int(batch_size/0.45)
    encs = torch.rand(modified_batch_size, 8, device=device)*2 - 1
    imgs = decode_torch_batch(encs) # (B, H, W)
    
    # 2. Filter low-variance "junk"
    mask = imgs.view(imgs.shape[0], -1).std(dim=1) > threshold
    imgs = imgs[mask]
    encs = encs[mask]
    
    return imgs, encs
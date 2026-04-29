import torch
import torch.nn.functional as F
from pathlib import Path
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

def generate_n(n, device="cuda"):
    imgs = torch.empty((n,128,128), device=device)
    encs = torch.empty((n,8), device=device)
    i = 0
    while i < n:
        img, enc = generate_batch(32, device=device)
        e = min(i + enc.shape[0], n)
        encs[i:e] = enc[0:e-i]
        imgs[i:e] = img[0:e-i,0]
        i += enc.shape[0]
        
    return (imgs, encs)
    

def group_means(k, n, device="cuda"):
    imgs, encs = generate_n(n, device=device)
    
    means = torch.rand(k, 8, device=device)*2 - 1
    delta_means = torch.ones_like(means)
    while torch.all(delta_means != 0):
        new_means = torch.zeros_like(means)
        distances = torch.norm(encs[None,:,:] - means[:,None,:],dim=2)
        cluster_indices = torch.argmin(distances, dim=0)
        for i in range(k):
            group_encs = encs[cluster_indices == i]
            new_means[i] = torch.mean(group_encs, dim=0)
        delta_means = new_means - means
        means = new_means
        
    return means

def generate_dataset(n):
    means = group_means(16, 1000)
    imgs, encs = generate_n(n)
    clusters = torch.argmin(torch.norm(encs[None,:,:] - means[:,None,:], dim=2), dim=0)
    
    for i in range(16):
        cluster_path = Path(f"dataset/{i}")
        cluster_path.mkdir(exist_ok=True)
        
        torch.save(encs[clusters == i], cluster_path / "encodings.pt")
        torch.save(imgs[clusters == i], cluster_path / "images.pt")
        
    torch.save(means, "dataset/means.pt")

if __name__ == "__main__":
    generate_dataset(100000)
    
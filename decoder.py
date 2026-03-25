import torch
import torch.nn.functional as F

def mul(M,a,b):
    return torch.einsum('b...j, b...k, bijk -> b...i', a, b, M)

def decode_torch_batch(x, resolution=128, subsample=3, iterations=20, view_range=(-5,5), device="cuda"):
    """
    x: (B, 8) stack of encodings
    returns: (B, res, res) unsqueezed stack of fractal images
    """

    B = x.shape[0]
    # defines how multiplication is done in this algebra
    M = x.to(device).view(B, 2, 2, 2) # (B, 2, 2, 2)

    M = x.view(-1, 2, 2, 2)  # (B, 2, 2, 2)

    t = torch.linspace(*view_range, resolution*subsample, device=device)
    # world space coords
    p = torch.stack(torch.meshgrid(t, t, indexing='xy'), dim=-1)
    p = p.expand(B, *p.shape)  # (B, H, W, 2)
    #z = torch.zeros_like(p)
    z = p

    for _ in range(iterations):
        # p -> p*p - bias
        z = mul(M, z, z) - 1
        z = torch.clamp(z, -1e6, 1e6)
    
    # downscale back to resolution
    img = (z.norm(dim=-1) > 100).float()
    return F.avg_pool2d(img.unsqueeze(1), kernel_size=subsample)
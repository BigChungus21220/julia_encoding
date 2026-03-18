import torch
import torch.nn as nn
import torch.nn.functional as F
from decoder import decode_torch_batch
import numpy as np

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.LazyConv2d(32, 5, padding='same'),
            nn.ReLU(),
            nn.LazyConv2d(32, 5, padding='same'),
            nn.ReLU(),
            nn.LazyConv2d(32, 5, padding='same'),
            nn.ReLU(),
            
            nn.MaxPool2d(2),

            nn.LazyConv2d(128, 3, padding='same'),
            nn.ReLU(),
            nn.LazyConv2d(128, 3, padding='same'),
            nn.ReLU(),
            
            nn.MaxPool2d(2),

            nn.LazyConv2d(256, 3, padding='same'),
            nn.ReLU(),
            nn.LazyConv2d(256, 3, padding='same'),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            
            nn.LazyLinear(16),
            nn.ReLU(),
            nn.LazyLinear(8),
            nn.Tanh()
        )

    def forward(self, x):
        return self.net(x)

def generate_batch(batch_size):
    encodings = torch.rand(batch_size, 8, device=device)*2 - 1

    imgs = decode_torch_batch(encodings)  # (B, H, W)
    imgs = imgs              # (B, 1, H, W)

    return imgs, encodings


# training loop
device = "cuda" if torch.cuda.is_available() else "cpu"

model = Encoder().to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-4)

for step in range(10000):
    imgs, enc = generate_batch(batch_size=32)

    imgs = imgs.to(device)
    enc = enc.to(device)


    # loss definition
    with torch.no_grad():
        target_imgs = decode_torch_batch(enc)

    p_enc = model(target_imgs)
    p_imgs = decode_torch_batch(p_enc)
    
    loss = F.mse_loss(p_enc, enc)


    opt.zero_grad()
    loss.backward()
    opt.step()

    if step % 100 == 0:
        print(f"step {step} loss {loss.item():.4f}")
        
torch.save(model.state_dict(), "fractal_encoder.pt")
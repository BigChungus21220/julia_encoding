import torch
import torch.nn as nn
import torch.nn.functional as F
from generate_batch import generate_batch
import os
import matplotlib.pyplot as plt
from decoder import decode_torch_batch

def vis_results(imgs, p_enc, step, folder="vis"):
    if not os.path.exists(folder):
        os.makedirs(folder)

    n_samples = 8
    orig_imgs = imgs[:n_samples].detach().cpu().squeeze(1).numpy()
    
    with torch.no_grad():
        decoded_imgs = decode_torch_batch(p_enc[:n_samples]).squeeze(1).cpu().numpy()

    fig, axes = plt.subplots(2, n_samples, figsize=(20, 6))
    fig.suptitle(f"Step {step} | Reconstruction", fontsize=16)

    for i in range(n_samples):
        # Row 1: Target (Input to the model)
        axes[0, i].imshow(orig_imgs[i], cmap='magma')
        axes[0, i].axis('off')
        if i == 0: axes[0, i].set_title("Target", loc='left')

        # Row 2: Prediction (What the model 'sees')
        axes[1, i].imshow(decoded_imgs[i], cmap='magma')
        axes[1, i].axis('off')
        if i == 0: axes[1, i].set_title("Predicted", loc='left')

    plt.tight_layout()
    
    plt.savefig(f"{folder}/step_{step:05d}.png")
    plt.savefig(f"{folder}/latest.png")
    plt.close(fig)
    
class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.conv(x)
        res = self.shortcut(x) 
        return F.relu(out + res)
    
class Encoder(nn.Module):
    def __init__(self, output_dim=8):
        super().__init__()
        
        # Stage 1: Global Understanding
        self.first_pass = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            ResBlock(32, 64, stride=2),
            ResBlock(64, 128, stride=2),
            ResBlock(128, 256, stride=2),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, output_dim)
        )
        
        # Stage 2: Error Feature Extraction (Looking at the Difference)
        # Input: 1 channel (Original - Rendered)
        self.refine_error = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1), # 64x64 -> 32x32
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), # 32x32 -> 16x16
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1), # 16x16 -> 8x8
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)), # Keep a small spatial grid
            nn.Flatten() # 128 * 2 * 2 = 512 features
        )
        
        # Stage 3: Parameter Correction
        # Input: Error features (1024) + Current Encoding (8)
        self.refine_tune = nn.Sequential(
            nn.Linear(512 + output_dim, 256),
            nn.ReLU(),
            nn.Linear(256, output_dim) # Outputs the DELTA (change)
        )

        # Initialize the final layer of refinement to zero
        # This ensures enc1 = enc0 + 0 at the start of training
        nn.init.zeros_(self.refine_tune[-1].weight)
        nn.init.zeros_(self.refine_tune[-1].bias)

        # Optional: You can also initialize the refine_error 
        # with small weights to prevent massive initial deltas
        # but zeroing the final 'gate' is the most important part.

    def add_coords(self, x):
        B, _, H, W = x.shape
        xx = torch.linspace(-1, 1, W, device=x.device).view(1, 1, 1, W).expand(B, 1, H, W)
        yy = torch.linspace(-1, 1, H, device=x.device).view(1, 1, H, 1).expand(B, 1, H, W)
        return torch.cat([x, xx, yy], dim=1)

    def forward(self, img):
        """
        img: (B, 1, H, W) target fractal
        n_steps: number of refinement iterations
        """
        # 1. Initial "Rough" Guess
        img_coords = self.add_coords(img)
        current_enc = self.first_pass(img_coords)
        
        # Store all versions for deep supervision
        all_encodings = [current_enc]
        all_decodings = []
        
        for _ in range(3):
            with torch.no_grad():
                rendered = decode_torch_batch(current_enc)
                #all_decodings.append(rendered)
            
            error_img = img - rendered
            error_feats = self.refine_error(error_img)
            delta = self.refine_tune(torch.cat([error_feats, current_enc], dim=1))
            
            current_enc = current_enc + delta
            all_encodings.append(current_enc)
        #with torch.no_grad():
            #rendered = decode_torch_batch(current_enc)
            #all_decodings.append(rendered)

        return (all_encodings, all_decodings)


# possible future strategies:
# best of 4: allow the model to return 4 encodings and somehow get it to optimize so that the guesses are properly separated
#   will require less refinement for efficency
# structure awareness
#   somehow encode structure directly instead of allowing it to be learned
# 

# training loop
device = "cuda" if torch.cuda.is_available() else "cpu"

model = Encoder().to(device)
opt = torch.optim.Adam(model.parameters(), lr=3e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10000, eta_min=1e-6)

for step in range(10000):
    img, enc = generate_batch(32)
    if img.shape[0] < 2: continue
    
    img = img.to(device)
    enc = enc.to(device)
    
    p_encs, p_imgs = model(img)
    loss = F.mse_loss(p_encs[0], enc)
    #l_enc = 0
    weight_growth = 1.5
    weight = 1
    for i in range(1,len(p_imgs)):
        p_img = p_imgs[i]
        p_enc = p_encs[i]
        l_enc = p_encs[i-1]
        
        #img_loss = F.l1_loss(p_img, img)
        enc_loss = F.mse_loss(p_enc, enc)
        loss += weight*enc_loss + torch.mean((p_enc - l_enc)**2)*0.05
        weight *= weight_growth

    opt.zero_grad()
    loss.backward()
    opt.step()
    scheduler.step()
    #if (weight_growth < 1.3):
    #    weight_growth += 0.002

    if step % 100 == 0:
        # Calculate Image-Space Error (for your own observation)
        with torch.no_grad():
             print(f"step {step}: loss {loss.item():.6f}")
             
    if step % 500 == 0:
        with torch.no_grad():
            vis_results(img, p_encs[-1], step)


torch.save(model.state_dict(), "fractal_encoder.pt")
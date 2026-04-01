import torch
import torch.nn as nn
import torch.nn.functional as F
from generate_batch import generate_batch
import os
import matplotlib.pyplot as plt
from decoder import decode_torch_batch
from vis import vis_results

# other strategies:
# bigger model
# autoencoder: train an autoencoder to encode input images, train another encoder to encode from produced encoding to 2x2x2 encoding
# model partitioning: partition the space into chunks and train a model on each chunk
#  - 8 dimensions is too many to effectively grid partition
#  - do k-means clustering to get k partitioning regions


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
    
class MultiHypothesisEncoder(nn.Module):
    def __init__(self, output_dim=8, n_heads=4):
        super().__init__()
        self.output_dim = output_dim
        self.n_heads = n_heads
        
        # Backbone: Same ResNet structure
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            ResBlock(32, 64, stride=2),
            ResBlock(64, 128, stride=2),
            ResBlock(128, 256, stride=2),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(4096, 512),
            nn.ReLU(inplace=True)
        )
        
        # Head 1: Initial 4 Guesses
        self.first_pass_head = nn.Linear(512, output_dim * n_heads)
        
        # Head 2: Refinement Module (Shared across heads)
        self.refine_error = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=3, stride=2, padding=1), # [Target, Rendered]
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten()
        )
        self.refine_tune = nn.Linear(512 + output_dim, output_dim)
        
        # Head 3: The Selector (Classification)
        # Input: Original Image (1) + 4 Refined Images (4) = 5 channels
        self.selector = nn.Sequential(
            nn.Conv2d(1 + n_heads, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.AdaptiveAvgPool2d((4, 4)), # More spatial awareness for selection
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 256),
            nn.ReLU(),
            nn.Linear(256, n_heads)
        )
        
        with torch.no_grad():
            self.first_pass_head.weight.data.uniform_(-0.1, 0.1)
            self.first_pass_head.bias.data.normal_(0, 0.5)

    def forward(self, img):
        B, _, H, W = img.shape
        img_coords = self.add_coords(img)
        
        # --- Stage 1: First Pass ---
        features = self.backbone(img_coords)
        # Reshape to (B, 4, 8)
        init_guesses = torch.tanh(self.first_pass_head(features).view(B, self.n_heads, self.output_dim))
        
        # --- Stage 2: Refinement ---
        
        # get guessed images
        current_guesses = init_guesses.reshape(-1, self.output_dim)
        with torch.no_grad():
            rendered = decode_torch_batch(current_guesses) # (B*4, 1, H, W)
        target_imgs = img.repeat_interleave(self.n_heads, dim=0)
        
        refine_in = torch.cat([target_imgs, rendered], dim=1) # (B*4, 2, H, W)
        error_feats = self.refine_error(refine_in)
        
        # Calculate Delta and update
        delta = self.refine_tune(torch.cat([error_feats, current_guesses], dim=1))
        refined_guesses = torch.tanh(current_guesses + delta).view(B, self.n_heads, self.output_dim)
        
        # --- Stage 3: Selector ---
        
        # Get all refined images for selection
        with torch.no_grad():
            final_rendered = decode_torch_batch(refined_guesses.view(-1, self.output_dim))
            final_rendered = final_rendered.view(B, self.n_heads, H, W)
            
        # Input to selector: concat(original_img, 4_rendered_imgs)
        selector_in = torch.cat([img, final_rendered], dim=1)
        selection_logits = self.selector(selector_in)
        
        return init_guesses, refined_guesses, selection_logits

    def add_coords(self, x):
        B, _, H, W = x.shape
        xx = torch.linspace(-1, 1, W, device=x.device).view(1, 1, 1, W).expand(B, 1, H, W)
        yy = torch.linspace(-1, 1, H, device=x.device).view(1, 1, H, 1).expand(B, 1, H, W)
        return torch.cat([x, xx, yy], dim=1)


def multi_hypo_loss(preds, target):
    """
    preds: (B, 4, 8)
    target: (B, 8)
    """
    B = preds.shape[0]
    
    # 1. Winner-Takes-All MSE
    # Distances between each of 4 heads and the single target
    dist_to_target = torch.mean((preds - target.unsqueeze(1))**2, dim=-1) # (B, 4)
    best_mse, winner_idx = torch.min(dist_to_target, dim=1)
    wta_loss = best_mse.mean()
    
    return wta_loss, winner_idx

# training loop
device = "cuda" if torch.cuda.is_available() else "cpu"

NUM_STEPS = 10000

model = MultiHypothesisEncoder().to(device)
opt = torch.optim.Adam(model.parameters(), lr=3e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=NUM_STEPS, eta_min=1e-6)

for step in range(NUM_STEPS):
    img, enc = generate_batch(32)
    if img.shape[0] < 2: continue
    
    img = img.to(device)
    enc = enc.to(device)
    
    # 1. Get model outputs
    init_g, refined_g, logits = model(img)

    # 2. Find the "Oracle" Winner (Which head is actually closest to target?)
    # target (B, 8) -> (B, 1, 8)
    # refined_g (B, 4, 8)
    with torch.no_grad():
        mse_per_head = torch.mean((refined_g - enc.unsqueeze(1))**2, dim=-1) # (B, 4)
        oracle_winner = torch.argmin(mse_per_head, dim=1) # The 'Correct' class index

    # 3. Multi-Hypothesis Loss (WTA)
    # We use the oracle_winner to only penalize the head that was best
    best_head_mse = mse_per_head[torch.arange(img.shape[0]), oracle_winner]
    loss_mse = best_head_mse.mean()

    # 4. Selector Loss
    # We train the selector to predict the oracle_winner
    loss_selector = F.cross_entropy(logits, oracle_winner)

    loss = loss_mse + loss_selector
    
    probs = F.softmax(logits, dim=1)
    entropy_loss = -torch.mean(torch.sum(probs * torch.log(probs + 1e-8), dim=1))
    loss += 0.01 * entropy_loss # Encourages the model to use all 4 heads occasionally

    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    
    opt.step()
    scheduler.step()

    if step % 100 == 0:
        # Calculate Image-Space Error (for your own observation)
        with torch.no_grad():
             print(f"step {step}: loss {loss.item():.6f}")
             
    if step % 500 == 0 or step == NUM_STEPS-1:
        # init_guesses: (B, 4, 8), refined_guesses: (B, 4, 8), logits: (B, 4)
        init_g, refined_g, logits = model(img)
        vis_results(img, refined_g, logits, step)


torch.save(model.state_dict(), "fractal_encoder.pt")
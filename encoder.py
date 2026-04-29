import torch
import torch.nn as nn
import torch.nn.functional as F
from decoder import decode_torch_batch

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
    
class FractalClassifier(nn.Module):
    def __init__(self, num_classes=16):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            ResBlock(64, 128, stride=2),
            ResBlock(128, 256, stride=2),
            ResBlock(256, 512, stride=2),
            
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Linear(256, num_classes)
        )
        
    def add_coords(self, x):
        B, _, H, W = x.shape
        xx = torch.linspace(-1, 1, W, device=x.device).view(1, 1, 1, W).expand(B, 1, H, W)
        yy = torch.linspace(-1, 1, H, device=x.device).view(1, 1, H, 1).expand(B, 1, H, W)
        return torch.cat([x, xx, yy], dim=1)

    def forward(self, img):
        x = self.add_coords(img)
        return self.classifier(x)
    
class SpecialistEncoder(nn.Module):
    def __init__(self, output_dim=8):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            ResBlock(64, 64, stride=1),
            ResBlock(64, 128, stride=2),
            ResBlock(128, 128, stride=1),
            ResBlock(128, 256, stride=2),
            
            nn.AdaptiveAvgPool2d((8, 8)), 
            nn.Flatten(),
            nn.Linear(256 * 8 * 8, 1024),
            nn.ReLU(),
            nn.Linear(1024, output_dim)
        )
        
        self.refine_error = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=3, stride=2, padding=1), # [Target, Rendered]
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten()
        )
        
        self.refine_tune = nn.Sequential(
            nn.Linear(512 + output_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(64),
            nn.Linear(64, output_dim),
            nn.Tanh()
        )
        
    def add_coords(self, x):
        B, _, H, W = x.shape
        xx = torch.linspace(-1, 1, W, device=x.device).view(1, 1, 1, W).expand(B, 1, H, W)
        yy = torch.linspace(-1, 1, H, device=x.device).view(1, 1, H, 1).expand(B, 1, H, W)
        return torch.cat([x, xx, yy], dim=1)

    def forward(self, img):
        img_coords = self.add_coords(img)
        enc = self.backbone(img_coords)
        
        with torch.no_grad():
            rendered = decode_torch_batch(enc)
        img_coords_guess = torch.cat([img_coords, rendered], dim=1)
        
        error = self.refine_error(img_coords_guess)
        delta = self.refine_tune(torch.cat([error, enc], dim=1))
        enc += 0.25*delta
            
        return enc
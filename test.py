from decoder import decode_torch_batch
import torch
import matplotlib.pyplot as plt
import cv2 as cv
import numpy as np

B = 16
encodings = torch.rand(B, 8, device="cuda") * 2 - 1

imgs = decode_torch_batch(encodings)  # (B, H, W)

imgs = imgs.detach().squeeze(1).cpu()

fig, axes = plt.subplots(1, B, figsize=(4*B, 4))

for i in range(B):
    cv.imwrite(f"./images/data_{i}.png", np.array(imgs[i])*255)
    axes[i].imshow(imgs[i], cmap='gray')
    axes[i].axis('off')
    axes[i].set_title(f"Sample {i}")

plt.tight_layout()
plt.show()
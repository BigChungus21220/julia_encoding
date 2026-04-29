import matplotlib.pyplot as plt
from generate_datset import generate_batch
import math

def disp_imgs(imgs, cols = 8):
    B = imgs.shape[0]

    plot_imgs = imgs.detach().squeeze().cpu().numpy()

    rows = math.ceil(B / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(20, 2.5 * rows))
    axes = axes.flatten()

    for i in range(len(axes)):
        if i < B:
            axes[i].imshow(plot_imgs[i], cmap='magma')
            axes[i].set_title(f"Sample {i}", fontsize=8)
        
        axes[i].axis('off')

    plt.tight_layout()
    plt.show()
    
imgs, encs = generate_batch(32)

disp_imgs(imgs)
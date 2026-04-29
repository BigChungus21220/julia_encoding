import torch
import matplotlib.pyplot as plt
import os
from decoder import decode_torch_batch

def vis_results(img, guess, step, loss, folder="vis"):
    if not os.path.exists(folder):
        os.makedirs(folder)

    N = 8
    
    img_cpu = img[:N].detach().cpu().squeeze(1).numpy()
    guess_cpu = guess[:N].detach().cpu().squeeze(1).numpy()

    # 4. Create Grid: Rows = Target + 4 Heads, Cols = Samples
    fig, axes = plt.subplots(2, N, figsize=(N*3, 2*3))
    fig.suptitle(f"Step {step}, Mean Loss: {loss.item():.6f}", fontsize=16)

    for col in range(N):
        axes[0, col].imshow(img_cpu[col], cmap='magma')
        axes[0, col].set_title("TARGET" if col == 0 else "")
        axes[0, col].axis('off')

        axes[1, col].imshow(guess_cpu[col], cmap='magma')
        axes[1, col].set_title("PREDICTION" if col == 0 else "")
        axes[1, col].axis('off')

    plt.tight_layout()
    plt.savefig(f"{folder}/step_{step:05d}.png")
    plt.savefig(f"{folder}/latest.png")
    plt.close(fig)
import torch
import matplotlib.pyplot as plt
import os
from decoder import decode_torch_batch

def vis_results(img, refined_guesses, selection_logits, step, folder="vis"):
    if not os.path.exists(folder):
        os.makedirs(folder)

    n_samples = 8  # Keep it small so the 5-row grid is readable
    n_heads = refined_guesses.shape[1]
    
    # 1. Prepare Target Images (B, H, W)
    targets = img[:n_samples].detach().cpu().squeeze(1).numpy()
    
    # 2. Find the winner chosen by the Selector
    # selection_logits: (B, 4) -> (B,)
    selected_indices = torch.argmax(selection_logits, dim=1).detach().cpu().numpy()

    # 3. Render all hypotheses
    # Flatten (B, 4, 8) -> (B*4, 8) to batch-decode
    flat_guesses = refined_guesses[:n_samples].reshape(-1, refined_guesses.shape[-1])
    with torch.no_grad():
        all_rendered = decode_torch_batch(flat_guesses).cpu().squeeze().numpy()
    
    # Reshape back to (B, 4, H, W)
    all_rendered = all_rendered.reshape(n_samples, n_heads, *all_rendered.shape[1:])

    # 4. Create Grid: Rows = Target + 4 Heads, Cols = Samples
    fig, axes = plt.subplots(n_heads + 1, n_samples, figsize=(n_samples * 3, (n_heads + 1) * 3))
    fig.suptitle(f"Step {step} | Multi-Hypothesis Exploration", fontsize=16)

    for col in range(n_samples):
        # Row 0: The Ground Truth Target
        axes[0, col].imshow(targets[col], cmap='magma')
        axes[0, col].set_title("TARGET" if col == 0 else "")
        axes[0, col].axis('off')

        # Rows 1-4: The 4 Hypotheses
        winner = selected_indices[col]
        for row in range(n_heads):
            ax = axes[row + 1, col]
            ax.imshow(all_rendered[col, row], cmap='viridis')
            
            # Highlight the head the Selector picked
            if row == winner:
                ax.set_title(f"HEAD {row} [SELECTED]", color='green', fontweight='bold', fontsize=10)
                # Add a visible border
                for spine in ax.spines.values():
                    spine.set_edgecolor('green')
                    spine.set_linewidth(3)
            else:
                ax.set_title(f"HEAD {row}", fontsize=9, alpha=0.6)
                
            ax.axis('off')

    plt.tight_layout()
    plt.savefig(f"{folder}/step_{step:05d}.png")
    plt.savefig(f"{folder}/latest.png")
    plt.close(fig)
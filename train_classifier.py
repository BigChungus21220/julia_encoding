import torch
from vis import vis_results
from encoder import FractalClassifier
from decoder import decode_torch_batch
from pathlib import Path
from test_classifier import test_classifier
from pytopk import BalNoisedTopK

def load_n(data_path, num_per_class):
    # count size of each dataset
    gt_img = torch.zeros((num_per_class*16, 1, 128, 128))
    gt_class = torch.zeros(num_per_class*16, dtype=torch.int32)
    for i in range(16):
        dataset = torch.load(data_path / str(i) / "images.pt").unsqueeze(1)
        N = dataset.shape[0]
        gt_class[i*num_per_class:(i+1)*num_per_class] = i
        if N >= num_per_class:
            gt_img[i*num_per_class:(i+1)*num_per_class] = dataset[:num_per_class]
        else:
            padding_indices = torch.randint(high=N, size=(num_per_class - N,))
            gt_img[i*num_per_class:i*num_per_class + N] = dataset
            gt_img[i*num_per_class + N:(i + 1)*num_per_class] = dataset[padding_indices]
    return (gt_img, gt_class)
    
def train_classifier(steps=50000, lr=3e-4, batch_size=64):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    data_path = Path(f"dataset/")
    model_path = Path(f"models/")
    
    gt_img, gt_class = load_n(data_path, 2000)

    model = FractalClassifier().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-6)
    
    loss_func = BalNoisedTopK(4, 1.0)

    for step in range(steps):
        batch_idx = torch.randint(high=gt_img.shape[0], size=(batch_size,))
        img = gt_img[batch_idx]
        tar_class = gt_class[batch_idx]
        
        img = img.to(device)
        tar_class = tar_class.to(device)
        
        p_class = model(img)
        
        loss = loss_func(p_class, tar_class)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        opt.step()
        scheduler.step()

        if step % 100 == 0:
            with torch.no_grad():
                print(f"step {step}: loss {loss.item():.6f}")
                
        if step % 500 == 0 or step == steps-1:
            torch.save(model.state_dict(), model_path / "classifier.pt")
            torch.save(model.state_dict(), model_path / f"classifier_{step}.pt")
            test_classifier(step, N=2000, k=4)

train_classifier()
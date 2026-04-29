import torch
from vis import vis_results
from encoder import SpecialistEncoder
from decoder import decode_torch_batch
from pathlib import Path

def train_encoder(cluster, steps=10000, lr=3e-4, batch_size=32):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    data_path = Path(f"dataset/{cluster}")
    model_path = Path(f"models/{cluster}")
    model_path.mkdir(exist_ok=True)
    
    gt_img = torch.load(data_path / "images.pt").unsqueeze(1)
    gt_enc = torch.load(data_path / "encodings.pt")

    model = SpecialistEncoder().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-6)
    
    loss_func = torch.nn.MSELoss()

    for step in range(steps):
        batch_idx = torch.randint(high=gt_img.shape[0], size=(batch_size,))
        img = gt_img[batch_idx]
        enc = gt_enc[batch_idx]
        
        img = img.to(device)
        enc = enc.to(device)
        
        p_enc = model(img)
        
        loss = loss_func(p_enc, enc)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        opt.step()
        scheduler.step()

        if step % 100 == 0:
            with torch.no_grad():
                print(f"step {step}: loss {loss.item():.6f}")
                
        if step % 500 == 0 or step == steps-1:
            torch.save(model.state_dict(), model_path / "encoder.pt")
            torch.save(model.state_dict(), model_path / f"encoder_{step}.pt")
            p_img = decode_torch_batch(p_enc)
            vis_results(img, p_img, step, loss)

for i in range(1,16):
    train_encoder(i)
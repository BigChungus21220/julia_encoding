import torch
from torchmetrics.classification import MulticlassConfusionMatrix
from generate_datset import generate_n
from encoder import FractalClassifier

def test_classifier(step, N=500, k=2, device="cuda"):
    batch_size = 32
    imgs, encs = generate_n(N, device=device)

    means = torch.load("dataset/means.pt", map_location=device)
    target = torch.argmin(torch.norm(encs[None,:,:] - means[:,None,:], dim=2), dim=0)

    model = FractalClassifier().to("cuda")
    state_dict = torch.load("models/classifier.pt", map_location=torch.device('cuda'), weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    preds = torch.zeros((N,k), device=device)
    for i in range(N//batch_size + 1):
        start = i*batch_size
        count = min(batch_size, N - start)
        _, preds[start:start + count] = torch.topk(model(imgs[start:start + count].unsqueeze(1)), k, dim=1)

    accuracy = torch.count_nonzero(torch.any(preds == target[:,None], dim=1))/N
    print(f"step {step}: test accuracy (best of top {k}) {100*accuracy:.2f}%")

    metric = MulticlassConfusionMatrix(num_classes=16).to(device)
    metric.update(preds[:,0], target)
    fig, ax = metric.plot()
    fig.suptitle(f"Step {step} Confusion Matrix")
    fig.savefig(f"vis/confusion_matrix_{step}.png")
    fig.savefig(f"vis/latest.png")
    
if __name__ == "__main__":
    test_classifier(0, N=5000, k=4)
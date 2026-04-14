import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ─────────────────────────────────────────────────────────────────────────────
# 0. Device
# ─────────────────────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# ─────────────────────────────────────────────────────────────────────────────
# 1. Dataset  ← wraps your raw tensors; tells PyTorch how to index one sample
# ─────────────────────────────────────────────────────────────────────────────
class BlobDataset(Dataset):
    def __init__(self, filepath: str):
        data = torch.load(filepath, weights_only=True)
        self.X = data["X"]          # (N, 2)  float32
        self.y = data["y"]          # (N,)    int64

    def __len__(self):
        """Total number of samples."""
        return len(self.y)

    def __getitem__(self, idx):
        """Return one (feature, label) pair."""
        return self.X[idx], self.y[idx]


# ─────────────────────────────────────────────────────────────────────────────
# 2. DataLoader  ← batches, shuffles, and (optionally) parallelises loading
# ─────────────────────────────────────────────────────────────────────────────
dataset    = BlobDataset("multiclass_data.pt")
dataloader = DataLoader(
    dataset,
    batch_size=32,      # how many samples per gradient update
    shuffle=True,       # reshuffle every epoch so the model doesn't memorise order
)

print(f"Dataset size : {len(dataset)} samples")
print(f"Batches/epoch: {len(dataloader)}")

# Peek at one batch
X_batch, y_batch = next(iter(dataloader))
print(f"Batch X shape: {X_batch.shape}   y shape: {y_batch.shape}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Model  ← 3-layer fully-connected network (nn.Module)
#
#   Input(2) → Linear → ReLU → Linear → ReLU → Linear → Output(4)
# ─────────────────────────────────────────────────────────────────────────────
class ThreeLayerNet(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int, n_classes: int):
        super().__init__()

        # nn.Sequential stacks layers and calls them in order
        self.network = nn.Sequential(
            nn.Linear(in_features, hidden_dim),   # layer 1: learnable W + b
            nn.ReLU(),                             # activation (no parameters)
            nn.Linear(hidden_dim, hidden_dim),    # layer 2
            nn.ReLU(),
            nn.Linear(hidden_dim, n_classes),     # layer 3 → raw scores (logits)
        )

    def forward(self, x):
        """Define the forward pass; backward is handled automatically."""
        return self.network(x)


model = ThreeLayerNet(in_features=2, hidden_dim=64, n_classes=4).to(device)
print(f"\nModel architecture:\n{model}")

total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Trainable parameters: {total_params}")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Loss function  ← measures how wrong the model is
#    CrossEntropyLoss = Softmax + NegativeLogLikelihood (expects raw logits)
# ─────────────────────────────────────────────────────────────────────────────
loss_fn = nn.CrossEntropyLoss()


# ─────────────────────────────────────────────────────────────────────────────
# 5. Optimizer  ← updates weights using the computed gradients
#    Adam adapts the learning rate per parameter → usually converges faster
# ─────────────────────────────────────────────────────────────────────────────
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-3,         # initial learning rate
    weight_decay=1e-4,  # L2 regularisation (keeps weights small)
)


# ─────────────────────────────────────────────────────────────────────────────
# 6. LR Scheduler  ← decays the learning rate over time
#    StepLR multiplies lr by `gamma` every `step_size` epochs
# ─────────────────────────────────────────────────────────────────────────────
scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer,
    step_size=10,   # decay every 10 epochs
    gamma=0.5,      # new_lr = old_lr * 0.5
)


# ─────────────────────────────────────────────────────────────────────────────
# 7. Training loop
# ─────────────────────────────────────────────────────────────────────────────
EPOCHS = 30

for epoch in range(1, EPOCHS + 1):

    model.train()           # puts model in training mode (enables Dropout etc.)
    total_loss = 0.0
    correct    = 0

    for X_batch, y_batch in dataloader:

        # 7a. Move data to the same device as the model
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        # 7b. Forward pass → compute predictions (logits)
        logits = model(X_batch)             # shape: (batch, n_classes)

        # 7c. Compute loss
        loss = loss_fn(logits, y_batch)

       
        # 7e. Backward pass → compute gradients via autograd
        loss.backward()
        
        # 7f. Gradient clipping (optional but good practice)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        # 7g. Update weights
        optimizer.step()

         # 7d. Zero gradients ← MUST do before backward()
        #     Gradients accumulate by default; reset them each step
        optimizer.zero_grad()


        # Bookkeeping
        total_loss += loss.item() * len(y_batch)
        correct    += (logits.argmax(dim=1) == y_batch).sum().item()

    # 7h. Step the scheduler ONCE per epoch (not per batch)
    scheduler.step()

    avg_loss = total_loss / len(dataset)
    accuracy = correct / len(dataset) * 100
    current_lr = scheduler.get_last_lr()[0]

    if epoch % 5 == 0 or epoch == 1:
        print(f"Epoch {epoch:3d}/{EPOCHS} | "
              f"Loss: {avg_loss:.4f} | "
              f"Acc: {accuracy:.1f}% | "
              f"LR: {current_lr:.2e}")


# ─────────────────────────────────────────────────────────────────────────────
# 8. Inference  ← always wrap in torch.no_grad() to save memory
# ─────────────────────────────────────────────────────────────────────────────
model.eval()
with torch.no_grad():
    X_all = dataset.X.to(device)
    logits = model(X_all)
    preds  = logits.argmax(dim=1).cpu()
    final_acc = (preds == dataset.y).float().mean().item() * 100
    print(f"\nFinal accuracy on full dataset: {final_acc:.1f}%")

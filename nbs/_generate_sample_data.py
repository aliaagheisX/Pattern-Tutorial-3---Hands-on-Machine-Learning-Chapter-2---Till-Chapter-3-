"""
Generate sample datasets for PyTorch tutorial.
Produces:
  - regression_data.pt   : linear regression with noise
  - binary_clf_data.pt   : 2-class spiral dataset
  - multiclass_data.pt   : 4-class blob dataset
"""

import torch
import math


# ── 1. Linear Regression Data ─────────────────────────────────────────────────
# y = 3x + 2 + noise

torch.manual_seed(42)

N = 200
X_reg = torch.linspace(-3, 3, N).unsqueeze(1)          # (N, 1)
y_reg = 3.0 * X_reg + 2.0 + torch.randn(N, 1) * 0.8   # (N, 1)

torch.save({"X": X_reg, "y": y_reg, "true_w": 3.0, "true_b": 2.0},
           "regression_data.pt")
print(f"[regression]  X: {X_reg.shape}  y: {y_reg.shape}")


# ── 2. Binary Classification – Spiral ─────────────────────────────────────────
# Two interleaved spirals, classic non-linear boundary

def make_spiral(n_per_class: int = 200, noise: float = 0.15) -> tuple:
    angles, radii, labels = [], [], []
    for cls in range(2):
        theta_start = cls * math.pi                     # 0 or π
        t = torch.linspace(0, 1, n_per_class)
        theta = theta_start + t * 2 * math.pi
        r = t
        x1 = r * torch.cos(theta) + torch.randn(n_per_class) * noise
        x2 = r * torch.sin(theta) + torch.randn(n_per_class) * noise
        angles.append(torch.stack([x1, x2], dim=1))
        labels.append(torch.full((n_per_class,), cls, dtype=torch.long))
    return torch.cat(angles), torch.cat(labels)


X_bin, y_bin = make_spiral(n_per_class=200, noise=0.12)

torch.save({"X": X_bin, "y": y_bin, "n_features": 2, "n_classes": 2},
           "binary_clf_data.pt")
print(f"[binary clf]  X: {X_bin.shape}  y: {y_bin.shape}  classes: {y_bin.unique().tolist()}")


# ── 3. Multi-Class Classification – Gaussian Blobs ───────────────────────────
# 4 well-separated clusters in 2-D

def make_blobs(n_per_class: int = 150, n_classes: int = 4,
               std: float = 0.6) -> tuple:
    centers = torch.tensor([
        [2.0,  2.0],
        [-2.0,  2.0],
        [-2.0, -2.0],
        [2.0, -2.0],
    ])
    xs, ys = [], []
    for cls in range(n_classes):
        pts = centers[cls] + torch.randn(n_per_class, 2) * std
        xs.append(pts)
        ys.append(torch.full((n_per_class,), cls, dtype=torch.long))
    return torch.cat(xs), torch.cat(ys)


X_mc, y_mc = make_blobs(n_per_class=150, n_classes=4)

torch.save({"X": X_mc, "y": y_mc, "n_features": 2, "n_classes": 4},
           "multiclass_data.pt")
print(f"[multiclass]  X: {X_mc.shape}  y: {y_mc.shape}  classes: {y_mc.unique().tolist()}")


# ── Quick sanity check ─────────────────────────────────────────────────────────
print("\nLoading back and verifying shapes ...")
for fname, key in [("regression_data.pt", "X"),
                   ("binary_clf_data.pt", "X"),
                   ("multiclass_data.pt", "X")]:
    d = torch.load(fname)
    print(f"  {fname}: X={d['X'].shape}  y={d['y'].shape}")

print("\nDone. Files saved in the current working directory.")

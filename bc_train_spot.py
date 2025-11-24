#!/usr/bin/env python

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------------------
# Dataset: SpotBCDataset
# ----------------------------------------------------------------------------------
class SpotBCDataset(Dataset):
    """
    Simple dataset for Spot BC demos.

    Each shard ep_XXXX.npz must contain:
      - obs  : (T, 48)
      - goal : (T, 3)
      - act  : (T, 12)

    We flatten all episodes and build:
      X = [obs, goal]  -> (N, 51)
      y = act          -> (N, 12)
    """

    def __init__(self, root_dir: str):
        self.root = Path(root_dir)
        self.files = sorted(f for f in self.root.glob("ep_*.npz"))
        if not self.files:
            raise FileNotFoundError(f"No ep_*.npz files found in {self.root}")

        self.obs_list = []
        self.goal_list = []
        self.act_list = []

        for f in self.files:
            d = np.load(f)
            obs = d["obs"]    # (T, 48)
            goal = d["goal"]  # (T, 3)
            act = d["act"]    # (T, 12)

            # enforce float32
            self.obs_list.append(obs.astype(np.float32))
            self.goal_list.append(goal.astype(np.float32))
            self.act_list.append(act.astype(np.float32))

        # concatenate all episodes along time
        self.obs = np.concatenate(self.obs_list, axis=0)    # (N, 48)
        self.goal = np.concatenate(self.goal_list, axis=0)  # (N, 3)
        self.act = np.concatenate(self.act_list, axis=0)    # (N, 12)

        # precompute input X = [obs, goal]
        self.X = np.concatenate([self.obs, self.goal], axis=1)  # (N, 51)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        x = self.X[idx]    # (51,)
        y = self.act[idx]  # (12,)
        return torch.from_numpy(x), torch.from_numpy(y)


# ----------------------------------------------------------------------------------
# BC network
# ----------------------------------------------------------------------------------
class SpotBCNet(nn.Module):
    def __init__(self, input_dim: int = 48 + 3, act_dim: int = 12):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, act_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ----------------------------------------------------------------------------------
# Training / evaluation helpers
# ----------------------------------------------------------------------------------
def run_epoch(model, loader, optimizer, criterion, device, train: bool = True) -> float:
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    n_samples = 0

    with torch.set_grad_enabled(train):
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)

            pred = model(x)
            loss = criterion(pred, y)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            bs = x.size(0)
            total_loss += loss.item() * bs
            n_samples += bs

    return total_loss / max(n_samples, 1)


# ----------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train + export Spot BC policy and plot training curves.")
    parser.add_argument("--data_root", type=str, default="datasets/spot_bc_v1",
                        help="Directory containing ep_*.npz BC demos.")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=256, help="Batch size.")
    parser.add_argument("--val_frac", type=float, default=0.1, help="Fraction of data for validation.")
    parser.add_argument("--output", type=str, default="spot_bc_policy.pt",
                        help="Path to save TorchScript BC policy.")

    args = parser.parse_args()

    # ---------------- Dataset & loaders ----------------
    dataset = SpotBCDataset(args.data_root)
    print("Total samples:", len(dataset))

    n_total = len(dataset)
    n_val = int(args.val_frac * n_total)
    n_train = n_total - n_val

    train_ds, val_ds = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    print(f"Train samples: {n_train}, Val samples: {n_val}")
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    # ---------------- Model / optimizer ----------------
    input_dim = 48 + 3
    act_dim = 12

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    model = SpotBCNet(input_dim=input_dim, act_dim=act_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    criterion = nn.MSELoss()

    # ---------------- Training loop (with history) ----------------
    num_epochs = args.epochs
    train_losses = []
    val_losses = []

    for epoch in range(1, num_epochs + 1):
        train_loss = run_epoch(model, train_loader, optimizer, criterion, device, train=True)
        val_loss = run_epoch(model, val_loader, optimizer, criterion, device, train=False)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        print(f"Epoch {epoch:02d}  train_loss={train_loss:.6f}  val_loss={val_loss:.6f}")

    # ---------------- Export TorchScript policy ----------------
    model.eval()
    example_input = torch.zeros(1, input_dim, device=device)
    traced = torch.jit.trace(model, example_input)
    out_path = Path(args.output)
    traced.save(out_path)
    print("Saved TorchScript BC policy to:", out_path)

    # ---------------- Offline metrics (MSE / MAE) ----------------
    if len(val_loader) > 0:
        x_batch, y_batch = next(iter(val_loader))   # (B, 51), (B, 12)
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        with torch.inference_mode():
            pred_batch = model(x_batch)

        mse = torch.mean((pred_batch - y_batch) ** 2).item()
        mae = torch.mean(torch.abs(pred_batch - y_batch)).item()

        y_min = y_batch.min().item()
        y_max = y_batch.max().item()

        print(f"Val MSE: {mse:.6f}")
        print(f"Val MAE: {mae:.6f}")
        print(f"Action range approx: {y_min:.4f} to {y_max:.4f}")
    else:
        print("No validation batches available for offline metrics.")

    # ---------------- Save training curves (PNG + NPZ) ----------------
    epochs = np.arange(1, num_epochs + 1, dtype=np.int32)
    train_losses_np = np.array(train_losses, dtype=np.float32)
    val_losses_np = np.array(val_losses, dtype=np.float32)

    # Figure filename next to the policy
    curves_png = out_path.with_name(out_path.stem + "_training_curves.png")
    curves_npz = out_path.with_name(out_path.stem + "_training_curves.npz")

    plt.figure(figsize=(7, 5))
    plt.plot(epochs, train_losses_np, label="Train loss")
    plt.plot(epochs, val_losses_np, label="Val loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE loss")
    plt.title("Spot BC Training / Validation Loss")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(curves_png, dpi=150)
    plt.close()

    # save numeric data
    np.savez(curves_npz, epochs=epochs,
             train_loss=train_losses_np,
             val_loss=val_losses_np)

    print(f"Saved training curves figure to: {curves_png}")
    print(f"Saved training curves data to:   {curves_npz}")


if __name__ == "__main__":
    main()

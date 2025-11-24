#================================================================================================================================
# diffusion_policy_trainning.py
#================================================================================================================================

#================================================================================================================================
# ---------------- Preparing Spot BC Dataset For diffusion model  ----------------
#================================================================================================================================
import numpy as np
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader, random_split

class SpotBCDataset(Dataset):
    def __init__(self, root_dir):
        self.root = Path(root_dir)
        self.files = sorted(f for f in self.root.glob("ep_*.npz"))
        self.obs_list = []
        self.goal_list = []
        self.act_list = []

        for f in self.files:
            d = np.load(f)
            obs  = d["obs"]   # (T, 48)
            goal = d["goal"]  # (T, 3)
            act  = d["act"]   # (T, 12)

            self.obs_list.append(obs.astype(np.float32))
            self.goal_list.append(goal.astype(np.float32))
            self.act_list.append(act.astype(np.float32))

        self.obs  = np.concatenate(self.obs_list,  axis=0)  # (N, 48)
        self.goal = np.concatenate(self.goal_list, axis=0)  # (N, 3)
        self.act  = np.concatenate(self.act_list,  axis=0)  # (N, 12)

        self.cond = np.concatenate([self.obs, self.goal], axis=1)  # (N, 51)

    def __len__(self):
        return self.cond.shape[0]

    def __getitem__(self, idx):
        cond = self.cond[idx]   # (51,)  = [obs, goal]
        act  = self.act[idx]    # (12,)
        return (
            torch.from_numpy(cond),
            torch.from_numpy(act),
        )

# Helpers for diffusion process
import torch
from torch import nn
import math

#================================================================================================================================
# ---------------- Diffusion schedule helpers ----------------
#================================================================================================================================
def make_beta_schedule(T, beta_start=1e-4, beta_end=2e-2, device="cpu"):
    """Linear schedule of betas: shape (T,)."""
    betas = torch.linspace(beta_start, beta_end, T, dtype=torch.float32, device=device)
    return betas

def compute_diffusion_coeffs(betas):
    """Precompute all alpha / alpha_bar etc. from betas."""
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)                 # alpha_bar_t
    alphas_cumprod_prev = torch.cat(
        [torch.ones(1, device=betas.device), alphas_cumprod[:-1]], dim=0
    )

    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

    posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
    posterior_variance = torch.clamp(posterior_variance, min=1e-20)

    return {
        "betas": betas,
        "alphas": alphas,
        "alphas_cumprod": alphas_cumprod,
        "alphas_cumprod_prev": alphas_cumprod_prev,
        "sqrt_alphas_cumprod": sqrt_alphas_cumprod,
        "sqrt_one_minus_alphas_cumprod": sqrt_one_minus_alphas_cumprod,
        "posterior_variance": posterior_variance,
    }

def extract_coeff(a, t, x_shape):
    """
    a: (T,) tensor of coefficients
    t: (B,) int64 tensor of timestep indices
    x_shape: target shape (B, act_dim)
    returns: (B, 1) or (B, 1,...1) shaped coeffs broadcastable to x_shape
    """
    B = t.shape[0]
    out = a.gather(0, t)        # (B,)
    while len(out.shape) < len(x_shape):
        out = out.unsqueeze(-1)
    return out

#================================================================================================================================
# ---------------- Time Embedding and Policy MLP ----------------
#================================================================================================================================
class TimeEmbedding(nn.Module):
    """Simple sinusoidal time embedding."""
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        t: (B,) integer timesteps in [0, T-1]
        returns: (B, dim)
        """
        half_dim = self.dim // 2
        freqs = torch.exp(
            torch.linspace(
                math.log(1.0),
                math.log(1000.0),
                half_dim,
                device=t.device,
            ) * -1.0
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)   # (B, half_dim)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb

class SpotDiffusionPolicy(nn.Module):
    """
    Diffusion model over 12D actions, conditioned on 51D [obs, goal].
    - forward(x_t, t, cond): predicts noise eps.
    - sample(cond): runs reverse diffusion to sample an action.
    """
    def __init__(
        self,
        cond_dim: int = 48 + 3,
        act_dim: int = 12,
        n_diffusion_steps: int = 32,
        hidden_dim: int = 256,
        time_embed_dim: int = 64,
        device: str = "gpu",
    ):
        super().__init__()
        self.cond_dim = cond_dim
        self.act_dim = act_dim
        self.n_diffusion_steps = n_diffusion_steps

        betas = make_beta_schedule(n_diffusion_steps, device=device)
        coeffs = compute_diffusion_coeffs(betas)
        for name, val in coeffs.items():
            self.register_buffer(name, val)

        self.time_embed = TimeEmbedding(time_embed_dim)

        in_dim = act_dim + cond_dim + time_embed_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, act_dim),
        )

    def forward(self, x_t, t, cond):
        """
        x_t : (B, act_dim)   noisy actions   [or any (B, ..., act_dim)]
        t   : (B,) or (B,1)  integer steps
        cond: (B, cond_dim)  [or any (B, ..., cond_dim)]
        """
        # flatten to (B, D)
        if x_t.dim() == 1:
            x_t = x_t.unsqueeze(0)
        else:
            x_t = x_t.reshape(x_t.size(0), -1)

        if cond.dim() == 1:
            cond = cond.unsqueeze(0)
        else:
            cond = cond.reshape(cond.size(0), -1)

        if t.dim() == 0:
            t = t.unsqueeze(0)
        elif t.dim() > 1:
            t = t.view(-1)

        t_emb = self.time_embed(t)  # (B, time_embed_dim)
        if t_emb.dim() > 2:
            t_emb = t_emb.reshape(t_emb.size(0), -1)

        assert x_t.dim() == cond.dim() == t_emb.dim() == 2, \
            f"Bad dims in forward: x_t={x_t.shape}, cond={cond.shape}, t_emb={t_emb.shape}, t={t.shape}"

        h = torch.cat([x_t, cond, t_emb], dim=-1)
        return self.net(h)

    @torch.no_grad()
    def sample(self, cond, n_steps: int | None = None):
        """
        Generate an action sample given cond.
        cond: (B, cond_dim) or (B, ..., cond_dim)
        returns: (B, act_dim)
        """
        if cond.dim() == 1:
            cond = cond.unsqueeze(0)
        else:
            cond = cond.reshape(cond.size(0), -1)

        if n_steps is None:
            n_steps = self.n_diffusion_steps

        B = cond.shape[0]
        device = cond.device

        x_t = torch.randn(B, self.act_dim, device=device)

        for i in reversed(range(n_steps)):
            t = torch.full((B,), i, device=device, dtype=torch.long)

            beta_t         = extract_coeff(self.betas,               t, x_t.shape)
            alpha_t        = extract_coeff(self.alphas,              t, x_t.shape)
            alpha_bar_t    = extract_coeff(self.alphas_cumprod,      t, x_t.shape)
            alpha_bar_prev = extract_coeff(self.alphas_cumprod_prev, t, x_t.shape)

            eps_pred = self.forward(x_t, t, cond)

            coef1 = 1.0 / torch.sqrt(alpha_t)
            coef2 = (1.0 - alpha_t) / torch.sqrt(1.0 - alpha_bar_t)
            mu = coef1 * (x_t - coef2 * eps_pred)

            if i > 0:
                var = extract_coeff(self.posterior_variance, t, x_t.shape)
                std = torch.sqrt(var)
                z = torch.randn_like(x_t)
                x_t = mu + std * z
            else:
                x_t = mu

        return x_t

#================================================================================================================================
# ---------------- Training Script ----------------
#================================================================================================================================
if __name__ == "__main__":
    import matplotlib.pyplot as plt  # for saving curves

    # -------------------- Data --------------------
    root = "datasets/spot_bc_v1"
    dataset = SpotBCDataset(root)
    print("Total samples:", len(dataset))

    n_total = len(dataset)
    n_val   = int(0.1 * n_total)
    n_train = n_total - n_val

    train_ds, val_ds = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=256, shuffle=False)

    # -------------------- Model --------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cond_dim = 48 + 3
    act_dim  = 12
    n_diffusion_steps = 32

    model = SpotDiffusionPolicy(
        cond_dim=cond_dim,
        act_dim=act_dim,
        n_diffusion_steps=n_diffusion_steps,
        device=device.type,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    mse_loss  = nn.MSELoss()

    def run_epoch(loader, train=True):
        if train:
            model.train()
        else:
            model.eval()

        total_loss = 0.0
        n_samples = 0

        with torch.set_grad_enabled(train):
            for cond, act in loader:
                cond = cond.to(device)
                act  = act.to(device)

                cond = cond.view(cond.size(0), -1)   # (B, 51)
                act  = act.view(act.size(0),  -1)    # (B, 12)

                B = act.shape[0]

                t = torch.randint(
                    low=0,
                    high=n_diffusion_steps,
                    size=(B,),
                    device=device,
                    dtype=torch.long,
                )

                eps = torch.randn_like(act)

                alpha_bar_t = extract_coeff(model.alphas_cumprod, t, act.shape)
                sqrt_alpha_bar_t = torch.sqrt(alpha_bar_t)
                sqrt_one_minus_alpha_bar_t = torch.sqrt(1.0 - alpha_bar_t)

                x_t = sqrt_alpha_bar_t * act + sqrt_one_minus_alpha_bar_t * eps

                eps_pred = model(x_t, t, cond)

                loss = mse_loss(eps_pred, eps)

                if train:
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                bs = cond.size(0)
                total_loss += loss.item() * bs
                n_samples  += bs

        return total_loss / max(n_samples, 1)

    # -------------------- Train --------------------
    num_epochs     = 50
    train_losses   = []
    val_losses     = []

    for epoch in range(1, num_epochs + 1):
        train_loss = run_epoch(train_loader, train=True)
        val_loss   = run_epoch(val_loader,   train=False)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        print(f"[Epoch {epoch:02d}]  train_loss={train_loss:.6f}  val_loss={val_loss:.6f}")

    # Save curves to npz so we can inspect in Jupyter
    np.savez(
        "spot_diffuse_train_curves.npz",
        train_losses=np.array(train_losses, dtype=np.float32),
        val_losses=np.array(val_losses, dtype=np.float32),
    )
    print("Saved training curves to spot_diffuse_train_curves.npz")

    # Also save a PNG loss curve (for quick visual check)
    epochs = np.arange(1, num_epochs + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, label="Train loss")
    plt.plot(epochs, val_losses,   label="Val loss")
    plt.xlabel("Epoch")
    plt.ylabel("Diffusion noise MSE loss")
    plt.title("Spot Diffusion Policy Training & Validation Loss")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("spot_diffuse_train_curves.png", dpi=200)
    plt.close()
    print("Saved training curve plot to spot_diffuse_train_curves.png")

    # -------------------- Save checkpoint --------------------
    ckpt_path = "spot_diffuse_policy.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "cond_dim": cond_dim,
            "act_dim": act_dim,
            "n_diffusion_steps": n_diffusion_steps,
        },
        ckpt_path,
    )
    print("Saved diffusion policy checkpoint to:", ckpt_path)

    # -------------------- Offline metrics (MSE / MAE) --------------------
    model.eval()
    with torch.no_grad():
        cond_batch, act_batch = next(iter(val_loader))
        cond_batch = cond_batch.to(device)
        act_batch  = act_batch.to(device)

        act_batch = act_batch.view(act_batch.size(0), -1)  # (B, 12)
        pred_actions = model.sample(cond_batch)            # (B, 12)

        mse = torch.mean((pred_actions - act_batch) ** 2).item()
        mae = torch.mean(torch.abs(pred_actions - act_batch)).item()
        y_min = act_batch.min().item()
        y_max = act_batch.max().item()

        print(f"[Val] Diffusion policy MSE (sample vs GT): {mse:.6f}")
        print(f"[Val] Diffusion policy MAE (sample vs GT): {mae:.6f}")
        print(f"[Val] Action range approx: {y_min:.4f} to {y_max:.4f}")

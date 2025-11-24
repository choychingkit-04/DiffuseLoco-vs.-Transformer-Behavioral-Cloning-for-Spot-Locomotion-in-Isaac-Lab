from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch
import gymnasium as gym

from isaaclab.app import AppLauncher
import importlib
import math
from torch import nn

# =====================================================================
# Small helpers
# =====================================================================

def extract_obs(obs):
    """Get the 'policy' observation from IsaacLab env output."""
    if isinstance(obs, dict):
        if "policy" in obs:
            obs = obs["policy"]
        else:
            obs = next(iter(obs.values()))
    return obs


def to_np(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def done_flag(x):
    x_np = to_np(x)
    return bool(x_np) if x_np.ndim == 0 else bool(x_np[0])


def to_torch_action(env, a_np):
    """Convert numpy action to torch tensor on the env's device."""
    a_np = np.asarray(a_np, np.float32)
    if a_np.ndim == 1 and getattr(env.unwrapped, "num_envs", 1) == 1:
        a_np = a_np[None, :]
    dev = getattr(env.unwrapped, "device", "cuda:0")
    return torch.from_numpy(a_np).to(dev)


class RunningStats:
    def __init__(self):
        self.values = []

    def add(self, v):
        self.values.append(float(v))

    @property
    def mean(self):
        return float(np.mean(self.values)) if self.values else float("nan")

    @property
    def std(self):
        return float(np.std(self.values)) if self.values else float("nan")


# =====================================================================
# Diffusion helpers (must match training)
# =====================================================================

def make_beta_schedule(T, beta_start=1e-4, beta_end=2e-2, device="cpu"):
    betas = torch.linspace(beta_start, beta_end, T, dtype=torch.float32, device=device)
    return betas


def compute_diffusion_coeffs(betas):
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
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
    a: (T,)
    t: (B,)
    x_shape: shape of x_t (e.g. (B, act_dim))
    Returns broadcastable coeffs.
    """
    out = a.gather(0, t)  # (B,)
    while len(out.shape) < len(x_shape):
        out = out.unsqueeze(-1)
    return out


class TimeEmbedding(nn.Module):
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
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)  # (B, half_dim)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb


class SpotDiffusionPolicy(nn.Module):
    """
    Diffusion model over 12D actions, conditioned on 51D [obs, goal].
    Same as training, but we also define sample() here.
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
        x_t : (B, act_dim)
        t   : (B,)
        cond: (B, cond_dim)
        """
        # Force to (B, D)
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

        t_emb = self.time_embed(t)
        if t_emb.dim() > 2:
            t_emb = t_emb.reshape(t_emb.size(0), -1)

        assert x_t.dim() == cond.dim() == t_emb.dim() == 2, \
            f"Bad dims: x_t={x_t.shape}, cond={cond.shape}, t_emb={t_emb.shape}, t={t.shape}"

        h = torch.cat([x_t, cond, t_emb], dim=-1)
        return self.net(h)

    @torch.no_grad()
    def sample(self, cond, n_steps: int | None = None):
        """
        cond: (B, cond_dim) or (cond_dim,)
        returns: (B, act_dim)
        """
        if n_steps is None:
            n_steps = self.n_diffusion_steps

        if cond.dim() == 1:
            cond = cond.unsqueeze(0)
        else:
            cond = cond.view(cond.size(0), -1)

        B = cond.size(0)
        device = cond.device

        x_t = torch.randn(B, self.act_dim, device=device)

        for i in reversed(range(n_steps)):
            t = torch.full((B,), i, device=device, dtype=torch.long)

            beta_t = extract_coeff(self.betas, t, x_t.shape)
            alpha_t = extract_coeff(self.alphas, t, x_t.shape)
            alpha_bar_t = extract_coeff(self.alphas_cumprod, t, x_t.shape)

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


# =====================================================================
# Main eval
# =====================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate diffusion policy on fixed Spot velocity commands."
    )
    parser.add_argument("--env_id", default="Isaac-Velocity-Flat-Spot-v0")
    parser.add_argument("--ckpt",   default="spot_diffuse_policy.pt")

    parser.add_argument("--len_s",  type=float, default=8.0,
                        help="Episode length in seconds.")
    parser.add_argument("--episodes_per_cmd", type=int, default=5,
                        help="Number of episodes to run per velocity command.")

    parser.add_argument("--video", action="store_true")
    parser.add_argument("--video_dir", default="videos/diffuse_spot")
    parser.add_argument("--headless", action="store_true")

    args = parser.parse_args()

    # ---------- IsaacLab app ----------
    app_launcher = AppLauncher(
        headless=args.headless,
        enable_cameras=args.video,
        device="cuda:0",
    )
    simulation_app = app_launcher.app

    # ---------- Env config ----------
    try:
        import isaaclab_tasks  # noqa: F401
    except ImportError:
        importlib.import_module("omni.isaac.lab_tasks")

    from isaaclab_tasks.utils import parse_env_cfg

    cfg = parse_env_cfg(args.env_id, device="cuda:0", num_envs=1)

    # Single env + no spacing
    if hasattr(cfg.scene, "num_envs"):
        cfg.scene.num_envs = 1
    if hasattr(cfg.scene, "env_spacing"):
        cfg.scene.env_spacing = 0.0

    # Spawn spot near origin if possible
    spot_cfg = getattr(cfg.scene, "robot", None)
    if spot_cfg is not None and hasattr(spot_cfg, "init_state"):
        print("Robot init_state.pos before:", spot_cfg.init_state.pos)
        spot_cfg.init_state.pos = (0.0, 0.0, 0.6)
        spot_cfg.init_state.rot = (0.0, 0.0, 0.0, 1.0)
        print("Robot init_state.pos after: ", spot_cfg.init_state.pos)

    # Viewer camera
    if hasattr(cfg, "viewer"):
        cfg.viewer.eye = (-34.25, -74.9, 1.5)
        cfg.viewer.lookat = (-29.8, -84.5, -0.5)

    # Time step and episode length
    step_dt = float(cfg.sim.dt) * int(cfg.decimation)
    steps_per_ep = int(round(args.len_s / step_dt))
    print(f"[INFO] step_dt={step_dt:.4f}, steps_per_ep={steps_per_ep}, len_s={args.len_s}")

    # ---------- Make env ----------
    render_mode = "rgb_array" if args.video else None
    env = gym.make(args.env_id, cfg=cfg, render_mode=render_mode)

    # --------- Video wrapper: one long video for all cmds × episodes ---------
    if args.video:
        os.makedirs(args.video_dir, exist_ok=True)
        num_cmds = 4
        total_steps = steps_per_ep * num_cmds * args.episodes_per_cmd

        video_kwargs = {
            "video_folder": args.video_dir,
            "step_trigger": lambda step: step == 0,  # start at very first step
            "video_length": total_steps,
            "disable_logger": True,
        }
        print("[INFO] Recording video with:")
        for k, v in video_kwargs.items():
            print(f"   {k}: {v}")
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # ---------- Load diffusion policy ----------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.ckpt, map_location=device)
    cond_dim = ckpt.get("cond_dim", 48 + 3)
    act_dim  = ckpt.get("act_dim", 12)
    n_steps  = ckpt.get("n_diffusion_steps", 32)

    model = SpotDiffusionPolicy(
        cond_dim=cond_dim,
        act_dim=act_dim,
        n_diffusion_steps=n_steps,
        device=device.type,
    ).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    print(f"[INFO] Loaded diffusion policy from: {args.ckpt}")
    print(f"[INFO] cond_dim={cond_dim}, act_dim={act_dim}, n_diffusion_steps={n_steps}")

    # ---------- Fixed command set (match teacher) ----------
    commands = np.array(
        [
            [0.3, 0.0,  0.0],   # slow forward
            [0.5, 0.0,  0.0],   # faster forward
            [0.3, 0.0,  0.3],   # forward + left yaw
            [0.3, 0.0, -0.3],   # forward + right yaw
        ],
        dtype=np.float32,
    )

    results = []

    # ---------- Single-episode rollout ----------
    def run_one_episode(goal_cmd: np.ndarray):
        """
        Run one episode under fixed [vx, vy, yaw] goal_cmd.
        Returns same metrics dict as teacher:
            'steps', 'lin_mae', 'lin_rmse', 'yaw_mae', 'yaw_rmse'
        """
        obs, _ = env.reset()
        lin_errs = []
        yaw_errs = []
        n_steps_local = 0

        for _ in range(steps_per_ep):
            obs_ex = extract_obs(obs)
            obs_np = to_np(obs_ex)
            if obs_np.ndim > 1:
                obs_np = obs_np[0]

            # Layout: [0:3] base_lin_vel, [3:6] base_ang_vel, [6:9] proj_gravity,
            # [9:12] velocity_commands, ...
            base_lin = obs_np[0:3]
            base_ang = obs_np[3:6]

            v_cmd = goal_cmd[:2]
            yaw_cmd = goal_cmd[2]

            v_act = base_lin[:2]
            yaw_act = base_ang[2]

            lin_err = np.linalg.norm(v_act - v_cmd)
            yaw_err = abs(yaw_act - yaw_cmd)

            lin_errs.append(lin_err)
            yaw_errs.append(yaw_err)
            n_steps_local += 1

            # Build cond = [obs, goal_cmd]
            cond_np = np.concatenate([obs_np, goal_cmd], axis=-1).astype(np.float32)
            cond_t = torch.from_numpy(cond_np).unsqueeze(0).to(device)  # (1, 51)

            with torch.inference_mode():
                act_t = model.sample(cond_t)   # (1, 12)
            act_np = act_t.cpu().numpy()[0]

            # Step env
            obs, rew, term, trunc, info = env.step(to_torch_action(env, act_np))

            if done_flag(term) or done_flag(trunc):
                break

        lin_errs_arr = np.asarray(lin_errs, dtype=np.float32)
        yaw_errs_arr = np.asarray(yaw_errs, dtype=np.float32)

        lin_mae = float(np.mean(lin_errs_arr)) if len(lin_errs_arr) > 0 else float("nan")
        lin_rmse = float(np.sqrt(np.mean(lin_errs_arr ** 2))) if len(lin_errs_arr) > 0 else float("nan")
        yaw_mae = float(np.mean(yaw_errs_arr)) if len(yaw_errs_arr) > 0 else float("nan")
        yaw_rmse = float(np.sqrt(np.mean(yaw_errs_arr ** 2))) if len(yaw_errs_arr) > 0 else float("nan")

        return {
            "steps": n_steps_local,
            "lin_mae": lin_mae,
            "lin_rmse": lin_rmse,
            "yaw_mae": yaw_mae,
            "yaw_rmse": yaw_rmse,
        }

    # ---------- Evaluation loop ----------
    print("\n[INFO] Starting diffusion policy evaluation on fixed commands...")

    for cmd_idx, cmd in enumerate(commands):
        print(f"\n=== Command {cmd_idx} : vx={cmd[0]:.3f}, vy={cmd[1]:.3f}, yaw={cmd[2]:.3f} ===")

        steps_stats = RunningStats()
        lin_mae_stats = RunningStats()
        lin_rmse_stats = RunningStats()
        yaw_mae_stats = RunningStats()
        yaw_rmse_stats = RunningStats()

        for rep in range(args.episodes_per_cmd):
            if not simulation_app.is_running():
                print("[WARN] Simulation app stopped running; aborting eval.")
                break

            t0 = time.time()
            metrics = run_one_episode(cmd)

            steps_stats.add(metrics["steps"])
            lin_mae_stats.add(metrics["lin_mae"])
            lin_rmse_stats.add(metrics["lin_rmse"])
            yaw_mae_stats.add(metrics["yaw_mae"])
            yaw_rmse_stats.add(metrics["yaw_rmse"])

            print(
                f"  [rep {rep+1}/{args.episodes_per_cmd}] "
                f"steps={metrics['steps']:3d}  "
                f"lin_MAE={metrics['lin_mae']:.4f}  lin_RMSE={metrics['lin_rmse']:.4f}  "
                f"yaw_MAE={metrics['yaw_mae']:.4f}  yaw_RMSE={metrics['yaw_rmse']:.4f}  "
                f"wall={time.time()-t0:.2f}s"
            )

        results.append(
            {
                "cmd": cmd.copy(),
                "steps_mean": steps_stats.mean,
                "lin_mae_mean": lin_mae_stats.mean,
                "lin_rmse_mean": lin_rmse_stats.mean,
                "yaw_mae_mean": yaw_mae_stats.mean,
                "yaw_rmse_mean": yaw_rmse_stats.mean,
            }
        )

    # ---------- Summary (teacher-style) ----------
    print("\n========== Diffusion Policy Fixed-Command Evaluation ==========")
    print("cmd_idx |      cmd (vx, vy, yaw)      | steps_mean | lin_MAE | lin_RMSE | yaw_MAE | yaw_RMSE")
    print("--------+-----------------------------+------------+---------+----------+---------+---------")
    for i, r in enumerate(results):
        vx, vy, yaw = r["cmd"]
        print(
            f"{i:7d} | "
            f"[{vx:+.3f}, {vy:+.3f}, {yaw:+.3f}] | "
            f"{r['steps_mean']:10.2f} | "
            f"{r['lin_mae_mean']:.4f} | {r['lin_rmse_mean']:.4f} | "
            f"{r['yaw_mae_mean']:.4f} | {r['yaw_rmse_mean']:.4f}"
        )
    print("=============================================================")

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import os
import time
from collections.abc import Mapping

import numpy as np
import torch
import gymnasium as gym

from isaaclab.app import AppLauncher
import importlib


# ----------------- Small helpers -----------------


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
    # If single env and flat action, add batch dim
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


# ----------------- Main -----------------


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env_id",       default="Isaac-Velocity-Flat-Spot-v0")
    parser.add_argument("--policy_path",  default="spot_bc_policy.pt")

    # episodes per command
    parser.add_argument("--episodes",     type=int,   default=5)
    parser.add_argument("--len_s",        type=float, default=8.0)
    parser.add_argument("--seed",         type=int,   default=42)

    parser.add_argument("--video",        action="store_true")
    parser.add_argument("--video_length", type=int, default=None)   # if None, use all episodes
    parser.add_argument("--video_dir",    default="videos/bc_spot")
    parser.add_argument("--headless",     action="store_true")

    args = parser.parse_args()

    # ---------- IsaacLab app ----------
    app_launcher = AppLauncher(
        headless=args.headless,
        enable_cameras=args.video,   # must be True to record video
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

    # Single env and no spacing between envs
    if hasattr(cfg.scene, "num_envs"):
        cfg.scene.num_envs = 1
    if hasattr(cfg.scene, "env_spacing"):
        cfg.scene.env_spacing = 0.0

    # Force Spot spawn near world origin (env origin) if this API is available
    spot_cfg = getattr(cfg.scene, "robot", None)
    if spot_cfg is not None and hasattr(spot_cfg, "init_state"):
        print("Robot init_state.pos before:", spot_cfg.init_state.pos)
        spot_cfg.init_state.pos = (0.0, 0.0, 0.6)
        spot_cfg.init_state.rot = (0.0, 0.0, 0.0, 1.0)
        print("Robot init_state.pos after: ", spot_cfg.init_state.pos)

    # Viewer camera (Omniverse viewport – not the RecordVideo camera)
    if hasattr(cfg, "viewer"):
        cfg.viewer.eye = (-34.25, -74.9, 1.5)
        cfg.viewer.lookat = (-29.8, -84.5, -0.5)

    # Sim timestep and episode length in steps
    step_dt = float(cfg.sim.dt) * int(cfg.decimation)
    steps_per_ep = int(round(args.len_s / step_dt))
    print(f"[INFO] step_dt={step_dt:.4f}, steps_per_ep={steps_per_ep}")

    # ---------- Fixed command set ----------
    # Same 4 commands as the teacher eval script:
    commands = [
        np.array([0.3, 0.0,  0.0],  np.float32),   # slow forward
        np.array([0.5, 0.0,  0.0],  np.float32),   # faster forward
        np.array([0.3, 0.0,  0.3],  np.float32),   # forward + left yaw
        np.array([0.3, 0.0, -0.3],  np.float32),   # forward + right yaw
    ]

    num_commands = len(commands)
    total_episodes = num_commands * args.episodes
    # Max total steps if every episode runs full length
    total_steps_est = steps_per_ep * total_episodes

    # ---------- Make env ----------
    render_mode = "rgb_array" if args.video else None
    env = gym.make(args.env_id, cfg=cfg, render_mode=render_mode)

    # Wrap with RecordVideo if requested
    if args.video:
        os.makedirs(args.video_dir, exist_ok=True)

        # If user didn't specify, record enough frames to cover *all* episodes.
        if args.video_length is None:
            video_length = total_steps_est
        else:
            video_length = args.video_length

        video_kwargs = {
            "video_folder":   args.video_dir,
            # Start recording at the very first step and keep going
            "step_trigger":   lambda step: step == 0,
            "video_length":   video_length,   # max number of frames
            "disable_logger": True,
        }
        print("[INFO] Recording video with:")
        for k, v in video_kwargs.items():
            print(f"   {k}: {v}")
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # ---------- Load BC TorchScript policy ----------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = torch.jit.load(args.policy_path, map_location=device)
    policy.eval()
    print(f"[INFO] Loaded BC TorchScript from: {args.policy_path}")

    results = []  # will store metrics per command

    # ---------- Single-episode rollout (mirrors teacher script) ----------
    def run_one_episode(goal: np.ndarray):
        """
        Run a single episode under fixed [vx, vy, yaw] command `goal`.

        Returns:
            dict with keys:
                'steps', 'lin_mae', 'lin_rmse', 'yaw_mae', 'yaw_rmse'
        """
        obs, _ = env.reset()
        lin_errs = []
        yaw_errs = []
        n_steps = 0

        for _ in range(steps_per_ep):
            obs_ex = extract_obs(obs)
            obs_np = to_np(obs_ex)
            if obs_np.ndim > 1:
                obs_np = obs_np[0]

            # Spot velocity layout from obs:
            # [0:3] base_lin_vel, [3:6] base_ang_vel, [6:9] projected_gravity,
            # [9:12] velocity_commands, ...
            base_lin = obs_np[0:3]
            base_ang = obs_np[3:6]

            v_cmd = goal[:2]
            yaw_cmd = goal[2]

            v_act = base_lin[:2]       # actual XY velocity
            yaw_act = base_ang[2]      # actual yaw rate

            lin_err = np.linalg.norm(v_act - v_cmd)
            yaw_err = abs(yaw_act - yaw_cmd)

            lin_errs.append(lin_err)
            yaw_errs.append(yaw_err)
            n_steps += 1

            # concat [obs, goal] to match BC training input
            obs_goal = np.concatenate([obs_np, goal], axis=-1).astype(np.float32)
            obs_goal_t = torch.from_numpy(obs_goal).unsqueeze(0).to(device)

            with torch.inference_mode():
                act_t = policy(obs_goal_t)
            act_np = act_t.cpu().numpy()[0]

            # step environment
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
            "steps": n_steps,
            "lin_mae": lin_mae,
            "lin_rmse": lin_rmse,
            "yaw_mae": yaw_mae,
            "yaw_rmse": yaw_rmse,
        }

    # ---------- Evaluation loop (same style as teacher) ----------
    print("\n[INFO] Starting BC policy evaluation on fixed commands...")

    for cmd_idx, goal in enumerate(commands):
        print(f"\n=== Command {cmd_idx} : vx={goal[0]:.3f}, vy={goal[1]:.3f}, yaw={goal[2]:.3f} ===")

        steps_stats = RunningStats()
        lin_mae_stats = RunningStats()
        lin_rmse_stats = RunningStats()
        yaw_mae_stats = RunningStats()
        yaw_rmse_stats = RunningStats()

        for rep in range(args.episodes):
            t0 = time.time()
            metrics = run_one_episode(goal)

            steps_stats.add(metrics["steps"])
            lin_mae_stats.add(metrics["lin_mae"])
            lin_rmse_stats.add(metrics["lin_rmse"])
            yaw_mae_stats.add(metrics["yaw_mae"])
            yaw_rmse_stats.add(metrics["yaw_rmse"])

            print(
                f"  [rep {rep+1}/{args.episodes}] "
                f"steps={metrics['steps']:3d}  "
                f"lin_MAE={metrics['lin_mae']:.4f}  lin_RMSE={metrics['lin_rmse']:.4f}  "
                f"yaw_MAE={metrics['yaw_mae']:.4f}  yaw_RMSE={metrics['yaw_rmse']:.4f}  "
                f"wall={time.time()-t0:.2f}s"
            )

        results.append(
            {
                "cmd": goal.copy(),
                "steps_mean": steps_stats.mean,
                "lin_mae_mean": lin_mae_stats.mean,
                "lin_rmse_mean": lin_rmse_stats.mean,
                "yaw_mae_mean": yaw_mae_stats.mean,
                "yaw_rmse_mean": yaw_rmse_stats.mean,
            }
        )

    # ---------- Print summary (identical style to teacher script) ----------
    print("\n========== BC Policy Fixed-Command Evaluation ==========")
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
    print("✅ Finished BC rollout + teacher-style metrics.")

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()

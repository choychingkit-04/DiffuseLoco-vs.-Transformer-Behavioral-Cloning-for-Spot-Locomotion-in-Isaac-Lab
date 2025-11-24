from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Mapping  # for get_policy_obs

import numpy as np
import torch

from isaaclab.app import AppLauncher
import cli_args  # pure Python, safe here

# -----------------------------------------------------------------------------#
# Optional TensorDict type import (for isinstance checks)
# -----------------------------------------------------------------------------#
try:
    from tensordict import TensorDictBase
except Exception:
    class TensorDictBase:  # fallback stub if not available
        pass


def get_policy_obs(obs):
    """Extract the 'policy' observation tensor from whatever the env returns.

    Handles:
    - TensorDict (TorchRL / IsaacLab)
    - dict-like (mapping) objects
    - raw torch.Tensor (already flattened)
    """
    # TensorDict case
    if isinstance(obs, TensorDictBase):
        if "policy" in obs.keys():
            return obs["policy"]
        # fallback: take the first value
        return next(iter(obs.values()))

    # Plain dict / mapping
    if isinstance(obs, Mapping):
        if "policy" in obs:
            return obs["policy"]
        return next(iter(obs.values()))

    # Already a tensor
    return obs


# -----------------------------------------------------------------------------#
# 1) CLI + AppLauncher (NO heavy Isaac imports yet)
# -----------------------------------------------------------------------------#
parser = argparse.ArgumentParser(description="Evaluate a trained RSL-RL teacher on fixed commands.")

parser.add_argument("--video", action="store_true", default=False, help="Record videos during evaluation.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment.")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")

# Evaluation-specific options
parser.add_argument(
    "--len_s",
    type=float,
    default=8.0,
    help="Rollout horizon per episode in seconds (used to compute steps_per_ep).",
)
parser.add_argument(
    "--num_cmd_repeats",
    type=int,
    default=5,
    help="How many episodes to run for each fixed command.",
)

# Append RSL-RL + AppLauncher args
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)

# Parse args
args_cli, hydra_args = parser.parse_known_args()

# Always enable cameras if recording video
if args_cli.video:
    args_cli.enable_cameras = True

# Clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# Instantiate the Omniverse / Isaac app BEFORE any isaaclab.envs / isaaclab_rl imports
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# -----------------------------------------------------------------------------#
# 2) Heavy imports (safe now that SimulationApp exists)
# -----------------------------------------------------------------------------#
import gymnasium as gym  # noqa: E402

from isaaclab.envs import (  # noqa: E402
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.assets import retrieve_file_path  # noqa: E402
from isaaclab.utils.dict import print_dict  # noqa: E402
from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import get_checkpoint_path  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

from rsl_rl.runners import DistillationRunner, OnPolicyRunner  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper  # noqa: E402


# -----------------------------------------------------------------------------#
# Helper: simple running stats
# -----------------------------------------------------------------------------#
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


# -----------------------------------------------------------------------------#
# Main Hydra entry point
# -----------------------------------------------------------------------------#
@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg,
         agent_cfg: RslRlBaseRunnerCfg):
    """Evaluate the trained RSL-RL teacher on several fixed velocity commands."""

    # Task names for checkpoint lookup
    task_name = args_cli.task.split(":")[-1]
    train_task_name = task_name.replace("-Play", "")

    # Override configs with non-hydra CLI args
    agent_cfg: RslRlBaseRunnerCfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    if args_cli.num_envs is not None and hasattr(env_cfg, "scene") and hasattr(env_cfg.scene, "num_envs"):
        env_cfg.scene.num_envs = args_cli.num_envs

    # Seed + device
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # Force single env at origin (simple eval setup)
    if hasattr(env_cfg, "scene"):
        if hasattr(env_cfg.scene, "num_envs"):
            env_cfg.scene.num_envs = 1
        if hasattr(env_cfg.scene, "env_spacing"):
            env_cfg.scene.env_spacing = 0.0

    # --- CAMERA POSE OVERRIDE ---
    if hasattr(env_cfg, "viewer"):
        env_cfg.viewer.eye = (-34.25, -74.9, 1.5)
        env_cfg.viewer.lookat = (-29.8, -84.5, -0.5)

    # Logging / checkpoint paths
    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    print(f"[INFO] Loading experiment from directory: {log_root_path}")

    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", train_task_name)
        if not resume_path:
            print("[INFO] No pre-trained checkpoint is available for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)
    env_cfg.log_dir = log_dir

    # Create env
    render_mode = "rgb_array" if args_cli.video else None
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=render_mode)

    # Multi-agent → single-agent if needed
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # ---- Time-step info: compute BEFORE using in video_kwargs ----
    dt = env.unwrapped.step_dt
    steps_per_ep = int(round(args_cli.len_s / dt))
    print(f"[INFO] dt={dt:.4f}, steps_per_ep={steps_per_ep}, len_s={args_cli.len_s}")

    # Observation layout (from env log)
    idx_vel_cmd_start = 9
    idx_vel_cmd_end = 12

    # Fixed velocity commands to test (vx, vy, yaw_rate)
    fixed_commands = np.array(
        [
            [0.3, 0.0, 0.0],   # slow forward
            [0.5, 0.0, 0.0],   # faster forward
            [0.3, 0.0, 0.3],   # forward + left yaw
            [0.3, 0.0, -0.3],  # forward + right yaw
        ],
        dtype=np.float32,
    )
    num_cmd_repeats = args_cli.num_cmd_repeats

    # Video wrapper if requested
    if args_cli.video:
        # Record one long video that covers ALL commands × repeats
        total_steps = steps_per_ep * len(fixed_commands) * num_cmd_repeats

        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "teacher_fixed_cmds"),
            # Start recording at global step 0, then keep going
            "step_trigger": lambda step_id: step_id == 0,
            "video_length": total_steps,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during evaluation.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # Wrap for RSL-RL
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # Load previously trained model
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")

    runner.load(resume_path)

    # Inference policy
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    # Underlying NN module
    try:
        policy_nn = runner.alg.policy  # >= 2.3
    except AttributeError:
        policy_nn = runner.alg.actor_critic  # <= 2.2

    results = []

    # -------------------------------------------------------------------------#
    # Always pass {"policy": tensor} into policy(), never a bare tensor
    # -------------------------------------------------------------------------#
    def run_one_episode(cmd_np: np.ndarray):
        """Run a single episode with a fixed command, overriding the
        velocity_commands slice of the observation *only for the policy*.
        """
        # Initial observation (tensor or container)
        obs_raw = env.get_observations()
        obs_vec = get_policy_obs(obs_raw)  # [num_envs, obs_dim]

        # Reset recurrent state for all envs
        num_envs = obs_vec.shape[0]
        resets = torch.zeros(num_envs, dtype=torch.bool, device=obs_vec.device)
        policy_nn.reset(resets)

        # Command tensor [1, 3]
        cmd_t = torch.as_tensor(cmd_np, device=obs_vec.device, dtype=obs_vec.dtype).unsqueeze(0)

        lin_errs = []   # L2 error in (vx, vy)
        yaw_errs = []   # abs error in yaw rate
        n_steps = 0

        for _ in range(steps_per_ep):
            # Expand command to all envs: [num_envs, 3]
            cmd_expanded = cmd_t.expand(num_envs, -1)

            # Inject command into a *copy* of the flat obs vector
            obs_vec_mod = obs_vec.clone()
            obs_vec_mod[:, idx_vel_cmd_start:idx_vel_cmd_end] = cmd_expanded

            # Always pass a mapping for RSL-RL (obs_groups["policy"] = ["policy"])
            obs_for_policy = {"policy": obs_vec_mod}

            # --- Policy inference ---
            with torch.inference_mode():
                actions = policy(obs_for_policy)

            # Step env – obs_next_raw may be tensor or container
            obs_next_raw, _, dones, _ = env.step(actions)
            obs_next_vec = get_policy_obs(obs_next_raw)

            # base velocities from flat observation tensor (env 0)
            base_lin_vel = obs_next_vec[:, 0:3]  # (vx, vy, vz)
            base_ang_vel = obs_next_vec[:, 3:6]  # (wx, wy, wz)

            # tracking error wrt commanded (vx, vy, yaw_rate) for env 0
            lin_err_xy = base_lin_vel[0, 0:2] - cmd_t[0, 0:2]
            yaw_err = base_ang_vel[0, 2] - cmd_t[0, 2]

            lin_errs.append(torch.linalg.norm(lin_err_xy).item())
            yaw_errs.append(abs(yaw_err.item()))
            n_steps += 1

            # reset recurrent state for done envs
            policy_nn.reset(dones)

            # move forward
            obs_vec = obs_next_vec
            num_envs = obs_vec.shape[0]

            if bool(dones[0]):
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

    # -------------------------------------------------------------------------#
    # Run evaluation
    # -------------------------------------------------------------------------#
    print("\n[INFO] Starting teacher evaluation on fixed commands...")
    for cmd_idx, cmd in enumerate(fixed_commands):
        print(f"\n=== Command {cmd_idx} : vx={cmd[0]:.3f}, vy={cmd[1]:.3f}, yaw={cmd[2]:.3f} ===")

        lin_mae_stats = RunningStats()
        lin_rmse_stats = RunningStats()
        yaw_mae_stats = RunningStats()
        yaw_rmse_stats = RunningStats()
        steps_stats = RunningStats()

        for rep in range(num_cmd_repeats):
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
                f"  [rep {rep+1}/{num_cmd_repeats}] "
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

    # Summary table
    print("\n========== Teacher Policy Fixed-Command Evaluation ==========")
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


if __name__ == "__main__":
    main()
    simulation_app.close()

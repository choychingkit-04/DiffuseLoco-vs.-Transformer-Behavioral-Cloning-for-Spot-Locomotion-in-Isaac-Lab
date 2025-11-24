import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import gymnasium as gym


def main():
    # ---------- Args ----------
    ap = argparse.ArgumentParser()
    ap.add_argument("--env_id",     default="Isaac-Velocity-Flat-Spot-v0")
    ap.add_argument("--outdir",     default="datasets/spot_bc_v1")
    ap.add_argument("--episodes",   type=int,   default=10)
    ap.add_argument("--len_s",      type=float, default=10.0)
    ap.add_argument("--seed",       type=int,   default=42)
    ap.add_argument(
        "--teacher_jit",
        type=str,
        required=True,
        help="Path to exported TorchScript policy.pt (from play.py)",
    )
    args = ap.parse_args()

    # ---------- IsaacLab app ----------
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, enable_cameras=False, device="cuda:0").app

    # ---------- Env ----------
    import importlib
    try:
        import isaaclab_tasks  # noqa: F401
    except ImportError:
        importlib.import_module("omni.isaac.lab_tasks")

    from isaaclab_tasks.utils import parse_env_cfg

    cfg = parse_env_cfg(args.env_id, device="cuda:0", num_envs=1)
    env = gym.make(args.env_id, cfg=cfg)

    step_dt = float(cfg.sim.dt) * int(cfg.decimation)
    steps_per_ep = int(round(args.len_s / step_dt))

    # device where env runs (cuda:0 usually)
    device = getattr(env.unwrapped, "device", "cuda:0")

    # ---------- Load teacher policy (TorchScript) ----------
    # This is the policy exported by play.py using export_policy_as_jit(...)
    teacher_ts = torch.jit.load(args.teacher_jit, map_location=device)
    teacher_ts.eval()

    # ---------- Output dir + schema ----------
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    (outdir / "schema.json").write_text(
        json.dumps(
            {
                "task_id": args.env_id,
                "hz": 1.0 / step_dt,
                "fields": ["obs", "goal_cmd", "action"],
            },
            indent=2,
        )
    )

    rng = np.random.default_rng(args.seed)

    # ---------- Command sampler ----------
    def random_command():
        vx = rng.choice([0.3, 0.5, 0.7])
        vy = 0.0
        yaw = rng.choice([-0.3, 0.0, 0.3])
        return np.array([vx, vy, yaw], np.float32)

    # ---------- Teacher policy using TorchScript ----------
    def teacher_policy(obs_np: np.ndarray, goal_np: np.ndarray) -> np.ndarray:
        """
        obs_np : (obs_dim,) numpy float32
        goal_np: (3,) numpy float32 (logged only for now)

        Returns:
            act_np: (act_dim,) numpy float32 in env.action_space bounds
        """
        # to torch tensor on correct device
        obs_t = torch.from_numpy(obs_np.astype(np.float32)).to(device)
        if obs_t.ndim == 1:
            obs_t = obs_t.unsqueeze(0)   # (1, obs_dim)

        with torch.inference_mode():
            act_t = teacher_ts(obs_t)    # (1, act_dim) tensor

        act_np = act_t.squeeze(0).cpu().numpy().astype(np.float32)
        return act_np

    # ---------- Helper functions ----------
    def to_np(x):
        return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)

    def to_torch_action(a_np):
        a_np = np.asarray(a_np, np.float32)
        if a_np.ndim == 1 and getattr(env.unwrapped, "num_envs", 1) == 1:
            a_np = a_np[0:1, :]  # (1, act_dim)
        dev = getattr(env.unwrapped, "device", "cuda:0")
        return torch.from_numpy(a_np).to(dev)

    def extract_obs(obs):
        """
        For manager-based envs, obs is usually a dict:
            {"policy": tensor(...), ...}
        We want the 'policy' vector.
        """
        if isinstance(obs, dict):
            if "policy" in obs:
                obs = obs["policy"]
            else:
                obs = next(iter(obs.values()))
        return obs

    def done_flag(x):
        x_np = to_np(x)
        return bool(x_np) if x_np.ndim == 0 else bool(x_np[0])

    # ---------- Rollouts ----------
    files = []
    env.reset(seed=args.seed)

    for ep in range(args.episodes):
        goal = random_command()
        ep_obs, ep_goal, ep_act = [], [], []
        t0 = time.time()

        obs, _ = env.reset()

        for _ in range(steps_per_ep):
            # get (obs_dim,) numpy
            obs_np = to_np(extract_obs(obs))
            if obs_np.ndim > 1:
                obs_np = obs_np[0]

            # teacher action from JIT policy
            act_np = np.clip(
                teacher_policy(obs_np, goal),
                env.action_space.low,
                env.action_space.high,
            )

            obs, rew, term, trunc, info = env.step(to_torch_action(act_np))

            ep_obs.append(obs_np.astype(np.float32))
            ep_goal.append(goal.astype(np.float32))
            ep_act.append(act_np.astype(np.float32))

            if done_flag(term) or done_flag(trunc):
                break

        shard = outdir / f"ep_{ep:04d}.npz"
        np.savez_compressed(
            shard,
            obs=np.asarray(ep_obs, dtype=np.float32),
            goal=np.asarray(ep_goal, dtype=np.float32),
            act=np.asarray(ep_act, dtype=np.float32),
        )
        files.append(shard.name)
        print(f"[{ep+1}/{args.episodes}] {shard}  steps={len(ep_obs)}  {time.time()-t0:.1f}s")

    # ---------- Meta ----------
    (outdir / "meta.json").write_text(
        json.dumps(
            {
                "task_id": args.env_id,
                "hz": 1.0 / step_dt,
                "episodes": args.episodes,
                "seed": args.seed,
                "fields": ["obs", "goal_cmd", "action"],
                "files": files,
            },
            indent=2,
        )
    )

    print("✅ Done. Wrote", outdir.resolve())
    env.close()
    app.close()


if __name__ == "__main__":
    main()

import os
os.environ["OMNI_LOG_LEVEL"] = "ERROR"

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

import isaaclab_tasks
import torch
from config import SACConfig
from env import IsaacLabEnv
from agent import SACAgent
from buffer import ReplayBuffer
from utils.logger import Logger
from utils.normalization import RunningMeanStd


def train(args):
    cfg = SACConfig()

    os.makedirs("models", exist_ok=True)

    env = IsaacLabEnv(cfg)
    agent = SACAgent(env.obs_dim, env.act_dim, cfg)
    buffer = ReplayBuffer(env.obs_dim, env.act_dim, cfg.buffer_capacity, cfg.num_envs, cfg.device)
    logger = Logger(log_dir=f"runs/{cfg.task}")
    obs_rms = RunningMeanStd(shape=(env.obs_dim,), device=cfg.device)

    obs = env.reset()

    for step in range(cfg.max_steps):
        obs_rms.update(obs)
        obs_norm = obs_rms.normalize(obs)

        if step < cfg.warmup_steps:
            action = torch.rand(cfg.num_envs, env.act_dim, device=cfg.device) * 2 - 1
        else:
            action = agent.act(obs_norm)

        next_obs, reward, done, info = env.step(action)
        next_obs_norm = obs_rms.normalize(next_obs)
        buffer.add(obs_norm, action, reward, next_obs_norm, done)

        obs = next_obs

        losses = None
        if step >= cfg.warmup_steps and buffer.ready(cfg.batch_size):
            for _ in range(cfg.updates_per_step):
                losses = agent.update(buffer)

            if step % 10 == 0 and losses is not None:
                logger.log({
                    "loss/q1": losses["q1_loss"],
                    "loss/q2": losses["q2_loss"],
                    "loss/actor": losses["actor_loss"],
                    "loss/alpha": losses["alpha_loss"],
                    "misc/alpha": losses["alpha"],
                    "misc/log_prob": losses["log_prob"],
                    "reward/step": reward.mean().item(),
                }, step=step)

                print(
                    f"step {step:5d} | "
                    f"reward {reward.mean().item():8.4f} | "
                    f"q1 {losses['q1_loss']:7.4f} | "
                    f"actor {losses['actor_loss']:7.4f} | "
                    f"alpha {losses['alpha']:6.4f}"
                )

        if (step + 1) % 500 == 0:
            torch.save({
                "actor": agent.actor.state_dict(),
                "q1": agent.q1.state_dict(),
                "q2": agent.q2.state_dict(),
                "q1_target": agent.q1_target.state_dict(),
                "q2_target": agent.q2_target.state_dict(),
                "log_alpha": agent.log_alpha,
                "obs_rms_mean": obs_rms.mean,
                "obs_rms_var": obs_rms.var,
                "step": step,
            }, f"models/checkpoint_{step + 1}.pt")

    torch.save({
        "actor": agent.actor.state_dict(),
        "obs_rms_mean": obs_rms.mean,
        "obs_rms_var": obs_rms.var,
    }, "models/final_policy.pt")

    logger.close()
    env.close()
    print("done")

    if args.auto_stop:
        try:
            from vastai import VastAI
            container_id = os.environ.get("CONTAINER_ID")
            print(f"Auto-stop: container_id={container_id}")
            if container_id:
                vast = VastAI()
                vast.stop_instance(id=int(container_id))
                print("Instance stopped.")
        except Exception as e:
            print(f"Auto-stop failed: {e}")

    simulation_app.close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--auto-stop", action="store_true")
    args = parser.parse_args()
    
    train(args)
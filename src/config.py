from dataclasses import dataclass

@dataclass
class SACConfig:
    # env
    task: str = "Isaac-Velocity-Flat-Anymal-D-v0"
    num_envs: int = 4096

    # sac
    lr_actor: float = 3e-4
    lr_critic: float = 1e-4
    lr_alpha: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    init_alpha: float = 1.0
    batch_size: int = 4096
    buffer_capacity: int = 5_000_000
    warmup_steps: int = 50
    updates_per_step: int = 8

    # misc
    max_steps: int = 2000000
    device: str = "cuda"
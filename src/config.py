from dataclasses import dataclass

@dataclass
class SACConfig:
    # env
    task: str = "Isaac-Ant-Direct-v0"
    num_envs: int = 4096

    # sac
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    lr_alpha: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    init_alpha: float = 1.0
    batch_size: int = 2048
    buffer_capacity: int = 1_000_000
    warmup_steps: int = 200
    updates_per_step: int = 1

    # misc
    max_steps: int = 50000
    device: str = "cuda"
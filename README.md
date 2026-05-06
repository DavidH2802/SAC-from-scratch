# SAC from Scratch in PyTorch with Isaac Lab

[![Model on HuggingFace](https://img.shields.io/badge/🤗%20Model-SAC--from--scratch-yellow)](https://huggingface.co/DavidH2802/SAC-from-scratch)

A minimal, from-scratch implementation of Soft Actor-Critic (SAC) in PyTorch, trained on GPU-parallel environments using NVIDIA Isaac Lab. The agent runs thousands of environment instances simultaneously on a single GPU, with a fully on-device replay buffer for zero CPU-GPU transfer overhead.

<p align="center">
  <img src="readme_assets/ant.gif" alt="Ant Locomotion Policy" width="480"/>
</p>

## Results

Trained on `Isaac-Ant-Direct-v0` with 4096 parallel environments on an RTX 4070 SUPER. Training completed in ~45 minutes (50,000 steps, ~205M total environment transitions).

### Reward Curve

<p align="center">
  <img src="readme_assets/reward_step.png" alt="Reward Curve" width="700"/>
</p>

### Q-Network Losses

<p align="center">
  <img src="readme_assets/loss_q1.png" alt="Q1 Loss" width="700"/>
</p>

<p align="center">
  <img src="readme_assets/loss_q2.png" alt="Q2 Loss" width="700"/>
</p>

Q-network losses rise gradually as the policy improves and explores new states, 
creating more varied Q-targets for the critic to fit. This is expected behavior — 
the critic is being challenged by an increasingly capable policy. LayerNorm in 
the Q-networks and Huber loss were critical for keeping this growth bounded and 
preventing Q-value explosion.

### Actor Loss

<p align="center">
  <img src="readme_assets/loss_actor.png" alt="Actor Loss" width="700"/>
</p>

### Alpha Loss

<p align="center">
  <img src="readme_assets/loss_alpha.png" alt="Alpha Loss" width="700"/>
</p>

### Entropy Coefficient (Alpha)

<p align="center">
  <img src="readme_assets/misc_alpha.png" alt="Alpha" width="700"/>
</p>

Alpha is automatically tuned via dual gradient descent. It rises during early exploration, then decreases as the policy commits to learned behaviors.

### Log Probability

<p align="center">
  <img src="readme_assets/misc_log_prob.png" alt="Log Probability" width="700"/>
</p>

## SAC Algorithm

SAC is an off-policy, actor-critic reinforcement learning algorithm based on the maximum entropy framework. The key idea is to learn a policy that maximizes both expected return and entropy, encouraging exploration while exploiting known good actions.

### Maximum Entropy Objective

$$J(\pi) = \sum_{t=0}^{T} \mathbb{E}_{\pi} \left[ r(s_t, a_t) + \alpha \, \mathcal{H}(\pi(\cdot | s_t)) \right]$$

where $\alpha$ is the temperature parameter that balances reward maximization and entropy.

### Soft Q-Function (Clipped Double-Q)

Two Q-networks are trained to minimize the soft Bellman residual:

$$L_Q(\phi_i) = \mathbb{E}_{(s,a,r,s') \sim \mathcal{B}} \left[ \left( Q_{\phi_i}(s, a) - y \right)^2 \right]$$

with target:

$$y = r + \gamma (1 - d) \left( \min_{i=1,2} Q_{\bar{\phi}_i}(s', a') - \alpha \log \pi(a' | s') \right), \quad a' \sim \pi(\cdot | s')$$

The minimum over two Q-networks (clipped double-Q) reduces overestimation bias.

### Policy Loss (Squashed Gaussian)

$$L_\pi(\theta) = \mathbb{E}_{s \sim \mathcal{B}} \left[ \mathbb{E}_{a \sim \pi_\theta} \left[ \alpha \log \pi_\theta(a | s) - \min_{i=1,2} Q_{\phi_i}(s, a) \right] \right]$$

Actions are sampled via the reparameterization trick with tanh squashing:

$$a = \tanh\left(\mu_\theta(s) + \sigma_\theta(s) \odot \epsilon\right), \quad \epsilon \sim \mathcal{N}(0, I)$$

The log-probability includes the tanh correction:

$$\log \pi(a | s) = \log \mu(u | s) - \sum_{i=1}^{d} \log(1 - \tanh^2(u_i))$$

where $u$ is the pre-squashed action.

### Automatic Entropy Tuning

The temperature $\alpha$ is optimized via dual gradient descent:

$$L(\alpha) = -\alpha \, \mathbb{E}_{a \sim \pi} \left[ \log \pi(a | s) + \bar{\mathcal{H}} \right]$$

where $\bar{\mathcal{H}} = -\dim(\mathcal{A})$ is the target entropy heuristic.

### Target Network Update (Polyak Averaging)

$$\bar{\phi} \leftarrow \tau \phi + (1 - \tau) \bar{\phi}$$

with $\tau = 0.005$, applied after every gradient step.

## Project Structure

```
SAC-from-scratch/
├── README.md
├── requirements.txt
└── src/
    ├── config.py        # All hyperparameters
    ├── env.py           # Isaac Lab environment wrapper
    ├── model.py         # Actor (squashed Gaussian), Q-networks with LayerNorm
    ├── agent.py         # SAC algorithm: soft Q update, policy update, entropy tuning
    ├── buffer.py        # GPU replay buffer with circular indexing
    ├── train.py         # Training loop with logging and checkpointing
    ├── eval.py          # Inference and video recording
    └── utils/
        ├── logger.py          # TensorBoard wrapper
        └── normalization.py   # Running mean/std for observation normalization
```

### Architecture

**Actor:** MLP (obs → 256 → 256) with ReLU activations, two output heads for mean and log-std (state-dependent). Actions squashed through tanh. Xavier uniform initialization.

**Q-Networks (x2):** MLP ((obs, action) → 256 → 256 → 1) with LayerNorm and ReLU activations. Clipped double-Q with Huber loss for stable training.

**Target Q-Networks (x2):** Polyak-averaged copies of the Q-networks, updated every step with $\tau = 0.005$.

### Key Implementation Details

- **Fully on-device replay buffer:** Pre-allocated CUDA tensors with circular indexing. 4096 transitions stored per step with zero CPU-GPU transfers.
- **LayerNorm in Q-networks:** Prevents Q-value explosion on high-dimensional tasks without requiring reward scaling.
- **Huber loss (smooth L1):** Reduces sensitivity to outlier Q-targets during early training.
- **Automatic entropy tuning:** Temperature $\alpha$ adapts via gradient descent, eliminating manual tuning.

## Setup

### System Dependencies

```bash
sudo apt install -y libsm6 libxt6 libxrender1 libgl1-mesa-dri libegl1 libglib2.0-0 libglu1-mesa
```

### Python Environment

Isaac Lab requires Python 3.10 or 3.11.

```bash
# Create virtual environment
python3.10 -m venv env_isaaclab
source env_isaaclab/bin/activate

# Install PyTorch (adjust for your CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install Isaac Lab (includes Isaac Sim, Gymnasium, and all dependencies)
pip install 'isaaclab[isaacsim,all]==2.0.2' --extra-index-url https://pypi.nvidia.com

# Install remaining dependencies
pip install tensorboard

# Clone
git clone https://github.com/DavidH2802/SAC-from-scratch.git
cd SAC-from-scratch
```

## Training

```bash
cd src
python train.py
```

Training runs headless with 4096 parallel environments by default. Modify `config.py` to change the task, number of environments, or hyperparameters.

### Auto-Stop (vast.ai)

To automatically stop the cloud instance after training completes:

```bash
pip install vastai
export VAST_API_KEY="your_key"
python train.py --auto-stop 2>&1 | tee training.log
```

### Monitor with TensorBoard

```bash
tensorboard --logdir runs --bind_all
```

### Default Hyperparameters

| Parameter | Value |
|---|---|
| Task | Isaac-Ant-Direct-v0 |
| Parallel Envs | 4096 |
| Actor LR | 3e-4 |
| Critic LR | 3e-4 |
| Alpha LR | 3e-4 |
| Discount (γ) | 0.99 |
| Polyak (τ) | 0.005 |
| Initial Alpha | 1.0 |
| Batch Size | 2048 |
| Buffer Capacity | 1,000,000 |
| Warmup Steps | 200 |
| Updates per Step | 1 |
| Max Steps | 50,000 |

### Checkpoints

Checkpoints are saved every 500 steps and at the end of training in the `models/` directory. Each checkpoint includes actor, Q-networks, target networks, alpha, and observation normalization statistics.

## Evaluation

Record a video of the trained policy:

```bash
python eval.py
```

Videos are saved to the `videos/` directory. Note that video recording requires the full rendering pipeline and is slower to initialize than headless training.

## Hardware

Trained and evaluated on:

- **GPU:** NVIDIA RTX 4070 SUPER (12 GB VRAM)
- **CPU:** Intel Xeon E5-2686 v4
- **Cloud:** vast.ai

Minimum requirements: any NVIDIA GPU with 12+ GB VRAM, Linux, CUDA 12+.

## References

- [Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor](https://arxiv.org/abs/1801.01290) — Haarnoja et al., 2018
- [Soft Actor-Critic Algorithms and Applications](https://arxiv.org/abs/1812.05905) — Haarnoja et al., 2019
- [NVIDIA Isaac Lab](https://github.com/isaac-sim/IsaacLab) — GPU-accelerated robot learning framework
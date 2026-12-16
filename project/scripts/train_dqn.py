"""DQN training script for CARLA path planning (optimized version).

Features:
- Dueling Double DQN with soft target update
- Prioritized Experience Replay (PER)
- BEV observation from LiDAR
- TensorBoard logging
- Cosine annealing LR schedule
- Gradient clipping
"""
import sys
import os
import yaml
import numpy as np
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.environment.carla_env import CarlaEnv
from src.training.dqn_agent import DQNAgent
from src.training.replay_buffer import ReplayBuffer, PrioritizedReplayBuffer
from src.utils.metrics import success_rate
from src.utils.action_utils import discretize_action, ACTION_DIM

# TensorBoard
from torch.utils.tensorboard import SummaryWriter


def compute_state_dim(config: dict) -> int:
    """Compute flat state dimension from config."""
    bev_size = config['dqn'].get('bev_size', 64)
    bev_channels = config['dqn'].get('bev_channels', 4)
    vel_dim = config['dqn'].get('velocity_dim', 3)
    goal_dim = config['dqn'].get('goal_info_dim', 4)
    return bev_channels * bev_size * bev_size + vel_dim + goal_dim


def train():
    """Main training loop."""
    # Load config
    with open('config/training_config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    if os.getenv('CARLA_SMOKE'):
        config['dqn'].update(max_episodes=1, max_steps=48)
    # Compute state dimension from BEV config
    state_dim = compute_state_dim(config)
    print(f"State dimension: {state_dim}")
    print(f"Action dimension: {ACTION_DIM}")

    # TensorBoard writer
    log_dir = Path("results/runs")
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(log_dir))

    # Initialize environment and agent
    env = CarlaEnv('config/carla_config.yaml', 'config/scenario_config.yaml')
    agent = DQNAgent(state_dim, ACTION_DIM, config['dqn'])

    # 尝试加载已有的最佳模型权重，实现断点续训 (避免重头开始)
    best_model_path = Path("models/dqn_best.pth")
    if best_model_path.exists():
        print(f"检测到已有最佳模型 {best_model_path}，正在载入权重以恢复续训...")
        try:
            agent.load(str(best_model_path))
            print(f"成功载入权重！当前 Epsilon: {agent.epsilon:.4f}, 训练步数: {agent.train_step}")
        except Exception as e:
            print(f"【载入提示】载入失败 ({e})，将从头开始全新训练。")

    # Replay buffer: uniform or prioritized
    use_per = config['dqn'].get('use_per', False)
    if use_per:
        replay_buffer = PrioritizedReplayBuffer(
            capacity=config['dqn']['memory_size'],
            alpha=config['dqn'].get('per_alpha', 0.6),
            beta_start=config['dqn'].get('per_beta_start', 0.4),
            beta_frames=config['dqn'].get('per_beta_frames', 200000)
        )
        print("Using Prioritized Experience Replay (PER)")
    else:
        replay_buffer = ReplayBuffer(config['dqn']['memory_size'])
        print("Using uniform replay buffer")

    # Create models directory
    os.makedirs("models", exist_ok=True)

    # Training metrics
    best_avg_reward = -float('inf')

    print(f"Device: {agent.device}")
    print(f"Training for {config['dqn']['max_episodes']} episodes...")
    print("=" * 60)

    for episode in range(config['dqn']['max_episodes']):
        try:
            state, info = env.reset()
        except Exception as e:
            print(f"【错误】Episode {episode+1} reset 失败: {e}，跳过本回合")
            try:
                env.close()
            except Exception:
                pass
            try:
                env = CarlaEnv('config/carla_config.yaml', 'config/scenario_config.yaml')
            except Exception:
                pass
            continue

        episode_reward = 0.0
        episode_loss = 0.0
        loss_count = 0
        done = False
        step = 0

        while not done and step < config['dqn']['max_steps']:
            # Select action
            action = agent.select_action(state)

            # Step environment
            try:
                next_state, reward, terminated, truncated, info = env.step(action)
            except Exception as e:
                print(f"【错误】Episode {episode+1} step {step} 失败: {e}，终止本回合")
                break

            done = terminated or truncated

            # Store experience
            replay_buffer.push(state, action, reward, next_state, float(done))

            # Update agent
            if len(replay_buffer) > config['dqn']['batch_size']:
                # 为了防止 CPU 计算过载导致仿真严重卡顿，每 4 步才进行一次神经网络反向传播更新
                update_freq = config['dqn'].get('update_freq', 4)
                if step % update_freq == 0:
                    if use_per:
                        batch = replay_buffer.sample(config['dqn']['batch_size'])
                        loss, td_errors = agent.update_per(batch)
                        # Update priorities in PER tree
                        replay_buffer.update_priorities(batch[5], td_errors)  # batch[5] = indices
                    else:
                        batch = replay_buffer.sample(config['dqn']['batch_size'])
                        loss = agent.update(batch)

                    episode_loss += loss
                    loss_count += 1

            state = next_state
            episode_reward += reward
            step += 1

        # Step LR scheduler
        agent.step_scheduler()

        # Logging
        avg_loss = episode_loss / max(loss_count, 1)
        writer.add_scalar('train/episode_reward', episode_reward, episode)
        writer.add_scalar('train/episode_loss', avg_loss, episode)
        writer.add_scalar('train/epsilon', agent.epsilon, episode)
        writer.add_scalar('train/lr', agent.get_lr(), episode)
        writer.add_scalar('train/steps', step, episode)
        writer.add_scalar('train/goal_distance', info.get('goal_distance', 0), episode)

        if info.get('collision', False):
            writer.add_scalar('train/collision', 1, episode)
        if info.get('reached_goal', False):
            writer.add_scalar('train/reached_goal', 1, episode)

        # Print progress every 10 episodes
        if (episode + 1) % 10 == 0:
            # Compute recent averages from TensorBoard scalars
            recent_rewards = []
            for e in range(max(0, episode - 9), episode + 1):
                # Just use a simple running average approach
                pass

            print(f"Episode {episode+1}/{config['dqn']['max_episodes']}")
            print(f"  Reward: {episode_reward:.2f}  Loss: {avg_loss:.4f}")
            print(f"  Epsilon: {agent.epsilon:.4f}  LR: {agent.get_lr():.6f}")
            print(f"  Steps: {step}  Goal dist: {info.get('goal_distance', 0):.1f}m")
            if info.get('reached_goal'):
                print(f"  ✓ Reached goal!")
            elif info.get('collision'):
                print(f"  ✗ Collision!")
            print()

        # Save checkpoint every 500 episodes
        if (episode + 1) % 500 == 0:
            ckpt_path = f"models/dqn_checkpoint_ep{episode+1}.pth"
            agent.save(ckpt_path)
            print(f"  Saved checkpoint: {ckpt_path}")

        # Save best model
        if episode_reward > best_avg_reward:
            best_avg_reward = episode_reward
            agent.save("models/dqn_best.pth")

    print('Gradient updates:', agent.train_step)
    # Save final model
    agent.save("models/dqn_final.pth")
    print("=" * 60)
    print("Training complete!")
    print(f"Best reward: {best_avg_reward:.2f}")
    print("Final model: models/dqn_final.pth")
    print("Best model:  models/dqn_best.pth")

    writer.close()
    env.close()
    return agent


if __name__ == "__main__":
    train()


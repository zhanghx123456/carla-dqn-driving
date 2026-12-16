"""Evaluation script for trained DQN models."""
import sys
import yaml
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.environment.carla_env import CarlaEnv
from src.training.dqn_agent import DQNAgent
from src.utils.metrics import success_rate, collision_rate, average_speed
from src.utils.action_utils import ACTION_DIM


def compute_state_dim(config: dict) -> int:
    bev_size = config['dqn'].get('bev_size', 64)
    bev_channels = config['dqn'].get('bev_channels', 4)
    vel_dim = config['dqn'].get('velocity_dim', 3)
    goal_dim = config['dqn'].get('goal_info_dim', 4)
    return bev_channels * bev_size * bev_size + vel_dim + goal_dim


def evaluate(model_path: str, num_episodes: int = 10):
    """Evaluate trained model."""
    with open('config/training_config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    state_dim = compute_state_dim(config)

    env = CarlaEnv('config/carla_config.yaml', 'config/scenario_config.yaml')
    agent = DQNAgent(state_dim, ACTION_DIM, config['dqn'])
    agent.load(model_path)
    agent.epsilon = 0.0  # No exploration during evaluation

    results = {
        'rewards': [],
        'successes': [],
        'collisions': [],
        'speeds': [],
        'steps': []
    }

    print(f"Evaluating {model_path}...")
    print("=" * 50)

    for episode in range(num_episodes):
        state, info = env.reset()
        episode_reward = 0.0
        done = False
        step = 0

        while not done:
            action = agent.select_action(state, evaluate=True)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            state = next_state
            episode_reward += reward
            step += 1

        results['rewards'].append(episode_reward)
        results['successes'].append(info.get('reached_goal', False))
        results['collisions'].append(info.get('collision', False))
        results['speeds'].append(info.get('goal_distance', 0))
        results['steps'].append(step)

        status = "GOAL" if info.get('reached_goal') else ("COLLISION" if info.get('collision') else "TIMEOUT")
        print(f"  Episode {episode+1:2d}: Reward={episode_reward:8.2f}  Steps={step:4d}  Status={status}")

    # Print summary
    print("=" * 50)
    print("=== Evaluation Results ===")
    print(f"  Average Reward:  {np.mean(results['rewards']):.2f}")
    print(f"  Success Rate:    {success_rate(results['successes']):.2%}")
    print(f"  Collision Rate:  {collision_rate(results['collisions']):.2%}")
    print(f"  Avg Steps:       {np.mean(results['steps']):.0f}")
    print(f"  Avg Goal Dist:   {np.mean(results['speeds']):.1f} m")

    env.close()
    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate a trained DQN model")
    parser.add_argument('--model', type=str, default='models/dqn_best.pth',
                        help='Path to model checkpoint')
    parser.add_argument('--episodes', type=int, default=10,
                        help='Number of evaluation episodes')
    args = parser.parse_args()

    evaluate(args.model, args.episodes)

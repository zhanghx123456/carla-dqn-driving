"""Integration tests for the complete system"""
import pytest
import numpy as np
import torch
from src.planning.global_planner import AStarPlanner, DStarLitePlanner
from src.training.dqn_agent import DQNAgent
from src.training.replay_buffer import ReplayBuffer, PrioritizedReplayBuffer, SumTree
from src.utils.action_utils import ACTION_DIM, discretize_action


class TestGlobalPlanningIntegration:
    """Integration tests for global planning"""

    def test_a_star_with_realistic_map(self):
        """Test A* on larger realistic map"""
        grid = np.zeros((50, 50))
        grid[10:15, 10:15] = 1
        grid[20:25, 20:25] = 1
        grid[30:35, 5:15] = 1

        planner = AStarPlanner(grid)
        path = planner.plan((0, 0), (49, 49))

        assert path is not None
        assert path[0] == (0, 0)
        assert path[-1] == (49, 49)

        for x, y in path:
            assert grid[x, y] == 0

    def test_dstar_dynamic_obstacle(self):
        """Test D* Lite with dynamic obstacle"""
        grid = np.zeros((20, 20))
        planner = DStarLitePlanner(grid)

        path1 = planner.plan((0, 0), (19, 19))
        assert path1 is not None

        planner.update_obstacle((10, 10), True)

        path2 = planner.plan((0, 0), (19, 19))
        assert path2 is not None
        assert (10, 10) not in path2


class TestDQNIntegration:
    """Integration tests for DQN agent (Dueling Double DQN)"""

    @pytest.fixture
    def dqn_config(self):
        return {
            'learning_rate': 0.001,
            'gamma': 0.99,
            'epsilon_start': 1.0,
            'epsilon_end': 0.1,
            'epsilon_decay': 0.99,
            'batch_size': 32,
            'hidden_dim': 64,
            'target_update': 5,
            'use_soft_update': True,
            'tau': 0.01,
            'grad_clip': 1.0,
            'max_episodes': 100,
        }

    def test_dqn_uniform_replay(self, dqn_config):
        """Test DQN training step with uniform replay"""
        state_dim = 10
        action_dim = 5

        agent = DQNAgent(state_dim, action_dim, dqn_config)
        buffer = ReplayBuffer(1000)

        for _ in range(100):
            state = np.random.randn(state_dim).astype(np.float32)
            action = np.random.randint(action_dim)
            reward = np.random.randn()
            next_state = np.random.randn(state_dim).astype(np.float32)
            done = float(np.random.random() > 0.9)
            buffer.push(state, action, reward, next_state, done)

        batch = buffer.sample(32)
        loss = agent.update(batch)

        assert isinstance(loss, float)
        assert loss >= 0

    def test_dqn_per(self, dqn_config):
        """Test DQN training step with PER"""
        state_dim = 10
        action_dim = 5

        agent = DQNAgent(state_dim, action_dim, dqn_config)
        buffer = PrioritizedReplayBuffer(1000, alpha=0.6)

        for _ in range(100):
            state = np.random.randn(state_dim).astype(np.float32)
            action = np.random.randint(action_dim)
            reward = np.random.randn()
            next_state = np.random.randn(state_dim).astype(np.float32)
            done = float(np.random.random() > 0.9)
            buffer.push(state, action, reward, next_state, done)

        batch = buffer.sample(32)
        loss, td_errors = agent.update_per(batch)

        assert isinstance(loss, float)
        assert loss >= 0
        assert len(td_errors) == 32

        # Update priorities
        buffer.update_priorities(batch[5], td_errors)

    def test_dqn_soft_update(self, dqn_config):
        """Test that soft update modifies target network"""
        state_dim = 10
        action_dim = 5
        agent = DQNAgent(state_dim, action_dim, dqn_config)

        # Store initial target params
        initial_params = [p.clone() for p in agent.target_network.parameters()]

        # Do a training step
        buffer = ReplayBuffer(100)
        for _ in range(50):
            buffer.push(np.random.randn(state_dim).astype(np.float32),
                        np.random.randint(action_dim),
                        np.random.randn(),
                        np.random.randn(state_dim).astype(np.float32),
                        float(np.random.random() > 0.9))

        batch = buffer.sample(32)
        agent.update(batch)

        # Target should have changed (soft update)
        changed = False
        for p_init, p_now in zip(initial_params, agent.target_network.parameters()):
            if not torch.allclose(p_init, p_now, atol=1e-8):
                changed = True
                break
        assert changed, "Target network should be updated after soft update"

    def test_dqn_save_load(self, dqn_config, tmp_path):
        """Test save and load checkpoint"""
        state_dim = 10
        action_dim = 5
        agent = DQNAgent(state_dim, action_dim, dqn_config)
        agent.epsilon = 0.5

        path = str(tmp_path / "test_ckpt.pth")
        agent.save(path)

        agent2 = DQNAgent(state_dim, action_dim, dqn_config)
        agent2.load(path)

        assert agent2.epsilon == 0.5

    def test_dueling_network_output_shape(self, dqn_config):
        """Test DuelingQNetwork output shape"""
        import torch
        from src.training.dqn_agent import DuelingQNetwork

        net = DuelingQNetwork(state_dim=10, action_dim=5, hidden_dim=64)
        x = torch.randn(8, 10)
        out = net(x)
        assert out.shape == (8, 5)


class TestSumTree:
    """Test SumTree data structure"""

    def test_add_and_total(self):
        tree = SumTree(10)
        tree.add(1.0, 'a')
        tree.add(2.0, 'b')
        assert abs(tree.total() - 3.0) < 1e-6

    def test_update_priority(self):
        tree = SumTree(10)
        tree.add(1.0, 'a')
        tree.add(2.0, 'b')
        idx = 0 + 10 - 1  # first leaf
        tree.update(idx, 5.0)
        assert abs(tree.total() - 7.0) < 1e-6

    def test_sample_proportional(self):
        tree = SumTree(10)
        for i in range(5):
            tree.add(float(i + 1), i)

        # Sampling should roughly follow priority distribution
        counts = [0] * 5
        for _ in range(1000):
            val = np.random.uniform(0, tree.total())
            _, _, data = tree.get(val)
            counts[data] += 1

        # Higher priority items should be sampled more
        assert counts[4] > counts[0]


class TestActionUtils:
    """Test action utility functions"""

    def test_discretize_action(self):
        for i in range(ACTION_DIM):
            a = discretize_action(i)
            assert len(a) == 3
            assert 0 <= a[0] <= 1  # throttle
            assert 0 <= a[1] <= 1  # brake
            assert -1 <= a[2] <= 1  # steer

    def test_action_dim(self):
        assert ACTION_DIM == 5


if __name__ == "__main__":
    import torch  # needed for test_dqn_soft_update
    pytest.main([__file__, "-v"])

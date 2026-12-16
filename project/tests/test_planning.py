"""Tests for planning algorithms"""
import pytest
import numpy as np
from src.planning.global_planner import AStarPlanner, Node


class TestAStarPlanner:
    """Test cases for A* algorithm"""

    def test_node_creation(self):
        """Test Node initialization"""
        node = Node(1, 2)
        assert node.x == 1
        assert node.y == 2
        assert node.g == float('inf')
        assert node.h == 0.0
        assert node.parent is None

    def test_node_comparison(self):
        """Test Node comparison for priority queue"""
        node1 = Node(0, 0)
        node1.f = 10
        node2 = Node(0, 0)
        node2.f = 5
        assert node2 < node1  # Lower f should be "less than"

    def test_simple_path(self):
        """Test A* on simple 5x5 grid"""
        grid = np.zeros((5, 5))
        planner = AStarPlanner(grid)
        path = planner.plan((0, 0), (4, 4))
        assert path is not None
        assert path[0] == (0, 0)
        assert path[-1] == (4, 4)
        assert len(path) > 0

    def test_path_around_obstacle(self):
        """Test A* finds path around obstacle"""
        grid = np.zeros((5, 5))
        grid[2, 1] = 1  # Block middle
        grid[2, 2] = 1
        grid[2, 3] = 1
        planner = AStarPlanner(grid)
        path = planner.plan((0, 0), (4, 4))
        assert path is not None
        # Path should avoid blocked cells
        for x, y in path:
            assert grid[x, y] == 0

    def test_no_path(self):
        """Test A* when no path exists"""
        grid = np.zeros((5, 5))
        grid[2, :] = 1  # Block entire row
        planner = AStarPlanner(grid)
        path = planner.plan((0, 0), (4, 4))
        assert path is None

    def test_start_equals_goal(self):
        """Test when start equals goal"""
        grid = np.zeros((5, 5))
        planner = AStarPlanner(grid)
        path = planner.plan((2, 2), (2, 2))
        assert path == [(2, 2)]

    def test_heuristic_manhattan(self):
        """Test Manhattan distance heuristic"""
        planner = AStarPlanner(np.zeros((10, 10)))
        h = planner.heuristic((0, 0), (3, 4))
        assert h == 7  # |3-0| + |4-0|

    def test_get_neighbors(self):
        """Test neighbor generation"""
        planner = AStarPlanner(np.zeros((10, 10)))
        neighbors = planner.get_neighbors((5, 5))
        assert len(neighbors) == 4  # Up, Down, Left, Right
        assert (4, 5) in neighbors  # Up
        assert (6, 5) in neighbors  # Down
        assert (5, 4) in neighbors  # Left
        assert (5, 6) in neighbors  # Right

    def test_get_neighbors_at_edge(self):
        """Test neighbors at grid edge"""
        planner = AStarPlanner(np.zeros((10, 10)))
        neighbors = planner.get_neighbors((0, 0))
        assert len(neighbors) == 2  # Only Down and Right


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

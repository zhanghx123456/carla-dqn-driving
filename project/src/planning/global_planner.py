"""
全局路径规划算法库
包含用于静态二维栅格地图寻路的 A* (A-Star) 算法，
以及用于动态/未知环境中进行增量式重规划的 D* Lite 算法。
"""
import heapq
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass, field


@dataclass(order=True)
class Node:
    """
    A* 寻路算法专用的网格节点数据结构。
    支持在优先队列 (堆 heap) 中直接根据 f 估算代价进行自动排序。
    """
    x: int  # 栅格 X 坐标 (行索引)
    y: int  # 栅格 Y 坐标 (列索引)
    g: float = field(default=float('inf'), compare=False)  # 从起点到当前节点的实际移动代价
    h: float = field(default=0.0, compare=False)          # 当前节点到目标点的启发式估算代价
    f: float = field(default=float('inf'), compare=True)   # 总估算代价: f = g + h
    parent: Optional['Node'] = field(default=None, compare=False)  # 父节点，用于重建最终规划路径


class AStarPlanner:
    """
    基于 A* 算法的二维网格静态路径规划器。
    用于在静态障碍物网格地图中快速寻找一条最短路径。
    """

    def __init__(self, grid: np.ndarray, allow_diagonal: bool = False):
        """
        初始化 A* 规划器。

        Args:
            grid: 二维 NumPy 数组 (0 表示空闲可通行区域，1 表示障碍物不可行)
            allow_diagonal: 是否允许沿对角线方向移动 (八邻域寻路)
        """
        self.grid = grid
        self.rows, self.cols = grid.shape
        self.allow_diagonal = allow_diagonal

    def heuristic(self, a: Tuple[int, int], b: Tuple[int, int]) -> float:
        """
        计算两点之间的启发式估计距离 (本实现采用曼哈顿距离 Manhattan Distance)。
        适用于四向网格移动。
        """
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def get_neighbors(self, pos: Tuple[int, int]) -> List[Tuple[int, int]]:
        """
        获取当前网格位置周围合法且可通行的邻居节点。

        Args:
            pos: 当前坐标 (x, y)

        Returns:
            合法的邻居节点坐标列表
        """
        x, y = pos
        neighbors = []

        # 四向移动方向定义
        directions = [(0, 1), (0, -1), (1, 0), (-1, 0)]

        # 如果开启对角线通行，则追加四个斜向方向 (八邻域)
        if self.allow_diagonal:
            directions += [(1, 1), (1, -1), (-1, 1), (-1, -1)]

        for dx, dy in directions:
            nx, ny = x + dx, y + dy
            # 边界检查
            if 0 <= nx < self.rows and 0 <= ny < self.cols:
                # 障碍物检查 (0 为自由区域)
                if self.grid[nx, ny] == 0:
                    neighbors.append((nx, ny))

        return neighbors

    def plan(self, start: Tuple[int, int], goal: Tuple[int, int]) -> Optional[List[Tuple[int, int]]]:
        """
        使用 A* 算法搜索从起点到目标点的最短路径。

        Args:
            start: 起点栅格坐标 (x, y)
            goal: 终点栅格坐标 (x, y)

        Returns:
            若寻路成功，返回由 (x, y) 坐标元组组成的路径列表；若无通路，返回 None。
        """
        # 输入坐标合法性检查
        if not (0 <= start[0] < self.rows and 0 <= start[1] < self.cols):
            return None
        if not (0 <= goal[0] < self.rows and 0 <= goal[1] < self.cols):
            return None
        if self.grid[start[0], start[1]] == 1 or self.grid[goal[0], goal[1]] == 1:
            return None

        # 起点与终点重合特判
        if start == goal:
            return [start]

        # 初始化起始节点
        start_node = Node(start[0], start[1])
        start_node.g = 0
        start_node.h = self.heuristic(start, goal)
        start_node.f = start_node.h

        # 初始化待探索堆 (open list) 和已探索集合 (closed set)
        open_list = [start_node]
        closed_set = set()
        g_scores = {start: 0}

        while open_list:
            # 弹出当前估算代价最小的节点
            current = heapq.heappop(open_list)
            current_pos = (current.x, current.y)

            # 到达目标点，重建并输出路径
            if current_pos == goal:
                return self._reconstruct_path(current)

            if current_pos in closed_set:
                continue
            closed_set.add(current_pos)

            # 遍历当前节点的所有邻居
            for neighbor_pos in self.get_neighbors(current_pos):
                if neighbor_pos in closed_set:
                    continue

                # 计算到达该邻居节点的临时实际代价值 (网格间均等代价设为 1)
                tentative_g = current.g + 1

                # 如果找到了更短的到达此邻居的路径，则更新该节点信息并放入堆中
                if tentative_g < g_scores.get(neighbor_pos, float('inf')):
                    g_scores[neighbor_pos] = tentative_g
                    h = self.heuristic(neighbor_pos, goal)
                    f = tentative_g + h

                    neighbor_node = Node(
                        neighbor_pos[0], neighbor_pos[1],
                        g=tentative_g, h=h, f=f,
                        parent=current
                    )
                    heapq.heappush(open_list, neighbor_node)

        return None  # 寻路失败，未找到连通路径

    def _reconstruct_path(self, node: Node) -> List[Tuple[int, int]]:
        """
        根据终点节点沿 parent 指针回溯重建整条规划出的路径。
        """
        path = []
        current = node
        while current is not None:
            path.append((current.x, current.y))
            current = current.parent
        return path[::-1]  # 反转路径，使其按起点到终点顺序输出


class DStarLitePlanner:
    """
    基于 D* Lite 算法的增量式路径规划器。
    适用于传感器探测范围有限、环境中存在未知动态移动障碍物时的实时重规划避障。
    """

    def __init__(self, grid: np.ndarray):
        """
        初始化 D* Lite 规划器。

        Args:
            grid: 静态网格图
        """
        self.grid = grid.copy()
        self.rows, self.cols = grid.shape
        self.km = 0  # 累计关键键值调整偏置 (用于在起点移动时省去重建整堆的开销)
        self.g = {}  # 记录各节点当前的最短路径估算代价
        self.rhs = {}  # 记录各节点的局部前瞻一致代价 (rhs 代价)
        self.U = []  # 优先队列 (堆)
        self.start = None
        self.goal = None

    def _heuristic(self, a: Tuple[int, int], b: Tuple[int, int]) -> float:
        """两点间曼哈顿估算距离"""
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _calculate_key(self, s: Tuple[int, int]) -> Tuple[float, float]:
        """
        计算节点的双重代价值键值，用于确定在 U 优先队列中的弹回优先级。
        键值越小，在堆中排得越前，表示越急需更新局部代价值。
        """
        g_val = self.g.get(s, float('inf'))
        rhs_val = self.rhs.get(s, float('inf'))
        return (min(g_val, rhs_val) + self._heuristic(s, self.start) + self.km,
                min(g_val, rhs_val))

    def _update_vertex(self, u: Tuple[int, int]):
        """
        更新节点 u 的代价值。如果它与局部一致性矛盾，则加入/更新到 U 队列中。
        """
        if u != self.goal:
            rhs_val = float('inf')
            for v in self._get_successors(u):
                rhs_val = min(rhs_val, self.g.get(v, float('inf')) + 1)
            self.rhs[u] = rhs_val

        # 若已经在 U 队列中，先将其移出
        self.U = [node for node in self.U if node[1] != u]

        # 如果节点当前不满足一致性 (g != rhs)，说明代价值需要传播，将其重新推入堆中
        if self.g.get(u, float('inf')) != self.rhs.get(u, float('inf')):
            heapq.heappush(self.U, (self._calculate_key(u), u))

    def _get_successors(self, s: Tuple[int, int]) -> List[Tuple[int, int]]:
        """获取合法的后继节点"""
        x, y = s
        successors = []
        for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < self.rows and 0 <= ny < self.cols:
                if self.grid[nx, ny] == 0:
                    successors.append((nx, ny))
        return successors

    def _get_predecessors(self, s: Tuple[int, int]) -> List[Tuple[int, int]]:
        """获取前驱节点 (在无向对称网格图中与后继节点一致)"""
        return self._get_successors(s)

    def _compute_shortest_path(self):
        """
        D* Lite 算法核心的局部最短路径迭代计算循环。
        """
        while self.U:
            key_old = self.U[0][0]
            u = self.U[0][1]

            key_new = self._calculate_key(u)

            if key_old < key_new:
                # 键值因起点移动等发生变化，重新整理堆
                heapq.heapify(self.U)
            elif self.g.get(u, float('inf')) > self.rhs.get(u, float('inf')):
                # 局部一致性过高 (Overconsistent)
                self.g[u] = self.rhs[u]
                heapq.heappop(self.U)
                for pred in self._get_predecessors(u):
                    self._update_vertex(pred)
            else:
                # 局部一致性过低 (Underconsistent)
                self.g[u] = float('inf')
                heapq.heappop(self.U)
                for pred in self._get_predecessors(u):
                    self._update_vertex(pred)
                self._update_vertex(u)

    def initialize(self, start: Tuple[int, int], goal: Tuple[int, int]):
        """
        全局初始化参数与距离表格。
        """
        self.start = start
        self.goal = goal
        self.km = 0

        # 清空初始化距离映射矩阵
        for i in range(self.rows):
            for j in range(self.cols):
                self.g[(i, j)] = float('inf')
                self.rhs[(i, j)] = float('inf')

        self.rhs[goal] = 0
        self.U = [(self._calculate_key(goal), goal)]

    def plan(self, start: Tuple[int, int], goal: Tuple[int, int]) -> Optional[List[Tuple[int, int]]]:
        """
        执行 D* Lite 最短路径规划。

        Args:
            start: 起点坐标
            goal: 终点坐标

        Returns:
            规划好的路径节点列表
        """
        self.initialize(start, goal)
        self._compute_shortest_path()

        if self.g.get(start, float('inf')) == float('inf'):
            return None

        # 重建最终的最优路径
        path = [start]
        current = start
        while current != goal:
            min_cost = float('inf')
            next_node = None
            for succ in self._get_successors(current):
                cost = self.g.get(succ, float('inf')) + 1
                if cost < min_cost:
                    min_cost = cost
                    next_node = succ
            if next_node is None:
                return None
            path.append(next_node)
            current = next_node

        return path

    def update_obstacle(self, pos: Tuple[int, int], is_obstacle: bool):
        """
        当感知传感器探测到局部环境中发生障碍物变更时，执行实时增量式更新规划 ( replanning )。

        Args:
            pos: 改变的坐标栅格
            is_obstacle: 是否置为障碍物 (True 为设为障碍物，False 为通路)
        """
        new_value = 1 if is_obstacle else 0
        if self.grid[pos[0], pos[1]] != new_value:
            self.grid[pos[0], pos[1]] = new_value
            self.km += self._heuristic(self.start, pos)
            # 更新该障碍物位置周围邻居的代价值传播状态并进行重规划迭代
            for pred in self._get_predecessors(pos):
                self._update_vertex(pred)
            self._compute_shortest_path()

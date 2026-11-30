from logging import root
import math
import random
import time

from core.node import Node
from core.rollout import ROLLOUTS

class MCTS:
    def __init__(self, c_param = 1.41, mode = 'std', rollout = 'heuristic', uct_formula = 'standard', branch = 12,
                 tactics = True, final_move = 'visits', variation = 1.0 , variation_plies = 10 , q = 0.5 ,  seed = None, **rollout_kw):
        self.c_param = c_param
        self.rollout_type = rollout
        #self.uct_formula = uct_formula
        self.mode = mode
        self.rollout_name = rollout
        self._rollout = ROLLOUTS[rollout]
        self.rollout_kw = rollout_kw
        self.branch = branch
        self.tactics = tactics
        self.final_move = final_move
        self.variation = variation
        self.variation_plies = variation_plies
        self.q = q
        self.c_cur = c_param
        self.rng = random.Random(seed)
        # Thống kê của lần search gần nhất (dùng cho báo cáo / benchmark)
        self.root = None
        self.nodes_created = 0
        self.max_depth = 0
        self.elapsed = 0.0

    # def calculate_uct(self, node, parent_visits):
    #     if node.visits == 0:
    #         return float('inf')  # Ưu tiên khám phá nút chưa thăm
    #     exploitation = node.wins / node.visits
    #     # Biến thể
    #     if self.uct_formula == 'standard':
    #         exploration = self.c_param * math.sqrt(math.log(parent_visits) / node.visits)
    #     elif self.uct_formula == 'no_sqrt':
    #         # Biến thể bỏ căn bậc 2
    #         exploration = self.c_param * (math.log(parent_visits) / node.visits)
    #     elif self.uct_formula == 'no_ln':
    #         # Biến thể bỏ logarit
    #         exploration = self.c_param * math.sqrt(parent_visits / node.visits)
    #     else:
    #         exploration = self.c_param * math.sqrt(math.log(parent_visits) / node.visits)
            
    #     return exploitation + exploration

    def compute_uct(self, node):
        if node.visits == 0:
            return float('inf')
        exploitation = node.wins / node.visits
        N = node.parent.visits if node.parent else 1

        if self.mode == 'std':
            exploration = self.c_param * math.sqrt(math.log(N) / node.visits)
        elif self.mode == 'no_log':
            exploration = self.c_param * math.sqrt(N / node.visits)
        elif self.mode == 'no_sqrt':
            exploration = self.c_param * (math.log(N) / node.visits)
        elif self.mode == 'gen':
            exploration = self.c_param * math.sqrt(math.log(N)) / node.visits ** self.q    #q = 0.5 la cthuc chuan
        elif self.mode == 'anneal':
            exploration = self.c_cur * math.sqrt(math.log(N) / node.visits)    #c giam dan tu c -> c/2
        else:
            exploration = 0
        return exploitation + exploration

    def select_child(self, node):
        return max(node.children, key=self.compute_uct)

    def _ordered_moves(self, state):
        #Danh sách nước sẽ được mở rộng, nước TỐT NHẤT nằm CUỐI (để dùng pop()).
        if self.tactics:
            forced = state.forced_moves()
            if forced:
                return forced
        p = state.current_player
        cells = state.legal_cells()
        if self.branch is not None and len(cells) > self.branch:
            cells.sort(key=lambda i: state.cell_score(i, p))
            cells = cells[-self.branch:]
        return cells

    def search(self, initial_state, iterations=200, ply=None):
        t0 = time.perf_counter()
        root = Node(initial_state)
        self.root = root
        self.nodes_created = 1
        self.max_depth = 0

        root.untried = self._ordered_moves(initial_state)
        if not root.untried:
            return None
        # if len(root.untried) == 1: # chỉ có 1 nước (hoặc nước bắt buộc)
        #     self.elapsed = time.perf_counter() - t0
        #     return divmod(root.untried[0], initial_state.size)

        for i in range(iterations):
            self.c_cur = self.c_param * (1 - 0.5 * i / max(1, iterations))
            node = root
            depth = 0
            # 1. Selection: đi xuống theo UCT khi nút đã mở rộng hết
            while not node.terminal:
                if node.untried is None:
                    node.untried = self._ordered_moves(node.state)
                if node.untried:
                    break
                node = self.select_child(node)
                depth += 1

            # 2. Expansion
            if not node.terminal:
                idx = node.untried.pop()
                child = Node(node.state.play(idx), parent=node, move=idx)
                node.children.append(child)
                node = child
                depth += 1
                self.nodes_created += 1
            self.max_depth = max(self.max_depth, depth)

            # 3. Simulation (nút kết thúc rồi thì không cần mô phỏng)
            if node.terminal:
                w = node.state.check_winner()
                x_reward = 0.5 if w == 0 else (1.0 if w == 1 else 0.0)
            else:
                x_reward = self._rollout(node.state, self.rng, **self.rollout_kw)

            # 4. Backpropagation: thưởng tính theo góc nhìn người vừa đi vào từng nút
            while node is not None:
                node.visits += 1
                node.wins += x_reward if node.player_just_moved == 1 else 1.0 - x_reward
                node = node.parent

        self.elapsed = time.perf_counter() - t0
        if not root.children:
            return divmod(root.untried[-1], initial_state.size)
        if self.final_move == 'win_rate':
            best = max(root.children, key=lambda c: (c.wins / c.visits, c.visits))
        else:
            best = max(root.children, key=lambda c: (c.visits, c.wins))
        effective_ply = initial_state.move_count if ply is None else ply
        if self.variation < 1.0 and effective_ply < self.variation_plies:
            # đa dạng ở đầu ván: chọn ngẫu nhiên giữa các nước gần ngang nhau
            pool = [c for c in root.children if c.visits >= self.variation * best.visits]
            best = self.rng.choice(pool)
        return divmod(best.move, initial_state.size)

    def root_stats(self):
        n = self.root.state.size
        rows = [{"move": divmod(c.move, n), "W": c.wins, "N": c.visits, "W/N": c.wins / c.visits}
                for c in self.root.children]
        return sorted(rows, key=lambda r: -r["N"])
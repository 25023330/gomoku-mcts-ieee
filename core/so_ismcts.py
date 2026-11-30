import math
import random
import time

from core.rollout import ROLLOUTS
from games.tictactoe import BLOCKED, TicTacToeGame


class _ISNode:
    """Nút trong cây Information Set dùng chung cho SO-ISMCTS."""

    __slots__ = ("parent", "move", "children", "visits", "wins", "avail", "player_just_moved")

    def __init__(self, parent=None, move=None, player_just_moved=0):
        self.parent = parent
        self.move = move
        self.children = {}              # {move_idx: _ISNode}
        self.visits = 0                 # n_j: số lần thăm
        self.wins = 0.0                 # w_j: tổng phần thưởng theo góc nhìn player_just_moved
        self.avail = 0                  # n'_j: số lần nút khả dụng khi nút cha được thăm
        self.player_just_moved = player_just_moved


class SOISMCTS:
    """Single-Observer Information Set MCTS (một cây IS dùng chung với availability count)."""

    def __init__(
        self,
        c_param=1.41,
        mode="std",
        rollout="adv_heuristic",
        branch=12,
        tactics=True,
        final_move="visits",
        variation=1.0,
        variation_plies=10,
        q=0.5,
        determinizations=8,
        seed=None,
        **rollout_kw,
    ):
        self.c_param = c_param
        self.mode = mode
        self.rollout_type = rollout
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
        self.determinizations = max(1, int(determinizations))
        self.rng = random.Random(seed)

        self.root = None
        self.nodes_created = 0
        self.max_depth = 0
        self.elapsed = 0.0
        self.last_stats = []
        self._board_size = 10

    def compute_uct(self, node):
        if node.visits == 0:
            return float("inf")
        exploitation = node.wins / node.visits
        avail = max(1, node.avail)

        if self.mode == "std":
            exploration = self.c_param * math.sqrt(math.log(avail) / node.visits)
        elif self.mode == "no_log":
            exploration = self.c_param * math.sqrt(avail / node.visits)
        elif self.mode == "no_sqrt":
            exploration = self.c_param * (math.log(avail) / node.visits)
        elif self.mode == "gen":
            exploration = self.c_param * math.sqrt(math.log(avail)) / (node.visits ** self.q)
        elif self.mode == "anneal":
            exploration = self.c_cur * math.sqrt(math.log(avail) / node.visits)
        else:
            exploration = 0.0
        return exploitation + exploration

    def _ordered_moves(self, state):
        # Danh sách nước ứng viên, nước tốt nhất nằm cuối.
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

    def _prepare_info_set(self, obs_state, unknown_occupied):
        n = obs_state.size
        seen_positions = [
            (i, v) for i, v in enumerate(obs_state.cells) if v in (1, -1)
        ]
        # Các ô được trọng tài báo "đã bị chiếm" nhưng hiện không nhìn thấy màu trên obs_state.
        # Hỗ trợ cả view(include_known=False) (cells[idx]==0) lẫn view(include_known=True) (cells[idx]==BLOCKED).
        ambiguous = [
            idx for idx in dict.fromkeys(unknown_occupied)
            if 0 <= idx < n * n and obs_state.cells[idx] not in (1, -1)
        ]
        ambiguous_set = set(ambiguous)
        perm_blocked = frozenset(b for b in obs_state.blocked if b not in ambiguous_set)

        x_seen = sum(1 for _, v in seen_positions if v == 1)
        o_seen = sum(1 for _, v in seen_positions if v == -1)
        total_known = x_seen + o_seen + len(ambiguous)

        # X đi trước nên tới lượt X: số quân X ≈ O; tới lượt O: số quân X ≈ O + 1.
        if obs_state.current_player == 1:
            target_x = total_known // 2
        else:
            target_x = (total_known + 1) // 2
        target_o = total_known - target_x

        need_x = max(0, target_x - x_seen)
        need_o = max(0, target_o - o_seen)
        return seen_positions, ambiguous, perm_blocked, need_x, need_o

    def _sample_determinization(self, obs_state, seen_positions, ambiguous, perm_blocked, need_x, need_o):
        if not ambiguous:
            return obs_state.copy()

        n = obs_state.size
        me = obs_state.current_player

        # Thử lấy mẫu trạng thái nhất quán (chưa kết thúc, vì ván thật đang tới lượt mình).
        span = getattr(obs_state, "open_center_span", 0)
        for _ in range(8):
            det = TicTacToeGame(
                n, obs_state.win_chain, obs_state.radius,
                blocked=perm_blocked, open_center_span=span,
            )
            pool = list(ambiguous)
            self.rng.shuffle(pool)

            rem_x, rem_o = need_x, need_o
            for idx in pool:
                total_rem = rem_x + rem_o
                if total_rem > 0:
                    if self.rng.random() < (rem_x / total_rem):
                        color = 1
                        rem_x -= 1
                    else:
                        color = -1
                        rem_o -= 1
                else:
                    color = 1 if self.rng.random() < 0.5 else -1
                det.current_player = color
                det.place(idx)

            for idx, color in seen_positions:
                det.current_player = color
                det.place(idx)

            det.current_player = me
            if not det.is_terminal():
                return det

        # Dự phòng: nếu mọi cách gán màu đều tạo chuỗi thắng giả, giữ các ô ambiguous như vật cản.
        det = TicTacToeGame(
            n, obs_state.win_chain, obs_state.radius,
            blocked=perm_blocked | frozenset(ambiguous), open_center_span=span,
        )
        for idx, color in seen_positions:
            det.current_player = color
            det.place(idx)
        det.current_player = me
        return det

    def _build_determinization(self, obs_state, unknown_occupied=()):
        seen_positions, ambiguous, perm_blocked, need_x, need_o = self._prepare_info_set(
            obs_state, unknown_occupied
        )
        return self._sample_determinization(
            obs_state, seen_positions, ambiguous, perm_blocked, need_x, need_o
        )

    def search(self, initial_state, iterations=200, unknown_occupied=()):
        t0 = time.perf_counter()
        n = initial_state.size
        self._board_size = n

        seen_positions, ambiguous, perm_blocked, need_x, need_o = self._prepare_info_set(
            initial_state, unknown_occupied
        )
        ambiguous_set = set(ambiguous)

        root = _ISNode(parent=None, move=None, player_just_moved=-initial_state.current_player)
        self.root = root
        self.nodes_created = 1
        self.max_depth = 0

        legal_non_ambig = [
            i for i, v in enumerate(initial_state.cells)
            if v == 0 and i not in ambiguous_set
        ]
        if not legal_non_ambig:
            self.elapsed = time.perf_counter() - t0
            self.last_stats = []
            return None

        for i in range(iterations):
            self.c_cur = self.c_param * (1.0 - 0.5 * i / max(1, iterations))
            det = self._sample_determinization(
                initial_state, seen_positions, ambiguous, perm_blocked, need_x, need_o
            )
            node = root
            depth = 0

            # 1. Selection & 2. Expansion trên cây Information Set dùng chung
            while not det.is_terminal():
                moves = self._ordered_moves(det)
                if not moves:
                    break

                untried = [m for m in moves if m not in node.children]
                if untried:
                    move = untried[-1]
                    for m in moves:
                        child_m = node.children.get(m)
                        if child_m is not None:
                            child_m.avail += 1
                    det.place(move)
                    child = _ISNode(
                        parent=node,
                        move=move,
                        player_just_moved=-det.current_player,
                    )
                    child.avail = 1
                    node.children[move] = child
                    node = child
                    depth += 1
                    self.nodes_created += 1
                    break

                compat = [node.children[m] for m in moves]
                for c in compat:
                    c.avail += 1
                node = max(compat, key=self.compute_uct)
                det.place(node.move)
                depth += 1

            self.max_depth = max(self.max_depth, depth)

            # 3. Simulation
            if det.is_terminal():
                w = det.check_winner()
                x_reward = 0.5 if w == 0 else (1.0 if w == 1 else 0.0)
            else:
                x_reward = self._rollout(det, self.rng, **self.rollout_kw)

            # 4. Backpropagation
            while node is not None:
                node.visits += 1
                node.wins += x_reward if node.player_just_moved == 1 else 1.0 - x_reward
                node = node.parent

        self.elapsed = time.perf_counter() - t0

        children = list(root.children.values())
        if not children:
            chosen = self.rng.choice(legal_non_ambig)
            self.last_stats = []
            return divmod(chosen, n)

        if self.final_move == "win_rate":
            best = max(children, key=lambda c: (c.wins / c.visits, c.visits))
        else:
            best = max(children, key=lambda c: (c.visits, c.wins))

        if self.variation < 1.0 and initial_state.move_count < self.variation_plies:
            if self.final_move == "win_rate":
                best_metric = best.wins / best.visits
                pool = [c for c in children if (c.wins / c.visits) >= self.variation * best_metric]
            else:
                pool = [c for c in children if c.visits >= self.variation * best.visits]
            if pool:
                best = self.rng.choice(pool)

        self.last_stats = self.root_stats()
        return divmod(best.move, n)

    def root_stats(self):
        if self.root is None:
            return []
        n = self._board_size
        rows = [
            {
                "move": divmod(c.move, n),
                "W": c.wins,
                "N": c.visits,
                "W/N": c.wins / c.visits if c.visits else 0.0,
                "avail": c.avail,
            }
            for c in self.root.children.values()
        ]
        return sorted(rows, key=lambda r: (-r["N"], -r["W/N"]))

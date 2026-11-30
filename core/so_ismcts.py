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


def _would_win(det, idx, color):
    """Kiểm tra nhanh O(win_of[idx]) xem đặt quân `color` tại `idx` có tạo chuỗi thắng ngay không."""
    k1 = det.win_chain - 1
    mine, theirs = (det.cx, det.co) if color == 1 else (det.co, det.cx)
    for w in det._win_of[idx]:
        if mine[w] == k1 and theirs[w] == 0:
            return True
    return False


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
        seed=None,
        frontier_prob=0.85,
        determinizations=None,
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
        self.frontier_prob = max(0.0, min(1.0, float(frontier_prob)))
        # Giữ lại tham số determinizations để tương thích ngược (SO-ISMCTS lấy mẫu mới mỗi iteration).
        self.determinizations = determinizations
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

    def _prepare_info_set(self, obs_state, unknown_occupied, hidden_count=None):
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

        span = getattr(obs_state, "open_center_span", 0)
        base_state = TicTacToeGame(
            n, obs_state.win_chain, obs_state.radius,
            blocked=perm_blocked, open_center_span=span,
        )
        for idx, color in seen_positions:
            base_state.current_player = color
            base_state.place(idx)
        base_state.current_player = obs_state.current_player

        occupied_known = {idx for idx, _ in seen_positions} | ambiguous_set | perm_blocked
        empty_cells = tuple(i for i in range(n * n) if i not in occupied_known)

        if hidden_count is None:
            unlocated_count = 0
        else:
            unlocated_count = max(0, int(hidden_count) - len(ambiguous))
            # Luôn chừa ít nhất 1 ô trống để trạng thái determinization còn nước đi hợp lệ.
            unlocated_count = min(unlocated_count, max(0, len(empty_cells) - 1))

        total_hidden = len(ambiguous) + unlocated_count
        x_seen = sum(1 for _, v in seen_positions if v == 1)
        o_seen = sum(1 for _, v in seen_positions if v == -1)
        total_board = x_seen + o_seen + total_hidden

        if total_board == 1:
            # Bàn chỉ có đúng 1 quân: X luôn đi trước nên quân duy nhất chắc chắn là X.
            p_x = 1.0
        else:
            # Ước lượng xác suất màu X của mỗi quân ẩn với làm mượt Laplace (+0.5)
            # để tránh sập xác suất về 0%/100% khi bị mất lượt hoặc chỉ có 1-2 ô ambiguous.
            if obs_state.current_player == 1:
                target_x = total_board // 2
            else:
                target_x = (total_board + 1) // 2
            target_o = total_board - target_x
            exp_x = max(0, target_x - x_seen)
            exp_o = max(0, target_o - o_seen)
            p_x = (exp_x + 0.5) / (exp_x + exp_o + 1.0)

        # Vùng ưu tiên đặt các quân ẩn chưa rõ vị trí: lân cận radius-2 quanh quân đã thấy/va chạm,
        # hoặc vùng trung tâm 4x4 khi bàn quan sát hoàn toàn trống (đầu ván hidden).
        base_frontier = set()
        if unlocated_count > 0 and empty_cells:
            empty_set = set(empty_cells)
            anchors = [idx for idx, _ in seen_positions] + ambiguous
            if anchors and base_state._neigh is not None:
                neigh = base_state._neigh
                for a in anchors:
                    for nb in neigh[a]:
                        if nb in empty_set:
                            base_frontier.add(nb)
            elif not anchors:
                mid = n // 2
                lo = max(0, mid - 2)
                hi = min(n, mid + 2)
                for r in range(lo, hi):
                    for c in range(lo, hi):
                        idx = r * n + c
                        if idx in empty_set:
                            base_frontier.add(idx)

        return (
            base_state,
            seen_positions,
            ambiguous,
            perm_blocked,
            empty_cells,
            frozenset(base_frontier),
            unlocated_count,
            p_x,
        )

    def _sample_determinization(
        self,
        obs_state,
        base_state,
        seen_positions,
        ambiguous,
        perm_blocked,
        empty_cells,
        base_frontier,
        unlocated_count,
        p_x,
    ):
        if not ambiguous and unlocated_count == 0:
            return base_state.copy()

        n = obs_state.size
        me = obs_state.current_player
        span = getattr(obs_state, "open_center_span", 0)
        rng = self.rng

        det = base_state.copy()
        blocked_ambig = []

        # 1. Gán màu ngẫu nhiên cho các ô đã va chạm (đã biết vị trí, chưa rõ màu).
        if ambiguous:
            pool = list(ambiguous)
            rng.shuffle(pool)
            for idx in pool:
                color = 1 if rng.random() < p_x else -1
                if not _would_win(det, idx, color):
                    det.current_player = color
                    det.place(idx)
                elif not _would_win(det, idx, -color):
                    det.current_player = -color
                    det.place(idx)
                else:
                    # Cả 2 màu đều tạo chuỗi thắng giả trên ô này -> giữ như vật cản.
                    blocked_ambig.append(idx)

        if blocked_ambig:
            # Dựng lại trạng thái với các ô ambiguous xung đột thành BLOCKED, giữ lại các ô ambiguous hợp lệ đã đặt.
            placed_ambig = [
                (idx, det.cells[idx])
                for idx in ambiguous
                if det.cells[idx] in (1, -1)
            ]
            det = TicTacToeGame(
                n, obs_state.win_chain, obs_state.radius,
                blocked=perm_blocked | frozenset(blocked_ambig),
                open_center_span=span,
            )
            for idx, color in seen_positions:
                det.current_player = color
                det.place(idx)
            for idx, color in placed_ambig:
                det.current_player = color
                det.place(idx)

        # 2. Lấy mẫu vị trí & màu cho các quân ẩn chưa từng va chạm (memory / hidden).
        if unlocated_count > 0 and empty_cells:
            rem_list = list(empty_cells)
            rem_pos = {idx: i for i, idx in enumerate(rem_list)}
            fr_list = list(base_frontier)
            fr_pos = {idx: i for i, idx in enumerate(fr_list)}
            neigh = det._neigh
            f_prob = self.frontier_prob

            def _swap_remove(lst, pos_map, item):
                pos = pos_map.pop(item, None)
                if pos is None:
                    return
                last = lst.pop()
                if pos < len(lst):
                    lst[pos] = last
                    pos_map[last] = pos

            for _ in range(unlocated_count):
                if len(rem_list) <= 1:
                    break
                color = 1 if rng.random() < p_x else -1
                placed_idx = None

                for _attempt in range(6):
                    if fr_list and rng.random() < f_prob:
                        idx = fr_list[int(rng.random() * len(fr_list))]
                    else:
                        idx = rem_list[int(rng.random() * len(rem_list))]
                    if not _would_win(det, idx, color):
                        det.current_player = color
                        det.place(idx)
                        placed_idx = idx
                        break
                    if not _would_win(det, idx, -color):
                        det.current_player = -color
                        det.place(idx)
                        placed_idx = idx
                        break

                if placed_idx is not None:
                    _swap_remove(rem_list, rem_pos, placed_idx)
                    _swap_remove(fr_list, fr_pos, placed_idx)
                    if neigh is not None:
                        for nb in neigh[placed_idx]:
                            if nb in rem_pos and nb not in fr_pos:
                                fr_pos[nb] = len(fr_list)
                                fr_list.append(nb)

        det.current_player = me
        if not det.is_terminal():
            return det

        # Dự phòng an toàn nếu vì lý do nào đó trạng thái vẫn kết thúc.
        fallback = TicTacToeGame(
            n, obs_state.win_chain, obs_state.radius,
            blocked=perm_blocked | frozenset(ambiguous),
            open_center_span=span,
        )
        for idx, color in seen_positions:
            fallback.current_player = color
            fallback.place(idx)
        fallback.current_player = me
        return fallback

    def _build_determinization(self, obs_state, unknown_occupied=(), hidden_count=None):
        prepared = self._prepare_info_set(obs_state, unknown_occupied, hidden_count=hidden_count)
        return self._sample_determinization(obs_state, *prepared)

    def search(self, initial_state, iterations=200, unknown_occupied=(), hidden_count=None, ply=None):
        t0 = time.perf_counter()
        n = initial_state.size
        self._board_size = n

        prepared = self._prepare_info_set(initial_state, unknown_occupied, hidden_count=hidden_count)
        _, _, ambiguous, _, _, _, unlocated_count, _ = prepared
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
            det = self._sample_determinization(initial_state, *prepared)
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
                # Đánh giá UCT trước khi tăng avail của lượt hiện tại (chuẩn Cowling et al., 2012).
                node = max(compat, key=self.compute_uct)
                for c in compat:
                    c.avail += 1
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

        if ply is not None:
            effective_ply = ply
        elif hidden_count is not None:
            effective_ply = initial_state.move_count + max(0, int(hidden_count))
        else:
            effective_ply = initial_state.move_count + len(ambiguous) + unlocated_count

        if self.variation < 1.0 and effective_ply < self.variation_plies:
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

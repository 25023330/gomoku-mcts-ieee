import random
import time
from collections import defaultdict

from core.mcts import MCTS
from games.tictactoe import BLOCKED, TicTacToeGame

class SOISMCTS:
    #Single-Observer Information Set MCTS cho trạng thái quan sát một phần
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
        self.rollout_name = rollout
        self.rollout_kw = rollout_kw
        self.branch = branch
        self.tactics = tactics
        self.final_move = final_move
        self.variation = variation
        self.variation_plies = variation_plies
        self.q = q
        self.determinizations = max(1, int(determinizations))
        self.rng = random.Random(seed)

        self.nodes_created = 0
        self.max_depth = 0
        self.elapsed = 0.0
        self.last_stats = []

    def _build_determinization(self, obs_state, unknown_occupied=()):
        det = obs_state.copy()
        me = obs_state.current_player
        opp = -me
        n = det.size

        # Đếm số quân X (1) và O (-1) đang hiển thị rõ trên view
        x_seen = sum(1 for v in obs_state.cells if v == 1)
        o_seen = sum(1 for v in obs_state.cells if v == -1)

        # Các ô được đánh dấu BLOCKED trên view nhưng nằm trong unknown_occupied
        # thực chất là ô có quân (chưa rõ màu), không phải hố cấm vĩnh viễn.
        ambiguous = [
            idx for idx in unknown_occupied
            if 0 <= idx < n * n and obs_state.cells[idx] == BLOCKED and idx not in obs_state.blocked
        ]

        if ambiguous:
            # Ước lượng số quân mỗi bên đã đi dựa trên số quân thấy được + số ô mờ
            # Nếu đang tới lượt `me`, tổng số quân đã đi thường gần cân bằng hoặc hơn 1 quân nếu me=O
            total_known_stones = x_seen + o_seen + len(ambiguous)
            target_x = total_known_stones // 2 + (total_known_stones % 2)
            target_o = total_known_stones - target_x

            need_x = max(0, target_x - x_seen)
            need_o = max(0, target_o - o_seen)

            # Tái tạo lại bảng cells/cx/co/score sạch cho det nếu có ô ambiguous
            det.cells = [0] * (n * n)
            for b in obs_state.blocked:
                det.cells[b] = BLOCKED
            det.cx = [0] * len(det._windows)
            det.co = [0] * len(det._windows)
            det.cand = set()
            det.score = 0
            det.move_count = 0
            det._winner = None

            # Đặt lại các quân đã thấy rõ
            seen_positions = [
                (i, v) for i, v in enumerate(obs_state.cells) if v in (1, -1)
            ]
            # Gán quân cho các ô ambiguous trước rồi đặt lại các quân rõ
            pool = list(ambiguous)
            self.rng.shuffle(pool)
            assignments = []
            for idx in pool:
                if need_o > 0 and (need_x == 0 or self.rng.random() < 0.75):
                    assignments.append((idx, opp if need_o > 0 else me))
                    need_o -= 1
                elif need_x > 0:
                    assignments.append((idx, me if need_x > 0 else opp))
                    need_x -= 1
                else:
                    assignments.append((idx, opp))

            for idx, color in assignments + seen_positions:
                det.current_player = color
                det.place(idx)

            det.current_player = me

        return det

    def _make_sub_mcts(self):
        sub_seed = self.rng.randrange(10**9)
        return MCTS(
            c_param=self.c_param,
            mode=self.mode,
            rollout=self.rollout_name,
            branch=self.branch,
            tactics=self.tactics,
            final_move=self.final_move,
            variation=self.variation,
            variation_plies=self.variation_plies,
            q=self.q,
            seed=sub_seed,
            **self.rollout_kw,
        )

    def search(self, initial_state, iterations=200, unknown_occupied=()):
        t0 = time.perf_counter()
        legal_init = initial_state.legal_cells()
        if not legal_init:
            self.elapsed = time.perf_counter() - t0
            return None

        # Nước ép buộc (thắng ngay / chặn thắng ngay) ưu tiên xử lý ngay nếu bật tactics
        if self.tactics:
            forced = initial_state.forced_moves()
            if forced:
                self.elapsed = time.perf_counter() - t0
                self.last_stats = [{"move": divmod(forced[0], initial_state.size), "W": 1.0, "N": 1, "avail": 1, "score": 1.0}]
                return divmod(forced[0], initial_state.size)

        d_count = min(self.determinizations, max(1, iterations))
        base_iters = iterations // d_count
        rem_iters = iterations % d_count

        agg_visits = defaultdict(int)
        agg_wins = defaultdict(float)
        agg_avail = defaultdict(int)

        self.nodes_created = 0
        self.max_depth = 0

        for d_idx in range(d_count):
            iters_here = base_iters + (1 if d_idx < rem_iters else 0)
            if iters_here <= 0:
                continue

            det = self._build_determinization(initial_state, unknown_occupied=unknown_occupied)
            if det.is_terminal():
                continue

            avail_moves = det.legal_cells()
            for mv in avail_moves:
                agg_avail[mv] += 1

            sub_bot = self._make_sub_mcts()
            sub_bot.search(det, iterations=iters_here)

            self.nodes_created += sub_bot.nodes_created
            self.max_depth = max(self.max_depth, sub_bot.max_depth)

            if sub_bot.root is not None:
                for child in sub_bot.root.children:
                    mv = child.move
                    agg_visits[mv] += child.visits
                    agg_wins[mv] += child.wins

        self.elapsed = time.perf_counter() - t0

        if not agg_visits:
            chosen = self.rng.choice(legal_init)
            return divmod(chosen, initial_state.size)

        # Chuẩn hóa điểm theo độ khả dụng (avail) để không bị thiên vị nước chỉ xuất hiện ít determinization
        scored = []
        for mv, n_vis in agg_visits.items():
            w_sum = agg_wins[mv]
            n_av = max(1, agg_avail[mv])
            avg_visits = n_vis / n_av
            win_rate = w_sum / max(1, n_vis)
            scored.append((mv, w_sum, n_vis, n_av, avg_visits, win_rate))

        if self.final_move == "win_rate":
            best_item = max(scored, key=lambda item: (item[5], item[4], item[2]))
        else:
            best_item = max(scored, key=lambda item: (item[4], item[5], item[2]))

        best_move = best_item[0]

        if self.variation < 1.0 and initial_state.move_count < self.variation_plies:
            best_metric = best_item[5] if self.final_move == "win_rate" else best_item[4]
            pool = [
                item[0]
                for item in scored
                if (item[5] if self.final_move == "win_rate" else item[4]) >= self.variation * best_metric
            ]
            if pool:
                best_move = self.rng.choice(pool)

        n = initial_state.size
        self.last_stats = sorted(
            [
                {
                    "move": divmod(mv, n),
                    "W": round(w_sum, 3),
                    "N": n_vis,
                    "avail": n_av,
                    "avg_N": round(avg_v, 2),
                    "W/N": round(wr, 3),
                }
                for mv, w_sum, n_vis, n_av, avg_v, wr in scored
            ],
            key=lambda r: (-r["avg_N"], -r["W/N"]),
        )
        return divmod(best_move, n)
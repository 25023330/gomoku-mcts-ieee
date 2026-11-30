import random
import unittest

from games.tictactoe import TicTacToeGame, BLOCKED
from core.mcts import MCTS
from core.minimax import MinimaxAlphaBeta
from core.rollout import ROLLOUTS
from core.so_ismcts import SOISMCTS
from variants.modes import Match, MODES, random_blocked_cells


class BlockedEngineTest(unittest.TestCase):
    def test_blocked_cells_never_legal(self):
        blocked = {0, 11, 55, 99}
        g = TicTacToeGame(10, 5, blocked=blocked)
        for b in blocked:
            self.assertEqual(g.cells[b], BLOCKED)
        rng = random.Random(0)
        while not g.is_terminal():
            legal = g.legal_cells()
            self.assertTrue(legal)
            self.assertFalse(set(legal) & blocked)
            g = g.play(rng.choice(legal))
        for b in blocked:
            self.assertEqual(g.cells[b], BLOCKED)

    def test_no_window_contains_blocked_cell(self):
        g = TicTacToeGame(10, 5, blocked={44, 45})
        for w in g._windows:
            self.assertFalse({44, 45} & set(w))
        self.assertLess(len(g._windows), 192)

    def test_cannot_play_blocked(self):
        g = TicTacToeGame(10, 5, blocked={3})
        with self.assertRaises(ValueError):
            g.play(3)

    def test_full_board_is_draw_even_with_blocked(self):
        g = TicTacToeGame(3, 3, radius=None, blocked={4})   # 8 ô chơi được
        self.assertEqual(g._playable, 8)
        for idx in (0, 1, 2, 5, 3, 6, 7, 8):    # thứ tự không tạo chuỗi 3 vì ô giữa bị cấm và các hàng/cột bị gãy
            if g.is_terminal():
                break
            g = g.play(idx)
        self.assertTrue(g.is_terminal())

    def test_first_move_when_center_blocked(self):
        g = TicTacToeGame(10, 5, blocked={55})
        (m,) = g.legal_cells()
        self.assertNotEqual(m, 55)

    def test_original_behaviour_unchanged(self):
        plain = TicTacToeGame(3, 3, radius=None)
        ab = MinimaxAlphaBeta(9, heuristics=False)
        ab.search(plain)
        self.assertEqual(ab.nodes, 20866)       # số nút ghi trong README


class MatchTest(unittest.TestCase):
    def test_random_blocked_differs_and_keeps_center(self):
        rng = random.Random(1)
        sets = [random_blocked_cells(10, 6, rng) for _ in range(20)]
        self.assertGreater(len(set(sets)), 15)
        for s in sets:
            self.assertEqual(len(s), 6)
            for r in range(4, 7):
                for c in range(4, 7):
                    self.assertNotIn(r * 10 + c, s)

    def test_new_match_new_blocked(self):
        rng = random.Random()
        a = Match("blocked", 8, rng=rng).game.blocked
        b = Match("blocked", 8, rng=rng).game.blocked
        self.assertEqual(len(a), 8)
        self.assertNotEqual(a, b)

    def test_memory_forgets_old_moves_but_stones_remain(self):
        m = Match("memory", 2, rng=random.Random(0))
        for mv in [(5, 5), (5, 6), (6, 5), (6, 6), (4, 4)]:
            m.apply(m.game.current_player, mv)
        view = m.view(1)
        self.assertEqual(view.move_count, 2)             # chỉ nhớ 2 nước cuối
        self.assertEqual(m.game.move_count, 5)           # bàn thật đủ 5 quân
        self.assertEqual(len(m.hidden_cells(1)), 3)

    def test_lost_turn_and_learning(self):
        m = Match("memory", 2, rng=random.Random(0))
        for mv in [(5, 5), (5, 6), (6, 5), (6, 6)]:
            m.apply(m.game.current_player, mv)
        p = m.game.current_player
        self.assertEqual(m.apply(p, (5, 5)), "lost")     # (5,5) đã quên
        self.assertEqual(m.lost_turns[p], 1)
        self.assertEqual(m.game.current_player, -p)      # lượt chuyển sang đối thủ
        self.assertEqual(m.game.move_count, 4)           # không có quân mới
        view = m.view(p)
        self.assertEqual(view.cells[55], BLOCKED)        # đã biết ô này có quân
        self.assertNotIn(55, view.legal_cells())

    def test_hidden_hides_only_opponent_recent(self):
        m = Match("hidden", 1, rng=random.Random(0))
        for mv in [(5, 5), (5, 6), (6, 5), (6, 6)]:       # X, O, X, O
            m.apply(m.game.current_player, mv)
        vx = m.view(1)                                   # X thấy: X,O,X ; thiếu nước O cuối (6,6)
        self.assertEqual(vx.cells[66], 0)
        self.assertEqual(vx.cells[56], -1)
        self.assertEqual(vx.cells[55], 1)
        self.assertIn(66, m.hidden_cells(1))

    def test_ai_games_always_finish_all_modes(self):
        for mode in MODES:
            for seed in range(3):
                m = Match(mode, rng=random.Random(seed))
                bots = {1: MCTS(rollout="random", seed=seed), -1: MinimaxAlphaBeta(max_depth=2)}
                steps = 0
                while not m.game.is_terminal() and steps < 400:
                    p = m.game.current_player
                    v = m.view(p)
                    mv = bots[p].search(v, iterations=30) if p == 1 else bots[p].search(v)
                    self.assertIsNotNone(mv)
                    if mode == "blocked":
                        self.assertNotIn(mv[0] * 10 + mv[1], m.game.blocked)
                    m.apply(p, mv)
                    steps += 1
                self.assertTrue(m.game.is_terminal(), (mode, seed))

    def test_winning_line(self):
        m = Match("basic", rng=random.Random(0))
        for mv in [(5, 2), (0, 0), (5, 3), (0, 1), (5, 4), (0, 2), (5, 5), (0, 3), (5, 6)]:
            m.apply(m.game.current_player, mv)
        self.assertEqual(m.winning_line(), [(5, 2), (5, 3), (5, 4), (5, 5), (5, 6)])

    def test_blocked_excludes_16_center_cells(self):
        rng = random.Random(7)
        for _ in range(30):
            s = random_blocked_cells(10, 10, rng)
            self.assertEqual(len(s), 10)
            for r in range(3, 7):
                for c in range(3, 7):
                    self.assertNotIn(r * 10 + c, s)

    def test_hidden_hides_n_recent_plies_both_sides_up_to_10(self):
        m = Match("hidden", 10, rng=random.Random(0))
        self.assertEqual(m.param, 10)
        moves = [(r, c) for r in range(2) for c in range(6)]   # 12 nước (6 X, 6 O)
        for mv in moves:
            m.apply(m.game.current_player, mv)
        vx = m.view(1, include_known=False)
        self.assertEqual(vx.move_count, 2)                     # chỉ còn thấy 2 nước đầu tiên
        self.assertEqual(len(m.hidden_cells(1)), 10)

    def test_view_include_known_toggle(self):
        m = Match("memory", 2, rng=random.Random(0))
        for mv in [(5, 5), (5, 6), (6, 5), (6, 6)]:
            m.apply(m.game.current_player, mv)
        p = m.game.current_player
        self.assertEqual(m.apply(p, (5, 5)), "lost")
        v_raw = m.view(p, include_known=False)
        v_known = m.view(p, include_known=True)
        self.assertEqual(v_raw.cells[55], 0)
        self.assertEqual(v_known.cells[55], BLOCKED)

    def test_imin_empty_view_opens_16_center_cells(self):
        m = Match("hidden", 5, rng=random.Random(0))
        m.apply(1, (5, 5))
        v = m.view(-1, include_known=False)
        self.assertEqual(v.move_count, 0)
        expected = {r * 10 + c for r in range(3, 7) for c in range(3, 7)}
        self.assertEqual(set(v.legal_cells()), expected)
        # Môi trường basic vẫn giữ 1 ô trung tâm ở nước đầu
        m_basic = Match("basic", rng=random.Random(0))
        self.assertEqual(len(m_basic.view(1).legal_cells()), 1)


class SOISMCTSTest(unittest.TestCase):
    def test_determinization_runs_and_never_picks_known_occupied(self):
        m = Match("memory", 2, rng=random.Random(0))
        for mv in [(5, 5), (5, 6), (6, 5), (6, 6)]:
            m.apply(m.game.current_player, mv)
        p = m.game.current_player
        self.assertEqual(m.apply(p, (5, 5)), "lost")
        # Cho đối thủ đi 1 nước hợp lệ để quay lại lượt p
        m.apply(m.game.current_player, (4, 4))

        for include_known in (False, True):
            obs = m.view(p, include_known=include_known)
            bot = SOISMCTS(c_param=0.5, rollout="adv_heuristic", seed=42)
            det = bot._build_determinization(obs, unknown_occupied=tuple(m.known[p]))
            self.assertIn(det.cells[55], (1, -1))
            mv = bot.search(obs, iterations=60, unknown_occupied=tuple(m.known[p]))
            self.assertIsNotNone(mv)
            self.assertNotEqual(mv, (5, 5))
            self.assertEqual(bot.root.visits, 60)
            self.assertTrue(bot.root_stats())

    def test_determinization_color_balance_for_o_turn(self):
        g = TicTacToeGame(10, 5)
        g.current_player = -1  # lượt O, trên bàn có 0 quân thấy được, 1 ô ambiguous -> phải là X (1)
        bot = SOISMCTS(seed=1)
        det = bot._build_determinization(g, unknown_occupied=(55,))
        self.assertEqual(det.cells[55], 1)
        self.assertEqual(det.current_player, -1)

    def test_adv_random_rollout_works_with_mcts_and_soismcts(self):
        g = TicTacToeGame(10, 5).make_move((5, 5))
        reward = ROLLOUTS["adv_random"](g, seed=123)
        self.assertIn(reward, (0.0, 0.5, 1.0))
        m1 = MCTS(rollout="adv_random", seed=1)
        m2 = SOISMCTS(rollout="adv_random", seed=1)
        self.assertIsNotNone(m1.search(g, iterations=25))
        self.assertIsNotNone(m2.search(g, iterations=25))

    def test_single_ambiguous_samples_both_colors_on_multi_stone_board(self):
        g = TicTacToeGame(10, 5).make_move((5, 5)).make_move((5, 6))
        bot = SOISMCTS(seed=42)
        colors = {bot._build_determinization(g, unknown_occupied=(44,)).cells[44] for _ in range(40)}
        self.assertEqual(colors, {1, -1})

    def test_unlocated_hidden_stones_are_sampled_even_without_collisions(self):
        m = Match("hidden", 5, rng=random.Random(0))
        for mv in [(5, 5), (5, 6), (4, 5), (6, 6), (4, 4)]:
            m.apply(m.game.current_player, mv)
        p = m.game.current_player
        obs = m.view(p, include_known=False)
        self.assertEqual(obs.move_count, 0)
        self.assertEqual(len(m.hidden_cells(p)), 5)

        bot = SOISMCTS(rollout="adv_heuristic", seed=7)
        boards = set()
        for _ in range(25):
            det = bot._build_determinization(obs, unknown_occupied=(), hidden_count=5)
            self.assertFalse(det.is_terminal())
            self.assertEqual(det.move_count, 5)
            boards.add(tuple(det.cells))
        self.assertGreater(len(boards), 10)

        mv = bot.search(obs, iterations=60, unknown_occupied=(), hidden_count=5, ply=m.game.move_count)
        self.assertIsNotNone(mv)
        self.assertEqual(bot.root.visits, 60)

    def test_terminal_conflict_ambiguous_falls_back_to_blocked(self):
        g = TicTacToeGame(10, 5)
        for pos in [(5, 0), (5, 1), (5, 3), (5, 4)]:
            g.current_player = 1
            g.place(pos[0] * 10 + pos[1])
        for pos in [(3, 2), (4, 2), (6, 2), (7, 2)]:
            g.current_player = -1
            g.place(pos[0] * 10 + pos[1])
        g.current_player = 1
        bot = SOISMCTS(seed=1)
        det = bot._build_determinization(g, unknown_occupied=(52,))
        self.assertFalse(det.is_terminal())
        self.assertEqual(det.cells[52], BLOCKED)
        mv = bot.search(g, iterations=40, unknown_occupied=(52,))
        self.assertIsNotNone(mv)
        self.assertNotEqual(mv, (5, 2))

    def test_variation_respects_real_ply_in_memory_mode(self):
        m = Match("memory", 5, rng=random.Random(0))
        coords = [(r, c) for r in range(2, 8) for c in range(2, 8)][:14]
        for mv in coords:
            if not m.game.is_terminal():
                m.apply(m.game.current_player, mv)
        p = m.game.current_player
        obs = m.view(p, include_known=False)
        self.assertLess(obs.move_count, 10)
        self.assertGreaterEqual(m.game.move_count, 10)

        bot = SOISMCTS(variation=0.5, variation_plies=10, seed=1)
        mv = bot.search(obs, iterations=40, unknown_occupied=(), hidden_count=len(m.hidden_cells(p)), ply=m.game.move_count)
        top_move = bot.root_stats()[0]["move"]
        self.assertEqual(mv, top_move)

    def test_phase1_elo_chart_title_vs_minimax(self):
        try:
            import pandas as pd
            import plot_variants as pv
        except ModuleNotFoundError:
            self.skipTest("pandas/matplotlib chưa cài trong môi trường test hiện tại")

        import tempfile
        from pathlib import Path

        matches_p1 = pd.DataFrame([
            {"mode": "basic", "param": 0, "c": 0.5, "minimax_depth": 2, "iterations": 100,
             "agent_x": "uct_std", "agent_o": "minimax", "winner": 1},
            {"mode": "basic", "param": 0, "c": 0.5, "minimax_depth": 2, "iterations": 100,
             "agent_x": "minimax", "agent_o": "uct_no_log", "winner": -1},
        ])
        elo_p1 = pv.build_elo_summary(matches_p1)
        with tempfile.TemporaryDirectory() as tmp:
            mode = pv.detect_match_mode(Path(tmp), matches_p1)
            self.assertEqual(mode, "vs_minimax")
            self.assertEqual(
                pv.elo_chart_title(elo_p1, match_mode=mode),
                "Post-hoc Elo Rating (cùng đấu với Minimax)",
            )

        matches_rr = pd.DataFrame([
            {"mode": "basic", "param": 0, "c": 0.5, "minimax_depth": 2, "iterations": 100,
             "agent_x": "mcts_adv_heuristic", "agent_o": "mcts_eval", "winner": 1},
            {"mode": "basic", "param": 0, "c": 0.5, "minimax_depth": 2, "iterations": 100,
             "agent_x": "mcts_eval", "agent_o": "mcts_adv_heuristic", "winner": -1},
        ])
        elo_rr = pv.build_elo_summary(matches_rr)
        with tempfile.TemporaryDirectory() as tmp:
            mode_rr = pv.detect_match_mode(Path(tmp), matches_rr)
            self.assertEqual(mode_rr, "round_robin")
            self.assertEqual(
                pv.elo_chart_title(elo_rr, match_mode=mode_rr),
                "Post-hoc Elo Rating (Round-robin)",
            )


if __name__ == "__main__":
    unittest.main()

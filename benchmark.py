import argparse
import csv
import itertools
import random
import time
from pathlib import Path

from games.tictactoe import TicTacToeGame
from core.minimax import MinimaxAlphaBeta
from core.mcts import MCTS


def make_ai(kind, depth, seed):
    if kind == "mcts_random":
        return MCTS(c_param=0.5, rollout="random", variation=0.8, seed=seed)
    elif kind == "mcts_heuristic":
        return MCTS(c_param=0.5, rollout="heuristic", variation=0.8, seed=seed)
    elif kind == "mcts_eval":
        return MCTS(c_param=0.5, rollout="eval", eval_scale=3000, variation=0.8, seed=seed)
    elif kind == "minimax":
        return MinimaxAlphaBeta(max_depth=depth)
    else:
        raise ValueError(f"Không hỗ trợ loại AI: {kind}")


def random_first_move(game):
    # Ván trống: chọn ngẫu nhiên trong 3x3 quanh tâm bàn. Ván đã có quân: chọn ngẫu nhiên nước hợp lệ
    if game.move_count == 0:
        mid = game.size // 2
        return (mid + random.randint(-1, 1), mid + random.randint(-1, 1))
    return random.choice(game.get_legal_actions())


ALGORITHMS = ["mcts_random", "mcts_heuristic", "mcts_eval", "minimax"]


def get_tree_depth(bot):
    """Lấy độ sâu lớn nhất của cây tìm kiếm sau mỗi lần search()."""
    for attr in ("last_tree_depth", "max_depth", "tree_depth"):
        if hasattr(bot, attr):
            val = getattr(bot, attr)
            if isinstance(val, (int, float)) and val > 0:
                return int(val)

    root = getattr(bot, "root", None) or getattr(bot, "root_node", None)
    if root is not None:
        max_d = 0
        stack = [(root, 0)]
        while stack:
            node, d = stack.pop()
            if d > max_d:
                max_d = d
            children = getattr(node, "children", None)
            if isinstance(children, dict):
                for child in children.values():
                    stack.append((child, d + 1))
            elif isinstance(children, (list, tuple)):
                for child in children:
                    stack.append((child, d + 1))
        return max_d

    return 0


def play_single_match(agent_x, agent_o, iterations, minimax_depth, seed, match_id, move_writer):
    """Chạy 1 ván đấu tự động không delay và ghi log từng nước đi."""
    random.seed(seed)
    bots = {
        agent_x: make_ai(agent_x, depth=minimax_depth, seed=seed),
        agent_o: make_ai(agent_o, depth=minimax_depth, seed=seed + 100000),
    }
    kinds = {1: agent_x, -1: agent_o}

    game = TicTacToeGame(size=10, win_chain=5)
    moves_made = {1: 0, -1: 0}
    step = 0
    t_match_start = time.perf_counter()

    while not game.is_terminal():
        p = game.current_player
        bot_name = kinds[p]
        is_random_opening = False

        t0 = time.perf_counter()
        if game.move_count == 0:
            move = random_first_move(game)
            is_random_opening = True
        elif bot_name.startswith("mcts"):
            move = bots[bot_name].search(game, iterations=iterations)
        elif moves_made[p] == 0:
            move = random_first_move(game)
            is_random_opening = True
        else:
            move = bots[bot_name].search(game)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        if move is None:
            break

        step += 1
        if not is_random_opening:
            depth = get_tree_depth(bots[bot_name]) if bot_name.startswith("mcts") else 0
            move_writer.writerow([
                match_id,
                step,
                bot_name,
                iterations if bot_name.startswith("mcts") else 0,
                round(dt_ms, 3),
                depth,
            ])

        game = game.make_move(move)
        moves_made[p] += 1

    match_time_sec = round(time.perf_counter() - t_match_start, 3)
    winner = game.check_winner()
    return winner, step, match_time_sec


def run_benchmark(iterations_list, games_per_side, minimax_depth=2):
    Path("data").mkdir(exist_ok=True)

    match_schedule = []
    for agent_a, agent_b in itertools.combinations(ALGORITHMS, 2):
        for iters in iterations_list:
            for _ in range(games_per_side):
                match_schedule.append((agent_a, agent_b, iters))
                match_schedule.append((agent_b, agent_a, iters))

    total_matches = len(match_schedule)
    print(f"Bắt đầu benchmark: {total_matches} ván đấu | Iterations: {iterations_list}")

    match_csv = Path("data/match_results.csv")
    move_csv = Path("data/move_metrics.csv")

    with open(match_csv, "w", newline="", encoding="utf-8") as f_match, \
         open(move_csv, "w", newline="", encoding="utf-8") as f_move:

        match_writer = csv.writer(f_match)
        move_writer = csv.writer(f_move)

        match_writer.writerow([
            "match_id", "agent_x", "agent_o", "iterations", "winner", "total_moves", "match_time_sec"
        ])
        move_writer.writerow([
            "match_id", "move_number", "agent_name", "iterations", "time_ms", "tree_depth"
        ])

        for match_id, (agent_x, agent_o, iters) in enumerate(match_schedule, start=1):
            winner, total_moves, match_time = play_single_match(
                agent_x=agent_x,
                agent_o=agent_o,
                iterations=iters,
                minimax_depth=minimax_depth,
                seed=42 + match_id,
                match_id=match_id,
                move_writer=move_writer,
            )
            match_writer.writerow([
                match_id, agent_x, agent_o, iters, winner, total_moves, match_time
            ])
            f_match.flush()
            f_move.flush()

            winner_str = agent_x if winner == 1 else (agent_o if winner == -1 else "DRAW")
            print(
                f"[{match_id}/{total_matches}] X={agent_x} vs O={agent_o} "
                f"(iters={iters}) -> Thắng: {winner_str} | {total_moves} nước ({match_time}s)"
            )

    print("\nHoàn tất! Dữ liệu đã lưu tại:")
    print(f" - {match_csv}")
    print(f" - {move_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chạy benchmark tự động cho Gomoku AI")
    parser.add_argument("--quick", action="store_true", help="Chạy thử nhanh để kiểm tra lỗi")
    parser.add_argument("--depth", type=int, default=2, help="Độ sâu tìm kiếm cho Minimax")
    parser.add_argument("--games", type=int, default=10, help="Số ván mỗi bên cầm X cho mỗi cặp")
    parser.add_argument(
        "--iters",
        type=int,
        nargs="+",
        default=[100, 300, 500, 1000],
        help="Danh sách số vòng lặp MCTS cần đo",
    )
    args = parser.parse_args()

    if args.quick:
        run_benchmark(iterations_list=[20, 50], games_per_side=1, minimax_depth=args.depth)
    else:
        run_benchmark(iterations_list=args.iters, games_per_side=args.games, minimax_depth=args.depth)
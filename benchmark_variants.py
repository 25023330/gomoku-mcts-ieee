import argparse
import csv
import itertools
import json
import math
import random
import time
from collections import defaultdict
from contextlib import ExitStack
from datetime import datetime
from operator import index
from pathlib import Path

from core.mcts import MCTS
from core.minimax import MinimaxAlphaBeta
from variants.modes import Match, MODES


AGENTS = [
    "mcts_random",
    "mcts_heuristic",
    "mcts_eval",
    "minimax",
]


class MeasuredMinimax(MinimaxAlphaBeta):
    """Đo độ sâu thực tế, giữ nguyên cách tìm nước của thuật toán."""

    def search(self, game):
        self.last_tree_depth = 0
        return super().search(game)

    def max_value(self, game, depth, *args):
        self.last_tree_depth = max(
            self.last_tree_depth, self.max_depth - depth
        )
        return super().max_value(game, depth, *args)

    def min_value(self, game, depth, *args):
        self.last_tree_depth = max(
            self.last_tree_depth, self.max_depth - depth
        )
        return super().min_value(game, depth, *args)


def make_ai(name, depth, seed, c):
    if name == "minimax":
        return MeasuredMinimax(
            max_depth=depth,
            use_alpha_beta=True,
            heuristics=True,
            branch=12,
        )

    rollout = name.removeprefix("mcts_")
    extra = {"eval_scale": 3000} if rollout == "eval" else {}

    return MCTS(
        c_param=c,
        mode="std",
        rollout=rollout,
        branch=12,
        tactics=True,
        final_move="visits",
        variation=0.8,
        variation_plies=10,
        seed=seed,
        **extra,
    )


def play_match(config, args, move_writer, root_writer):
    seed = config["seed"]
    random.seed(seed)

    match = Match(
        mode=config["mode"],
        param=config["param"],
        size=10,
        win_chain=5,
        rng=random.Random(seed),
    )

    names = {1: config["agent_x"], -1: config["agent_o"]}

    # Một thuật toán giữ cùng seed khi đổi bên X/O.
    bots = {
        player: make_ai(
            name,
            args.depth,
            seed + 10000 * (AGENTS.index(name) + 1),
            args.c,
        )
        for player, name in names.items()
    }

    metrics = {
        1: {"calls": 0, "time_ms": 0.0},
        -1: {"calls": 0, "time_ms": 0.0},
    }

    turns = 0
    status = "turn_limit"
    winner = None
    error = ""
    match_start = time.perf_counter()

    try:
        while not match.game.is_terminal() and turns < args.max_turns:
            turns += 1
            player = match.game.current_player
            name = names[player]
            bot = bots[player]

            # AI chỉ nhận bàn cờ mà nó được phép nhìn thấy.
            # Bản sao bảo vệ trạng thái thật khỏi thay đổi khi tìm kiếm.
            view = match.view(player).copy()

            start = time.perf_counter_ns()

            if name.startswith("mcts"):
                move = bot.search(view, iterations=config["iterations"])
            else:
                move = bot.search(view)

            elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000

            metrics[player]["calls"] += 1
            metrics[player]["time_ms"] += elapsed_ms

            if move is None:
                raise RuntimeError(
                    f"{name} trả về None khi ván thật chưa kết thúc"
                )

            # Chấp nhận số nguyên Python và các kiểu nguyên tương thích.
            r, col = map(index, move)

            if not (0 <= r < match.size and 0 <= col < match.size):
                raise ValueError(f"Nước đi ngoài bàn: {(r, col)}")

            # Kiểm tra theo thông tin AI nhìn thấy.
            # Ô có quân trên bàn thật nhưng bị ẩn vẫn được thử.
            if view.cells[r * match.size + col] != 0:
                raise ValueError(
                    f"{name} chọn ô không trống trong góc nhìn: {(r, col)}"
                )

            event = match.apply(player, (r, col))
            is_mcts = name.startswith("mcts")

            move_writer.writerow({
                "match_id": config["match_id"],
                "turn": turns,
                "player": player,
                "agent": name,
                "row": r,
                "col": col,
                "event": event,
                "time_ms": round(elapsed_ms, 6),
                "tree_depth": (
                    bot.max_depth if is_mcts else bot.last_tree_depth
                ),
                "nodes_created": bot.nodes_created if is_mcts else None,
                "nodes_visited": None if is_mcts else bot.nodes,
                "root_visits": bot.root.visits if is_mcts else None,
            })

            if is_mcts:
                for item in bot.root_stats():
                    root_writer.writerow({
                        "match_id": config["match_id"],
                        "turn": turns,
                        "player": player,
                        "agent": name,
                        "row": item["move"][0],
                        "col": item["move"][1],
                        "W": item["W"],
                        "N": item["N"],
                        "mean_reward": item["W/N"],
                        "selected": int(item["move"] == (r, col)),
                    })

        if match.game.is_terminal():
            winner = match.game.check_winner()

            if winner not in (-1, 0, 1):
                raise RuntimeError(
                    "Ván kết thúc nhưng không có kết quả thắng/hòa hợp lệ"
                )

            status = "completed"

    except Exception as exc:
        status = "error"
        winner = None
        error = f"{type(exc).__name__}: {exc}"

    result = {
        **config,
        "status": status,
        "winner": winner,
        "turns": turns,
        "placed_moves": len(match.history),
        "lost_x": match.lost_turns[1],
        "lost_o": match.lost_turns[-1],
        "match_time_sec": round(
            time.perf_counter() - match_start, 6
        ),
        "error": error,
    }

    return result, metrics


def make_writer(stack, path, fields):
    stream = stack.enter_context(
        path.open("w", newline="", encoding="utf-8-sig")
    )
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    return writer, stream


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark các biến thể luật chơi Gomoku"
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=list(MODES),
        default=["blocked", "memory", "hidden"],
    )
    parser.add_argument("--blocked", type=int, default=6)
    parser.add_argument("--memory", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=1)
    parser.add_argument("--iters", type=int, nargs="+", default=[100])
    parser.add_argument(
        "--games",
        type=int,
        default=1,
        help="Số cặp đổi bên cho mỗi cặp AI/cấu hình",
    )
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--c", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-turns", type=int, default=600)
    args = parser.parse_args()

    if min(args.games, args.depth, args.max_turns, *args.iters) < 1:
        parser.error("games, depth, max-turns và iterations phải >= 1")

    if not math.isfinite(args.c) or args.c < 0:
        parser.error("c phải là số hữu hạn và >= 0")

    if len(set(args.modes)) != len(args.modes):
        parser.error("Danh sách modes bị trùng")

    if len(set(args.iters)) != len(args.iters):
        parser.error("Danh sách iterations bị trùng")

    params = {"basic": 0}
    for mode in ("blocked", "memory", "hidden"):
        params[mode] = getattr(args, mode)

    for mode in args.modes:
        info = MODES[mode]
        if info.param_label:
            if not info.param_min <= params[mode] <= info.param_max:
                parser.error(
                    f"{mode}: tham số phải nằm trong "
                    f"[{info.param_min}, {info.param_max}]"
                )

    output = (
        Path(__file__).resolve().parent
        / "data"
        / "variants"
        / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    output.mkdir(parents=True, exist_ok=False)

    metadata = {
        **vars(args),
        "agents": AGENTS,
        "board_size": 10,
        "win_chain": 5,
        "mcts_mode": "std",
        "branch": 12,
        "tactics": True,
        "final_move": "visits",
        "variation": 0.8,
        "variation_plies": 10,
        "eval_scale": 3000,
        "timing": "search only; excludes view/copy and CSV writing",
        "opening": "AI chooses every move",
    }
    (output / "config.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    match_fields = (
        "match_id pair_id mode param iterations c minimax_depth seed "
        "agent_x agent_o status winner turns placed_moves "
        "lost_x lost_o match_time_sec error"
    ).split()

    move_fields = (
        "match_id turn player agent row col event time_ms tree_depth "
        "nodes_created nodes_visited root_visits"
    ).split()

    root_fields = (
        "match_id turn player agent row col W N mean_reward selected"
    ).split()

    group_fields = (
        "mode param iterations c minimax_depth agent opponent"
    ).split()

    count_fields = (
        "attempts completed wins draws losses errors turn_limits "
        "search_calls total_search_ms lost_turns"
    ).split()

    summary = defaultdict(
        lambda: {field: 0 for field in count_fields}
    )

    pairs = list(itertools.combinations(AGENTS, 2))
    total = (
        len(args.modes) * len(args.iters)
        * len(pairs) * args.games * 2
    )

    print(f"Tổng số ván: {total}", flush=True)
    print(f"Kết quả: {output}", flush=True)

    match_id = 0
    pair_id = 0

    with ExitStack() as stack:
        match_writer, f_match = make_writer(
            stack, output / "match_results.csv", match_fields
        )
        move_writer, f_move = make_writer(
            stack, output / "move_metrics.csv", move_fields
        )
        root_writer, f_root = make_writer(
            stack, output / "root_stats.csv", root_fields
        )

        cases = itertools.product(
            args.modes,
            args.iters,
            range(len(pairs)),
            range(args.games),
        )

        for mode, iters, pair_index, repeat in cases:
            a, b = pairs[pair_index]
            pair_id += 1

            # Hai ván đổi bên có cùng seed và cùng bàn cấm.
            # Cùng bộ seed khi thay iterations hoặc luật chơi.
            seed = args.seed + pair_index * 100000 + repeat

            for agent_x, agent_o in ((a, b), (b, a)):
                match_id += 1

                config = {
                    "match_id": match_id,
                    "pair_id": pair_id,
                    "mode": mode,
                    "param": params[mode],
                    "iterations": iters,
                    "c": args.c,
                    "minimax_depth": args.depth,
                    "seed": seed,
                    "agent_x": agent_x,
                    "agent_o": agent_o,
                }

                print(
                    f"[{match_id}/{total}] "
                    f"{mode}(N={params[mode]}) | "
                    f"X={agent_x} vs O={agent_o} | iters={iters}",
                    flush=True,
                )

                result, metrics = play_match(
                    config, args, move_writer, root_writer
                )
                match_writer.writerow(result)

                for stream in (f_match, f_move, f_root):
                    stream.flush()

                for player, agent, opponent in (
                    (1, agent_x, agent_o),
                    (-1, agent_o, agent_x),
                ):
                    key = (
                        mode, params[mode], iters,
                        args.c, args.depth, agent, opponent,
                    )
                    bucket = summary[key]
                    bucket["attempts"] += 1

                    if result["status"] != "completed":
                        field = (
                            "errors"
                            if result["status"] == "error"
                            else "turn_limits"
                        )
                        bucket[field] += 1
                        continue

                    bucket["completed"] += 1
                    bucket["wins"] += int(result["winner"] == player)
                    bucket["draws"] += int(result["winner"] == 0)
                    bucket["losses"] += int(result["winner"] == -player)
                    bucket["search_calls"] += metrics[player]["calls"]
                    bucket["total_search_ms"] += metrics[player]["time_ms"]
                    bucket["lost_turns"] += result[
                        "lost_x" if player == 1 else "lost_o"
                    ]

                if result["status"] == "completed":
                    label = (
                        "DRAW"
                        if result["winner"] == 0
                        else agent_x if result["winner"] == 1 else agent_o
                    )
                    print(
                        f"  -> {label}; "
                        f"mất lượt X/O={result['lost_x']}/{result['lost_o']}",
                        flush=True,
                    )
                else:
                    print(
                        f"  -> {result['status']}: {result['error']}",
                        flush=True,
                    )

        summary_fields = group_fields + count_fields + [
            "win_rate",
            "score_rate",
            "mean_search_ms",
            "mean_lost_turns",
        ]
        summary_writer, _ = make_writer(
            stack, output / "summary.csv", summary_fields
        )

        for key, bucket in sorted(summary.items()):
            completed = bucket["completed"]
            calls = bucket["search_calls"]

            summary_writer.writerow({
                **dict(zip(group_fields, key)),
                **bucket,
                "win_rate": (
                    bucket["wins"] / completed if completed else None
                ),
                "score_rate": (
                    (bucket["wins"] + 0.5 * bucket["draws"]) / completed
                    if completed else None
                ),
                "mean_search_ms": (
                    bucket["total_search_ms"] / calls if calls else None
                ),
                "mean_lost_turns": (
                    bucket["lost_turns"] / completed
                    if completed else None
                ),
            })

    print(f"\nHoàn tất! Kết quả nằm tại:\n{output}")


if __name__ == "__main__":
    main()
import argparse
import csv
import ctypes
import itertools
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from datetime import datetime
from operator import index
from pathlib import Path

from core.mcts import MCTS
from core.minimax import MinimaxAlphaBeta
from core.rollout import ROLLOUTS
from core.so_ismcts import SOISMCTS
from games.tictactoe import BLOCKED
from variants.modes import MODES, Match


AGENTS = [
    "mcts_random",
    "mcts_heuristic",
    "mcts_eval",
    "minimax",
]

UCT_MODES = ("std", "no_log", "no_sqrt", "gen", "anneal")

SUPPORTED_AGENTS = (
    "minimax",
    "mcts_pure",
    "mcts_random",
    "mcts_random_noheur",
    "mcts_adv_random",
    "mcts_heuristic",
    "mcts_heuristic_noheur",
    "mcts_adv_heuristic",
    "mcts_adv_heuristic_noheur",
    "mcts_eval",
    "mcts_eval_noheur",
    "so_ismcts",
    "so_ismcts_random",
    "so_ismcts_adv_random",
    "so_ismcts_heuristic",
    "so_ismcts_adv_heuristic",
    "so_ismcts_eval",
    "uct_std",
    "uct_no_log",
    "uct_no_sqrt",
    "uct_gen",
    "uct_anneal",
)

EXPERIMENT_PRESETS = {
    "uct_ablation": {
        "env_configs": [("basic", 0)],
        "agents": ["uct_std", "uct_no_log", "uct_no_sqrt", "uct_anneal", "uct_gen", "minimax"],
        "default_iters": [1000],
        "default_games": 50,
        "default_match_mode": "vs_minimax",
    },
    "rollout_heuristic_ablation": {
        "env_configs": [("basic", 0)],
        "agents": [
            "mcts_random",
            "mcts_adv_random",
            "mcts_heuristic",
            "mcts_adv_heuristic",
            "mcts_eval",
            "minimax",
        ],
        "default_iters": [1000],
        "default_games": 50,
        "default_match_mode": "vs_minimax",
    },
    "full_info": {
        "env_configs": [("basic", 0), ("blocked", 10)],
        "agents": ["mcts_adv_random", "mcts_adv_heuristic", "mcts_eval", "minimax"],
        "default_iters": [1000],
        "default_games": 25,
        "default_match_mode": "round_robin",
    },
    "imin": {
        "env_configs": [("memory", 5), ("memory", 10), ("hidden", 5), ("hidden", 10)],
        "agents": ["mcts_adv_heuristic", "so_ismcts_adv_heuristic"],
        "default_iters": [1000],
        "default_games": 25,
        "default_match_mode": "round_robin",
    },
}

_OBS_SYM = {0: ".", 1: "X", -1: "O", BLOCKED: "#"}


def is_so_ismcts_agent(name):
    return name == "so_ismcts" or name.startswith("so_ismcts_")


def is_mcts_family(name):
    return name.startswith("mcts_") or name.startswith("uct_") or is_so_ismcts_agent(name)


def encode_observation(view):
    return "".join(_OBS_SYM[v] for v in view.cells)


def get_peak_ram_mb():
    """Đọc Peak Working Set / RSS (MB) của tiến trình hiện tại mà không làm chậm thuật toán."""
    if sys.platform == "win32":
        try:
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                return round(pmc.PeakWorkingSetSize / (1024 * 1024), 3)
        except Exception:
            return None
        return None
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        divisor = (1024 * 1024) if sys.platform == "darwin" else 1024
        return round(usage / divisor, 3)
    except Exception:
        return None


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


def make_ai(
    name,
    depth,
    seed,
    c,
    uct_mode="std",
    q=0.4,
    variation=0.8,
    ablation_rollout="adv_heuristic",
    tactics=True,
    branch=12,
):
    if name == "minimax":
        return MeasuredMinimax(
            max_depth=depth,
            use_alpha_beta=True,
            heuristics=True,
            branch=12,
        )

    if is_so_ismcts_agent(name):
        rollout = "adv_heuristic" if name == "so_ismcts" else name.removeprefix("so_ismcts_")
        if rollout not in ROLLOUTS:
            raise ValueError(f"Rollout không hợp lệ cho {name}: {rollout}")
        extra = {"eval_scale": 3000} if rollout == "eval" else {}
        return SOISMCTS(
            c_param=c,
            mode=uct_mode,
            rollout=rollout,
            branch=branch,
            tactics=tactics,
            final_move="visits",
            variation=variation,
            variation_plies=10,
            q=q,
            seed=seed,
            **extra,
        )

    if name.startswith("uct_"):
        variant = name.removeprefix("uct_")
        if variant not in UCT_MODES:
            raise ValueError(f"Biến thể UCT không hợp lệ: {name}")
        extra = {"eval_scale": 3000} if ablation_rollout == "eval" else {}
        return MCTS(
            c_param=c,
            mode=variant,
            rollout=ablation_rollout,
            branch=branch,
            tactics=tactics,
            final_move="visits",
            variation=variation,
            variation_plies=10,
            q=q,
            seed=seed,
            **extra,
        )

    if name == "mcts_pure":
        return MCTS(
            c_param=c,
            mode=uct_mode,
            rollout="random",
            branch=None,
            tactics=False,
            final_move="visits",
            variation=variation,
            variation_plies=10,
            q=q,
            seed=seed,
        )

    if name.startswith("mcts_"):
        body = name.removeprefix("mcts_")
        agent_tactics = tactics
        if body.endswith("_noheur"):
            body = body.removesuffix("_noheur")
            agent_tactics = False
        rollout = body
        if rollout not in ROLLOUTS:
            raise ValueError(f"Rollout không hợp lệ cho {name}: {rollout}")
        extra = {"eval_scale": 3000} if rollout == "eval" else {}
        return MCTS(
            c_param=c,
            mode=uct_mode,
            rollout=rollout,
            branch=branch,
            tactics=agent_tactics,
            final_move="visits",
            variation=variation,
            variation_plies=10,
            q=q,
            seed=seed,
            **extra,
        )

    raise ValueError(f"Không hỗ trợ loại AI: {name}")


def _agent_seed_offset(name, agents_order):
    if name in agents_order:
        return 10000 * (agents_order.index(name) + 1)
    return 10000 * (SUPPORTED_AGENTS.index(name) + 1)


def run_match_record(config, args):
    """Chạy 1 ván độc lập và trả về (result, metrics, move_rows, root_rows)."""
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
    agents_order = getattr(args, "agents", AGENTS)
    uct_mode = config.get("uct_mode", getattr(args, "uct_mode", "std"))
    q = getattr(args, "q", 0.4)
    variation = getattr(args, "variation", 0.8)
    ablation_rollout = getattr(args, "ablation_rollout", "adv_heuristic")
    tactics = getattr(args, "tactics", True)
    branch = getattr(args, "branch", 12)
    include_known = getattr(args, "include_known", False)
    log_obs = getattr(args, "log_obs", True)

    # Một thuật toán giữ cùng seed khi đổi bên X/O.
    bots = {
        player: make_ai(
            name,
            args.depth,
            seed + _agent_seed_offset(name, agents_order),
            config["c"],
            uct_mode=uct_mode,
            q=q,
            variation=variation,
            ablation_rollout=ablation_rollout,
            tactics=tactics,
            branch=branch,
        )
        for player, name in names.items()
    }

    metrics = {
        1: {"calls": 0, "time_ms": 0.0},
        -1: {"calls": 0, "time_ms": 0.0},
    }
    move_rows = []
    root_rows = []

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
            is_so = is_so_ismcts_agent(name)
            is_mcts = is_mcts_family(name)

            # Nguyên tắc công bằng thông tin:
            # - MCTS thường & Minimax nhận thuần observation (trừ khi bật --include-known).
            # - SO-ISMCTS nhận observation + feedback các ô đã va chạm (unknown_occupied).
            view_include_known = False if is_so else include_known
            view = match.view(player, include_known=view_include_known).copy()
            obs_str = encode_observation(view) if log_obs else ""

            start = time.perf_counter_ns()

            if is_so:
                move = bot.search(
                    view,
                    iterations=config["iterations"],
                    unknown_occupied=tuple(match.known[player]),
                    hidden_count=len(match.hidden_cells(player)),
                    ply=match.game.move_count,
                )
            elif is_mcts:
                move = bot.search(
                    view,
                    iterations=config["iterations"],
                    ply=match.game.move_count,
                )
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

            move_rows.append({
                "match_id": config["match_id"],
                "turn": turns,
                "player": player,
                "agent": name,
                "iterations": config["iterations"] if is_mcts else 0,
                "row": r,
                "col": col,
                "event": event,
                "time_ms": round(elapsed_ms, 6),
                "tree_depth": (
                    bot.max_depth if is_mcts else bot.last_tree_depth
                ),
                "nodes_created": bot.nodes_created if is_mcts else None,
                "nodes_visited": None if is_mcts else bot.nodes,
                "root_visits": bot.root.visits if (is_mcts and bot.root is not None) else None,
                "observation": obs_str,
            })

            if is_mcts:
                for item in bot.root_stats():
                    root_rows.append({
                        "match_id": config["match_id"],
                        "turn": turns,
                        "player": player,
                        "agent": name,
                        "row": item["move"][0],
                        "col": item["move"][1],
                        "W": item["W"],
                        "N": item["N"],
                        "mean_reward": item["W/N"],
                        "avail": item.get("avail", bot.root.visits if bot.root is not None else item["N"]),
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
        "peak_ram_mb": get_peak_ram_mb(),
        "error": error,
    }

    return result, metrics, move_rows, root_rows


def play_match(config, args, move_writer, root_writer):
    """Chạy 1 ván và ghi trực tiếp vào move_writer / root_writer (giữ tương thích resume_benchmark)."""
    result, metrics, move_rows, root_rows = run_match_record(config, args)
    move_fields = set(move_writer.fieldnames or [])
    root_fields = set(root_writer.fieldnames or [])
    for row in move_rows:
        move_writer.writerow({k: row.get(k) for k in move_writer.fieldnames} if move_fields else row)
    for row in root_rows:
        root_writer.writerow({k: row.get(k) for k in root_writer.fieldnames} if root_fields else row)
    return result, metrics


def _worker_run(payload):
    config, args_dict = payload
    return run_match_record(config, argparse.Namespace(**args_dict))


def make_writer(stack, path, fields):
    stream = stack.enter_context(
        path.open("w", newline="", encoding="utf-8-sig")
    )
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    return writer, stream


def build_env_configs(args, parser):
    if args.experiment:
        preset = EXPERIMENT_PRESETS[args.experiment]
        return list(preset["env_configs"])

    env_configs = []
    for mode in args.modes:
        info = MODES[mode]
        if mode == "basic":
            env_configs.append(("basic", 0))
            continue
        values = getattr(args, mode)
        if len(set(values)) != len(values):
            parser.error(f"{mode}: danh sách tham số N bị trùng: {values}")
        for val in values:
            if not info.param_min <= val <= info.param_max:
                parser.error(
                    f"{mode}: tham số phải nằm trong "
                    f"[{info.param_min}, {info.param_max}]"
                )
            env_configs.append((mode, val))
    return env_configs


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark các biến thể luật chơi Gomoku & SO-ISMCTS / UCT Ablation"
    )
    parser.add_argument(
        "--experiment",
        choices=list(EXPERIMENT_PRESETS),
        default=None,
        help="Chạy nhanh preset: uct_ablation | rollout_heuristic_ablation | full_info | imin",
    )
    parser.add_argument(
        "--match-mode",
        choices=("round_robin", "vs_minimax"),
        default=None,
        help="Lịch đấu: round_robin (mọi cặp) hoặc vs_minimax (mỗi AI đấu trực tiếp với minimax)",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=list(MODES),
        default=["blocked", "memory", "hidden"],
    )
    parser.add_argument("--blocked", type=int, nargs="+", default=[10])
    parser.add_argument("--memory", type=int, nargs="+", default=[5, 10])
    parser.add_argument("--hidden", type=int, nargs="+", default=[5, 10])
    parser.add_argument(
        "--agents",
        nargs="+",
        choices=list(SUPPORTED_AGENTS),
        default=None,
        help="Danh sách AI tham gia (mặc định phụ thuộc --experiment hoặc 4 AI cơ bản)",
    )
    parser.add_argument("--uct-mode", choices=list(UCT_MODES), default="std")
    parser.add_argument(
        "--ablation-rollout",
        choices=list(ROLLOUTS),
        default="adv_heuristic",
        help="Rollout cố định dùng cho các agent uct_* trong Phase 1",
    )
    parser.add_argument("--iters", type=int, nargs="+", default=None)
    parser.add_argument(
        "--games",
        type=int,
        default=None,
        help="Số cặp đổi bên cho mỗi cặp AI/cấu hình (25 = 50 ván: 25 X, 25 O)",
    )
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--c", type=float, default=math.sqrt(2))
    parser.add_argument("--q", type=float, default=0.4)
    parser.add_argument("--variation", type=float, default=0.8)
    parser.add_argument(
        "--branch",
        type=int,
        default=12,
        help="Giới hạn số nhánh cắt tỉa theo cell_score ở mỗi nút MCTS (0 = tắt cắt tỉa)",
    )
    parser.add_argument(
        "--no-tactics",
        action="store_true",
        help="Tắt chiến thuật ép buộc (forced_moves) ở các nút MCTS",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-turns", type=int, default=600)
    parser.add_argument(
        "--include-known",
        action="store_true",
        help="Cho phép MCTS thường & Minimax tự tránh các ô đã va chạm (mặc định False theo thiết kế)",
    )
    parser.add_argument(
        "--no-log-obs",
        action="store_true",
        help="Tắt ghi chuỗi observation ở move_metrics.csv để giảm dung lượng",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Số tiến trình chạy song song (mặc định 4)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Thư mục gốc lưu kết quả (mặc định: data/variants)",
    )
    args = parser.parse_args()

    if args.experiment:
        preset = EXPERIMENT_PRESETS[args.experiment]
        if args.agents is None:
            args.agents = list(preset["agents"])
        if args.iters is None:
            args.iters = list(preset["default_iters"])
        if args.games is None:
            args.games = preset["default_games"]
        if args.match_mode is None:
            args.match_mode = preset.get("default_match_mode", "round_robin")
    else:
        if args.agents is None:
            args.agents = list(AGENTS)
        if args.iters is None:
            args.iters = [100]
        if args.games is None:
            args.games = 1
        if args.match_mode is None:
            args.match_mode = "round_robin"

    args.log_obs = not args.no_log_obs
    args.tactics = not args.no_tactics
    args.branch = None if args.branch == 0 else args.branch

    if args.branch is not None and args.branch < 1:
        parser.error("branch phải >= 1 hoặc 0 (tắt cắt tỉa)")

    if args.match_mode == "vs_minimax" and "minimax" not in args.agents:
        parser.error("--match-mode vs_minimax yêu cầu có 'minimax' trong --agents")

    if min(args.games, args.depth, args.max_turns, args.workers, *args.iters) < 1:
        parser.error("games, depth, max-turns, workers và iterations phải >= 1")

    if not math.isfinite(args.c) or args.c < 0:
        parser.error("c phải là số hữu hạn và >= 0")

    if not math.isfinite(args.q) or args.q <= 0:
        parser.error("q phải là số hữu hạn và > 0")

    if not math.isfinite(args.variation) or not (0 < args.variation <= 1.0):
        parser.error("variation phải nằm trong (0, 1]")

    if len(set(args.agents)) != len(args.agents) or len(args.agents) < 2:
        parser.error("Cần ít nhất 2 AI khác nhau trong --agents")

    if not args.experiment and len(set(args.modes)) != len(args.modes):
        parser.error("Danh sách modes bị trùng")

    if len(set(args.iters)) != len(args.iters):
        parser.error("Danh sách iterations bị trùng")

    env_configs = build_env_configs(args, parser)

    base_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else Path(__file__).resolve().parent / "data" / "variants"
    )
    output = base_dir / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)

    metadata = {
        "experiment": args.experiment,
        "match_mode": args.match_mode,
        "modes": list(dict.fromkeys(m for m, _ in env_configs)),
        "env_configs": [{"mode": m, "param": p} for m, p in env_configs],
        "blocked": args.blocked,
        "memory": args.memory,
        "hidden": args.hidden,
        "iters": args.iters,
        "games": args.games,
        "depth": args.depth,
        "c": args.c,
        "q": args.q,
        "seed": args.seed,
        "seed_strategy": "shared_per_repeat",
        "max_turns": args.max_turns,
        "workers": args.workers,
        "agents": args.agents,
        "board_size": 10,
        "win_chain": 5,
        "mcts_mode": args.uct_mode,
        "uct_mode": args.uct_mode,
        "ablation_rollout": args.ablation_rollout,
        "branch": args.branch,
        "tactics": args.tactics,
        "final_move": "visits",
        "variation": args.variation,
        "variation_plies": 10,
        "eval_scale": 3000,
        "include_known": args.include_known,
        "log_obs": args.log_obs,
        "timing": "search only; excludes view/copy and CSV writing",
        "opening": "AI chooses every move",
    }
    (output / "config.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    match_fields = (
        "match_id pair_id mode param iterations uct_mode c minimax_depth seed "
        "agent_x agent_o status winner turns placed_moves "
        "lost_x lost_o match_time_sec peak_ram_mb error"
    ).split()

    move_fields = (
        "match_id turn player agent iterations row col event time_ms tree_depth "
        "nodes_created nodes_visited root_visits observation"
    ).split()

    root_fields = (
        "match_id turn player agent row col W N mean_reward avail selected"
    ).split()

    group_fields = (
        "mode param iterations uct_mode c minimax_depth agent opponent"
    ).split()

    count_fields = (
        "attempts completed wins draws losses errors turn_limits "
        "search_calls total_search_ms lost_turns"
    ).split()

    summary = defaultdict(
        lambda: {field: 0 for field in count_fields}
    )

    if args.match_mode == "vs_minimax":
        pairs = [(a, "minimax") for a in args.agents if a != "minimax"]
    else:
        pairs = list(itertools.combinations(args.agents, 2))
    schedule = []
    match_id = 0
    pair_id = 0
    for (mode, param), iters, pair_index, repeat in itertools.product(
        env_configs, args.iters, range(len(pairs)), range(args.games)
    ):
        a, b = pairs[pair_index]
        pair_id += 1
        # Dùng chung bộ seed & bản đồ ô cấm giữa mọi cặp đấu ứng với cùng chỉ số repeat.
        seed = args.seed + repeat
        for agent_x, agent_o in ((a, b), (b, a)):
            match_id += 1
            schedule.append({
                "match_id": match_id,
                "pair_id": pair_id,
                "mode": mode,
                "param": param,
                "iterations": iters,
                "uct_mode": args.uct_mode,
                "c": args.c,
                "minimax_depth": args.depth,
                "seed": seed,
                "agent_x": agent_x,
                "agent_o": agent_o,
            })

    total = len(schedule)
    print(f"Tổng số ván: {total} | Workers: {args.workers}", flush=True)
    print(f"Kết quả: {output}", flush=True)

    args_dict = {
        "depth": args.depth,
        "max_turns": args.max_turns,
        "agents": args.agents,
        "uct_mode": args.uct_mode,
        "q": args.q,
        "variation": args.variation,
        "ablation_rollout": args.ablation_rollout,
        "tactics": args.tactics,
        "branch": args.branch,
        "include_known": args.include_known,
        "log_obs": args.log_obs,
    }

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

        def record_completed(config, result, metrics, move_rows, root_rows):
            for row in move_rows:
                move_writer.writerow(row)
            for row in root_rows:
                root_writer.writerow(row)
            match_writer.writerow(result)

            for stream in (f_match, f_move, f_root):
                stream.flush()

            agent_x = config["agent_x"]
            agent_o = config["agent_o"]
            for player, agent, opponent in (
                (1, agent_x, agent_o),
                (-1, agent_o, agent_x),
            ):
                key = (
                    config["mode"],
                    config["param"],
                    config["iterations"],
                    config["uct_mode"],
                    config["c"],
                    config["minimax_depth"],
                    agent,
                    opponent,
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
                    f"[{config['match_id']}/{total}] "
                    f"{config['mode']}(N={config['param']}) | "
                    f"X={agent_x} vs O={agent_o} | iters={config['iterations']} "
                    f"-> {label}; mất lượt X/O={result['lost_x']}/{result['lost_o']}",
                    flush=True,
                )
            else:
                print(
                    f"[{config['match_id']}/{total}] "
                    f"{config['mode']}(N={config['param']}) | "
                    f"X={agent_x} vs O={agent_o} -> {result['status']}: {result['error']}",
                    flush=True,
                )

        if args.workers == 1:
            for config in schedule:
                result, metrics, move_rows, root_rows = run_match_record(config, args)
                record_completed(config, result, metrics, move_rows, root_rows)
        else:
            payloads = [(config, args_dict) for config in schedule]
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for config, (result, metrics, move_rows, root_rows) in zip(
                    schedule, pool.map(_worker_run, payloads)
                ):
                    record_completed(config, result, metrics, move_rows, root_rows)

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
    try:
        main()
    except KeyboardInterrupt:
        print("\nĐã dừng benchmark. Bạn có thể chạy tiếp bằng resume_benchmark.py --input <thư_mục_kết_quả>.")
        raise SystemExit(130)

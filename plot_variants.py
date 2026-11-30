import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

# Lưu biểu đồ ra file, không cần mở cửa sổ giao diện.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


PANEL_COLUMNS = ["mode", "param", "c", "minimax_depth"]

AGENT_LABELS = {
    "mcts_pure": "MCTS pure (no heur)",
    "mcts_random": "MCTS random",
    "mcts_random_noheur": "MCTS rand (no tactics)",
    "mcts_adv_random": "MCTS AdvRandom",
    "mcts_heuristic": "MCTS heuristic",
    "mcts_heuristic_noheur": "MCTS heur (no tactics)",
    "mcts_adv_heuristic": "MCTS AdvHeur",
    "mcts_adv_heuristic_noheur": "MCTS AdvHeur (no tactics)",
    "mcts_eval": "MCTS eval",
    "mcts_eval_noheur": "MCTS eval (no tactics)",
    "so_ismcts": "SO-ISMCTS",
    "so_ismcts_random": "SO-ISMCTS random",
    "so_ismcts_adv_random": "SO-ISMCTS AdvRand",
    "so_ismcts_heuristic": "SO-ISMCTS heur",
    "so_ismcts_adv_heuristic": "SO-ISMCTS AdvHeur",
    "so_ismcts_eval": "SO-ISMCTS eval",
    "uct_std": "UCT standard",
    "uct_no_log": "UCT no log",
    "uct_no_sqrt": "UCT no sqrt",
    "uct_gen": "UCT exp (n^q)",
    "uct_anneal": "UCT annealed c",
    "minimax": "Alpha-beta",
}

AGENT_COLORS = {
    "mcts_pure": "#64748b",
    "mcts_random": "#2563eb",
    "mcts_random_noheur": "#60a5fa",
    "mcts_adv_random": "#1d4ed8",
    "mcts_heuristic": "#ea580c",
    "mcts_heuristic_noheur": "#fb923c",
    "mcts_adv_heuristic": "#f97316",
    "mcts_adv_heuristic_noheur": "#fdba74",
    "mcts_eval": "#16a34a",
    "mcts_eval_noheur": "#4ade80",
    "so_ismcts": "#0d9488",
    "so_ismcts_random": "#0891b2",
    "so_ismcts_adv_random": "#0284c7",
    "so_ismcts_heuristic": "#0f766e",
    "so_ismcts_adv_heuristic": "#14b8a6",
    "so_ismcts_eval": "#059669",
    "uct_std": "#2563eb",
    "uct_no_log": "#dc2626",
    "uct_no_sqrt": "#d97706",
    "uct_gen": "#7c3aed",
    "uct_anneal": "#16a34a",
    "minimax": "#9333ea",
}

FALLBACK_PALETTE = [
    "#2563eb", "#ea580c", "#16a34a", "#9333ea",
    "#0d9488", "#dc2626", "#ca8a04", "#db2777",
]


def agent_label(name):
    return AGENT_LABELS.get(name, name)


def agent_color(name, idx=0):
    return AGENT_COLORS.get(name, FALLBACK_PALETTE[idx % len(FALLBACK_PALETTE)])


def require_columns(frame, columns, filename):
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(
            f"{filename} thiếu các cột: {sorted(missing)}"
        )


def find_run(input_folder):
    if input_folder:
        folder = Path(input_folder).expanduser().resolve()
        if not folder.is_dir():
            raise FileNotFoundError(f"Không tìm thấy thư mục: {folder}")
        return folder

    base = Path(__file__).resolve().parent / "data" / "variants"

    if not base.exists():
        raise FileNotFoundError(
            "Chưa có data/variants. Hãy chạy benchmark_variants.py trước."
        )

    candidates = [
        folder
        for folder in base.iterdir()
        if folder.is_dir()
        and (folder / "match_results.csv").is_file()
        and (folder / "move_metrics.csv").is_file()
    ]

    if not candidates:
        raise FileNotFoundError(
            "Không tìm thấy thư mục kết quả benchmark."
        )

    # Thư mục do benchmark tạo có tên chứa ngày giờ.
    return max(candidates, key=lambda folder: folder.name)


def make_axes(count):
    columns = min(2, count)
    rows = math.ceil(count / columns)

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(6.5 * columns, 4.2 * rows),
        squeeze=False,
    )
    axes = axes.ravel()

    for ax in axes[count:]:
        ax.set_visible(False)

    return fig, axes


def panel_title(key):
    mode, param, c, depth = key
    return (
        f"{mode} | N={param:g}, c={c:g}, "
        f"AB depth={depth:g}"
    )


def save_figure(fig, output, filename, title):
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    for extension in ("png", "pdf"):
        fig.savefig(
            output / f"{filename}.{extension}",
            dpi=300,
            bbox_inches="tight",
        )

    plt.close(fig)
    print(f"  Đã lưu: {filename}.png và .pdf", flush=True)


def line_chart(
    data,
    value,
    output,
    filename,
    title,
    ylabel,
    percentage=False,
    lost_percentage=False,
):
    data = data.dropna(subset=[value])
    groups = list(data.groupby(PANEL_COLUMNS, sort=False))

    if not groups:
        print(f"  Bỏ qua {filename}: không có dữ liệu.")
        return

    fig, axes = make_axes(len(groups))

    for ax, (key, part) in zip(axes, groups):
        agents_present = list(dict.fromkeys(part["agent"].tolist()))
        iters_unique = sorted(part["iterations"].unique())

        if len(iters_unique) == 1:
            positions = list(range(len(agents_present)))
            vals = [
                float(part.loc[part["agent"].eq(a), value].iloc[0])
                for a in agents_present
            ]
            colors = [agent_color(a, i) for i, a in enumerate(agents_present)]
            bars = ax.bar(positions, vals, color=colors, width=0.6)
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
            ax.set_xticks(positions)
            ax.set_xticklabels(
                [agent_label(a) for a in agents_present],
                rotation=25,
                ha="right",
                fontsize=8,
            )
            ax.set_xlabel(f"Algorithm (iterations={int(iters_unique[0])})")
        else:
            for idx, agent in enumerate(agents_present):
                series = part.loc[part["agent"].eq(agent)].sort_values("iterations")
                if series.empty:
                    continue
                ax.plot(
                    series["iterations"],
                    series[value],
                    marker="o",
                    linewidth=1.8,
                    label=agent_label(agent),
                    color=agent_color(agent, idx),
                )
            ax.set_xlabel("MCTS iterations requested")
            ax.set_xticks(iters_unique)
            ax.legend(fontsize=8)

        ax.set_title(panel_title(key), fontsize=10)
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)

        if percentage:
            ax.set_ylim(0, 105)
        elif lost_percentage:
            upper = max(5.0, float(part[value].max()) * 1.15)
            ax.set_ylim(0, min(100.0, upper))

        ax.grid(alpha=0.25)

    save_figure(fig, output, filename, title)


def outcome_chart(data, output, filename="chart_outcomes_vs_minimax", title="Win / draw / loss against Alpha-beta"):
    groups = list(data.groupby(PANEL_COLUMNS, sort=False))
    if not groups:
        return

    fig, axes = make_axes(len(groups))

    for ax, (key, part) in zip(axes, groups):
        part = part.sort_values(["iterations", "agent"])
        positions = list(range(len(part)))
        bottoms = [0.0] * len(part)

        for field, label, color in (
            ("win_pct", "Win", "#16a34a"),
            ("draw_pct", "Draw", "#f59e0b"),
            ("loss_pct", "Loss", "#dc2626"),
        ):
            values = part[field].tolist()

            ax.bar(
                positions,
                values,
                bottom=bottoms,
                label=label,
                color=color,
            )

            bottoms = [
                previous + current
                for previous, current in zip(bottoms, values)
            ]

        labels = [
            f"{agent_label(row.agent)}\n"
            f"I={int(row.iterations)}, n={int(row.games)}"
            for row in part.itertuples()
        ]

        ax.set_xticks(positions)
        ax.set_xticklabels(
            labels,
            rotation=35,
            ha="right",
            fontsize=8,
        )
        ax.set_ylim(0, 100)
        ax.set_ylabel("Completed games (%)")
        ax.set_title(panel_title(key), fontsize=10)
        ax.legend(fontsize=8)

    save_figure(fig, output, filename, title)


def compute_elo_ratings(match_rows, base_rating=1500.0, k_factor=16.0, epochs=200):
    """Tính Elo hậu kỳ chuẩn (order-invariant iterative logistic Elo) chỉ dựa trên W/D/L."""
    agents = sorted(set(match_rows["agent_x"]).union(set(match_rows["agent_o"])))
    if len(agents) < 2:
        return {a: base_rating for a in agents}

    pair_stats = defaultdict(lambda: [0.0, 0])  # (a, b) -> [score_a, games]
    for row in match_rows.itertuples():
        ax_name, ao_name, w = row.agent_x, row.agent_o, int(row.winner)
        sx = 1.0 if w == 1 else (0.5 if w == 0 else 0.0)
        so = 1.0 - sx
        pair_stats[(ax_name, ao_name)][0] += sx
        pair_stats[(ax_name, ao_name)][1] += 1
        pair_stats[(ao_name, ax_name)][0] += so
        pair_stats[(ao_name, ax_name)][1] += 1

    ratings = {a: base_rating for a in agents}
    for _ in range(epochs):
        deltas = {a: 0.0 for a in agents}
        max_delta = 0.0
        for a in agents:
            total_games = 0
            actual = 0.0
            expected = 0.0
            for b in agents:
                if a == b:
                    continue
                s_ab, n_ab = pair_stats[(a, b)]
                if n_ab == 0:
                    continue
                total_games += n_ab
                actual += s_ab
                exp_one = 1.0 / (1.0 + 10.0 ** ((ratings[b] - ratings[a]) / 400.0))
                expected += n_ab * exp_one
            if total_games > 0:
                step = (k_factor / max(1.0, math.sqrt(total_games))) * (actual - expected)
                deltas[a] = step
                max_delta = max(max_delta, abs(step))
        for a in agents:
            ratings[a] = max(800.0, min(2200.0, ratings[a] + deltas[a]))
        mean_r = sum(ratings.values()) / len(ratings)
        for a in agents:
            ratings[a] += base_rating - mean_r
        if max_delta < 1e-4:
            break

    return {a: round(r, 2) for a, r in ratings.items()}


def build_elo_summary(matches):
    rows = []
    for key, part in matches.groupby(PANEL_COLUMNS + ["iterations"], sort=False):
        mode, param, c, depth, iters = key
        # Bảng Elo toàn bộ thuật toán trong cấu hình
        all_elo = compute_elo_ratings(part)
        # Bảng Elo riêng cho Round-robin họ MCTS (loại trừ minimax baseline nếu có >= 2 AI khác)
        non_mm = part.loc[part["agent_x"].ne("minimax") & part["agent_o"].ne("minimax")]
        rr_elo = compute_elo_ratings(non_mm) if not non_mm.empty else {}

        for agent, rating in sorted(all_elo.items(), key=lambda kv: -kv[1]):
            rows.append({
                "mode": mode,
                "param": param,
                "c": c,
                "minimax_depth": depth,
                "iterations": iters,
                "agent": agent,
                "elo_all": rating,
                "elo_round_robin": rr_elo.get(agent),
            })
    return pd.DataFrame(rows)


def detect_match_mode(folder, matches):
    """Phát hiện chế độ ghép cặp ('vs_minimax' hay 'round_robin') từ config.json hoặc dữ liệu trận."""
    cfg_path = Path(folder) / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            mode = cfg.get("match_mode")
            if mode in ("vs_minimax", "round_robin"):
                return mode
            if cfg.get("experiment") in ("uct_ablation", "rollout_heuristic_ablation"):
                return "vs_minimax"
        except (OSError, ValueError):
            pass
    if not matches.empty:
        non_mm = matches.loc[matches["agent_x"].ne("minimax") & matches["agent_o"].ne("minimax")]
        if non_mm.empty and (matches["agent_x"].eq("minimax") | matches["agent_o"].eq("minimax")).any():
            return "vs_minimax"
    return "round_robin"


def elo_chart_title(elo_df, match_mode=None):
    is_vs_minimax = (match_mode == "vs_minimax") or not elo_df["elo_round_robin"].notna().any()
    if is_vs_minimax:
        return "Post-hoc Elo Rating (cùng đấu với Minimax)"
    return "Post-hoc Elo Rating (Round-robin)"


def elo_chart(elo_df, output, match_mode=None):
    if elo_df.empty:
        return
    use_rr = (match_mode != "vs_minimax") and elo_df["elo_round_robin"].notna().any()
    col = "elo_round_robin" if use_rr else "elo_all"
    data = elo_df.dropna(subset=[col])
    groups = list(data.groupby(PANEL_COLUMNS + ["iterations"], sort=False))
    if not groups:
        return

    fig, axes = make_axes(len(groups))
    for ax, (key, part) in zip(axes, groups):
        mode, param, c, depth, iters = key
        part = part.sort_values(col, ascending=False)
        positions = list(range(len(part)))
        vals = part[col].tolist()
        agents = part["agent"].tolist()
        colors = [agent_color(a, i) for i, a in enumerate(agents)]
        bars = ax.bar(positions, vals, color=colors, width=0.6)
        ax.axhline(1500.0, color="#64748b", linestyle="--", linewidth=1.0, alpha=0.7)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 4,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.set_xticks(positions)
        ax.set_xticklabels(
            [agent_label(a) for a in agents],
            rotation=25,
            ha="right",
            fontsize=8,
        )
        ax.set_ylabel("Elo Rating")
        ymin = max(700.0, min(vals) - 60.0)
        ymax = min(2300.0, max(vals) + 60.0)
        ax.set_ylim(ymin, ymax)
        ax.set_title(f"{panel_title((mode, param, c, depth))} | I={int(iters)}", fontsize=9)
        ax.grid(axis="y", alpha=0.25)

    save_figure(fig, output, "chart_elo_ratings", elo_chart_title(elo_df, match_mode=match_mode))


def build_info_handling_summary(moves):
    """Tính 4 chỉ số Information Handling theo Mục 8 Thiết kế thí nghiệm."""
    if moves.empty:
        return pd.DataFrame()

    per_match_rows = []
    group_cols = PANEL_COLUMNS + ["iterations", "match_id", "player", "agent"]
    for key, part in moves.sort_values("turn").groupby(group_cols, sort=False):
        mode, param, c, depth, iters, match_id, player, agent = key
        total_decisions = len(part)
        seen_invalid = set()
        invalid_count = 0
        repeated_invalid = 0
        streak = 0
        recovery_times = []
        unrecovered = 0

        for row in part.itertuples():
            if row.event == "lost":
                invalid_count += 1
                pos = (int(row.row), int(row.col))
                if pos in seen_invalid:
                    repeated_invalid += 1
                else:
                    seen_invalid.add(pos)
                streak += 1
            else:
                if streak > 0:
                    recovery_times.append(streak)
                    streak = 0
        if streak > 0:
            unrecovered += 1

        per_match_rows.append({
            "mode": mode,
            "param": param,
            "c": c,
            "minimax_depth": depth,
            "iterations": iters,
            "match_id": match_id,
            "agent": agent,
            "decisions": total_decisions,
            "invalid_moves": invalid_count,
            "invalid_move_rate": invalid_count / total_decisions if total_decisions else 0.0,
            "unique_invalid_positions": len(seen_invalid),
            "repeated_invalid_attempts": repeated_invalid,
            "recovery_episodes": len(recovery_times),
            "recovery_sum": sum(recovery_times),
            "unrecovered_episodes": unrecovered,
        })

    df = pd.DataFrame(per_match_rows)
    agg = df.groupby(
        PANEL_COLUMNS + ["iterations", "agent"],
        as_index=False,
        sort=False,
    ).agg(
        games=("match_id", "size"),
        total_decisions=("decisions", "sum"),
        total_invalid=("invalid_moves", "sum"),
        mean_unique_invalid=("unique_invalid_positions", "mean"),
        total_unique_invalid=("unique_invalid_positions", "sum"),
        mean_repeated_invalid=("repeated_invalid_attempts", "mean"),
        total_repeated_invalid=("repeated_invalid_attempts", "sum"),
        recovery_episodes=("recovery_episodes", "sum"),
        recovery_sum=("recovery_sum", "sum"),
        unrecovered_episodes=("unrecovered_episodes", "sum"),
    )
    agg["invalid_move_rate_pct"] = 100.0 * agg["total_invalid"] / agg["total_decisions"].clip(lower=1)
    agg["mean_recovery_time"] = agg.apply(
        lambda r: (r["recovery_sum"] / r["recovery_episodes"]) if r["recovery_episodes"] > 0 else 0.0,
        axis=1,
    )
    return agg


def build_root_summary(path, matches):
    """Tổng hợp thống kê nút gốc (Root Visits, Root Win Rate, Top-1 Visit Share) trên toàn bộ ván."""
    if not path.is_file():
        return pd.DataFrame()

    lookup = matches.set_index("match_id")
    decision_stats = defaultdict(lambda: {"total_n": 0.0, "children": 0, "sel_n": 0.0, "sel_wr": 0.0, "has_sel": False})

    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"match_id", "turn", "agent", "W", "N", "mean_reward", "selected"}
        if required - set(reader.fieldnames or []):
            return pd.DataFrame()
        for row in reader:
            match_id = int(row["match_id"])
            if match_id not in lookup.index:
                continue
            key = (match_id, int(row["turn"]), row["agent"])
            st = decision_stats[key]
            n_val = float(row["N"])
            st["total_n"] += n_val
            st["children"] += 1
            if int(row["selected"]):
                st["sel_n"] = n_val
                st["sel_wr"] = float(row["mean_reward"])
                st["has_sel"] = True

    if not decision_stats:
        return pd.DataFrame()

    rows = []
    for (match_id, turn, agent), st in decision_stats.items():
        meta = lookup.loc[match_id]
        total_n = st["total_n"]
        rows.append({
            "mode": meta["mode"],
            "param": meta["param"],
            "c": meta["c"],
            "minimax_depth": meta["minimax_depth"],
            "iterations": meta["iterations"],
            "agent": agent,
            "root_visits": total_n,
            "root_children": st["children"],
            "selected_visits": st["sel_n"],
            "selected_win_rate": st["sel_wr"] if st["has_sel"] else float("nan"),
            "top1_visit_share": (st["sel_n"] / total_n) if total_n > 0 else float("nan"),
        })

    df = pd.DataFrame(rows)
    return df.groupby(
        PANEL_COLUMNS + ["iterations", "agent"],
        as_index=False,
        sort=False,
    ).agg(
        decisions=("root_visits", "size"),
        mean_root_visits=("root_visits", "mean"),
        mean_root_children=("root_children", "mean"),
        mean_selected_visits=("selected_visits", "mean"),
        mean_root_win_rate=("selected_win_rate", "mean"),
        mean_top1_visit_share=("top1_visit_share", "mean"),
        std_top1_visit_share=("top1_visit_share", "std"),
    )


def root_charts(path, matches, output):
    if not path.is_file():
        print("  Không có root_stats.csv: bỏ qua biểu đồ nút gốc.")
        return

    lookup = matches.set_index("match_id")
    samples = {}

    # Chọn một quyết định minh họa có nhiều nút con nhất trong vài dòng đầu của mỗi cấu hình luật.
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)

        required = {
            "match_id", "turn", "agent", "row", "col",
            "W", "N", "mean_reward", "selected",
        }
        missing = required - set(reader.fieldnames or [])

        if missing:
            raise ValueError(
                f"root_stats.csv thiếu các cột: {sorted(missing)}"
            )

        for row in reader:
            match_id = int(row["match_id"])
            if match_id not in lookup.index:
                continue

            metadata = lookup.loc[match_id]
            key = tuple(
                metadata[column] for column in PANEL_COLUMNS
            )
            decision = (match_id, int(row["turn"]), row["agent"])

            if key not in samples:
                samples[key] = {
                    "decision": decision,
                    "rows": [],
                }

            if samples[key]["decision"] == decision:
                samples[key]["rows"].append(row)

    if not samples:
        print("  Không có nút con phù hợp để vẽ ví dụ tại gốc.")
        return

    specifications = (
        (
            "N",
            "chart_root_visits_example",
            "Example root visits; orange = selected",
            "Visits",
        ),
        (
            "mean_reward",
            "chart_root_reward_example",
            "Example root reward; orange = selected",
            "Mean reward W/N",
        ),
    )

    for field, filename, title, ylabel in specifications:
        fig, axes = make_axes(len(samples))

        for ax, (key, sample) in zip(axes, samples.items()):
            rows = sorted(
                sample["rows"],
                key=lambda row: float(row["N"]),
                reverse=True,
            )

            values = [float(row[field]) for row in rows]
            labels = [
                f"({row['row']},{row['col']})" for row in rows
            ]
            colors = [
                "#f59e0b" if int(row["selected"]) else "#2563eb"
                for row in rows
            ]

            ax.bar(range(len(rows)), values, color=colors)
            ax.set_xticks(range(len(rows)))
            ax.set_xticklabels(
                labels,
                rotation=45,
                ha="right",
                fontsize=8,
            )
            ax.set_xlabel("Candidate move (row, col)")
            ax.set_ylabel(ylabel)

            match_id, turn, ag = sample["decision"]
            ax.set_title(
                f"{panel_title(key)}\n"
                f"{agent_label(ag)}: match {match_id}, turn {turn}",
                fontsize=9,
            )

        save_figure(fig, output, filename, title)


def validate_and_join(matches, raw_moves):
    require_columns(
        matches,
        PANEL_COLUMNS + [
            "match_id", "iterations", "agent_x", "agent_o",
            "status", "winner", "turns", "placed_moves",
            "lost_x", "lost_o",
        ],
        "match_results.csv",
    )

    require_columns(
        raw_moves,
        [
            "match_id", "turn", "player", "agent", "row", "col", "event",
            "time_ms", "tree_depth", "nodes_created",
            "nodes_visited",
        ],
        "move_metrics.csv",
    )

    if matches["match_id"].duplicated().any():
        raise ValueError("match_id bị trùng trong kết quả trận.")

    allowed_statuses = ["completed", "error", "turn_limit"]
    if not matches["status"].isin(allowed_statuses).all():
        raise ValueError("Có trạng thái trận không hợp lệ.")

    valid = matches.loc[
        matches["status"].eq("completed")
    ].copy()

    if valid.empty:
        raise ValueError("Không có ván hoàn thành để vẽ.")

    if not valid["winner"].isin([-1, 0, 1]).all():
        raise ValueError("Ván completed có winner không hợp lệ.")

    expected_turns = (
        valid["placed_moves"]
        + valid["lost_x"]
        + valid["lost_o"]
    )
    if not valid["turns"].eq(expected_turns).all():
        raise ValueError(
            "Số lượt không khớp số quân đặt + số lần mất lượt."
        )

    full_information = valid["mode"].isin(["basic", "blocked"])
    unexpected_losses = valid.loc[
        full_information, ["lost_x", "lost_o"]
    ]

    if (unexpected_losses.to_numpy() != 0).any():
        raise ValueError(
            "Luật basic/blocked xuất hiện mất lượt bất thường."
        )

    metadata = PANEL_COLUMNS + [
        "match_id", "iterations", "agent_x", "agent_o"
    ]

    raw_moves_clean = raw_moves.drop(columns=["iterations"], errors="ignore")
    moves = raw_moves_clean.merge(
        valid[metadata],
        on="match_id",
        how="inner",
        validate="many_to_one",
    )

    if moves[["match_id", "turn"]].duplicated().any():
        raise ValueError("Có lượt được ghi trùng.")

    if not moves["player"].isin([1, -1]).all():
        raise ValueError("Màu người chơi không hợp lệ.")

    if not moves["event"].isin(["move", "lost"]).all():
        raise ValueError("Có event không hợp lệ.")

    if (
        moves["time_ms"].isna().any()
        or not moves["time_ms"].map(math.isfinite).all()
        or (moves["time_ms"] < 0).any()
    ):
        raise ValueError("Thời gian tìm nước thiếu hoặc không hợp lệ.")

    expected_agent = moves["agent_x"].where(
        moves["player"].eq(1),
        moves["agent_o"],
    )
    if not moves["agent"].eq(expected_agent).all():
        raise ValueError("Tên AI không khớp bên X/O.")

    recorded_turns = moves.groupby("match_id").size()
    actual_turns = valid["match_id"].map(
        recorded_turns
    ).fillna(0)

    if not actual_turns.eq(valid["turns"]).all():
        raise ValueError(
            "Số dòng nước đi không khớp số lượt của trận."
        )

    for player, column in ((1, "lost_x"), (-1, "lost_o")):
        lost_rows = moves.loc[
            moves["player"].eq(player)
            & moves["event"].eq("lost")
        ]
        counts = lost_rows.groupby("match_id").size()
        actual = valid["match_id"].map(counts).fillna(0)

        if not actual.eq(valid[column]).all():
            raise ValueError(
                f"Bộ đếm {column} không khớp lịch sử nước đi."
            )

    return valid, moves


def _add_rate_ci(summary):
    summary["win_pct"] = 100.0 * summary["wins"] / summary["games"]
    summary["draw_pct"] = 100.0 * summary["draws"] / summary["games"]
    summary["loss_pct"] = 100.0 * summary["losses"] / summary["games"]
    summary["score_pct"] = 100.0 * (summary["wins"] + 0.5 * summary["draws"]) / summary["games"]
    p_win = summary["wins"] / summary["games"]
    summary["win_ci95_pct"] = 196.0 * (p_win * (1.0 - p_win) / summary["games"]).pow(0.5)
    summary["score_ci95_pct"] = 196.0 * summary["score_std"].fillna(0.0) / summary["games"].pow(0.5)
    return summary


def build_matchup_summary(matches):
    perspectives = []

    for player, own, opponent in (
        (1, "agent_x", "agent_o"),
        (-1, "agent_o", "agent_x"),
    ):
        frame = matches.copy()
        frame["agent"] = frame[own]
        frame["opponent"] = frame[opponent]
        frame["win"] = frame["winner"].eq(player).astype(int)
        frame["draw"] = frame["winner"].eq(0).astype(int)
        frame["loss"] = frame["winner"].eq(-player).astype(int)
        frame["score"] = frame["win"] + 0.5 * frame["draw"]
        perspectives.append(frame)

    players = pd.concat(perspectives, ignore_index=True)

    summary = players.groupby(
        PANEL_COLUMNS + ["iterations", "agent", "opponent"],
        as_index=False,
        sort=False,
    ).agg(
        games=("match_id", "size"),
        wins=("win", "sum"),
        draws=("draw", "sum"),
        losses=("loss", "sum"),
        score_std=("score", "std"),
    )
    overall = players.groupby(
        PANEL_COLUMNS + ["iterations", "agent"],
        as_index=False,
        sort=False,
    ).agg(
        games=("match_id", "size"),
        wins=("win", "sum"),
        draws=("draw", "sum"),
        losses=("loss", "sum"),
        score_std=("score", "std"),
    )
    return _add_rate_ci(summary), _add_rate_ci(overall)


def build_search_summary(moves):
    moves = moves.copy()
    moves["lost"] = moves["event"].eq("lost").astype(int)

    summary = moves.groupby(
        PANEL_COLUMNS + ["iterations", "agent"],
        as_index=False,
        sort=False,
    ).agg(
        time_ms=("time_ms", "mean"),
        time_ms_std=("time_ms", "std"),
        tree_depth=("tree_depth", "mean"),
        tree_depth_std=("tree_depth", "std"),
        nodes_created=("nodes_created", "mean"),
        nodes_created_std=("nodes_created", "std"),
        nodes_visited=("nodes_visited", "mean"),
        nodes_visited_std=("nodes_visited", "std"),
        lost_rate=("lost", "mean"),
        search_calls=("turn", "size"),
    )

    summary["time_ms_ci95"] = 1.96 * summary["time_ms_std"].fillna(0.0) / summary["search_calls"].pow(0.5)
    summary["lost_pct"] = 100.0 * summary["lost_rate"]
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Kiểm tra CSV và vẽ benchmark các biến thể."
    )
    parser.add_argument(
        "--input",
        help=(
            "Thư mục kết quả cần vẽ. "
            "Bỏ trống để chọn lần chạy mới nhất."
        ),
    )
    args = parser.parse_args()

    folder = find_run(args.input)

    matches = pd.read_csv(
        folder / "match_results.csv",
        encoding="utf-8-sig",
    )
    raw_moves = pd.read_csv(
        folder / "move_metrics.csv",
        encoding="utf-8-sig",
    )

    valid, moves = validate_and_join(matches, raw_moves)

    output = folder / "plots"
    output.mkdir(exist_ok=True)

    print(f"Đọc kết quả: {folder}", flush=True)
    print(
        f"Tổng={len(matches)}, "
        f"hoàn thành={len(valid)}, "
        f"lỗi={matches['status'].eq('error').sum()}, "
        f"vượt lượt={matches['status'].eq('turn_limit').sum()}",
        flush=True,
    )

    status_counts = (
        matches["status"]
        .value_counts()
        .rename_axis("status")
        .reset_index(name="games")
    )
    status_counts.to_csv(
        output / "run_status.csv",
        index=False,
        encoding="utf-8-sig",
    )

    matchups, overall = build_matchup_summary(valid)
    costs = build_search_summary(moves)
    elo_df = build_elo_summary(valid)
    info_df = build_info_handling_summary(moves)
    root_agg = build_root_summary(folder / "root_stats.csv", valid)

    matchups.to_csv(output / "plot_matchup_summary.csv", index=False, encoding="utf-8-sig")
    overall.to_csv(output / "plot_overall_summary.csv", index=False, encoding="utf-8-sig")
    costs.to_csv(output / "plot_search_metrics.csv", index=False, encoding="utf-8-sig")
    elo_df.to_csv(output / "plot_elo_ratings.csv", index=False, encoding="utf-8-sig")
    info_df.to_csv(output / "plot_info_handling.csv", index=False, encoding="utf-8-sig")
    if not root_agg.empty:
        root_agg.to_csv(output / "plot_root_summary.csv", index=False, encoding="utf-8-sig")

    if "peak_ram_mb" in valid.columns and valid["peak_ram_mb"].notna().any():
        ram_df = valid.groupby(PANEL_COLUMNS + ["iterations"], as_index=False, sort=False).agg(
            mean_peak_ram_mb=("peak_ram_mb", "mean"),
            max_peak_ram_mb=("peak_ram_mb", "max"),
        )
        ram_df.to_csv(output / "plot_ram_summary.csv", index=False, encoding="utf-8-sig")

    # 1. Biểu đồ tổng hợp chung (hoạt động cho cả Phase 1 UCT Ablation, ImIn và Full-info)
    match_mode = detect_match_mode(folder, valid)
    line_chart(
        overall,
        "score_pct",
        output,
        "chart_overall_score_rate",
        "Overall score rate (win=1, draw=0.5)",
        "Score (%)",
        percentage=True,
    )
    outcome_chart(
        overall,
        output,
        filename="chart_overall_outcomes",
        title="Overall win / draw / loss breakdown",
    )
    elo_chart(elo_df, output, match_mode=match_mode)

    # 2. So sánh chất lượng chơi với cùng đối thủ Alpha-beta (nếu có minimax)
    reference = matchups.loc[
        matchups["opponent"].eq("minimax")
    ].copy()

    if not reference.empty:
        line_chart(
            reference,
            "win_pct",
            output,
            "chart_win_rate_vs_minimax",
            "Win rate against Alpha-beta",
            "Win rate (%)",
            percentage=True,
        )

        line_chart(
            reference,
            "score_pct",
            output,
            "chart_score_rate_vs_minimax",
            "Score against Alpha-beta: win=1, draw=0.5",
            "Score (%)",
            percentage=True,
        )

        outcome_chart(reference, output)

    # 3. Chi phí tìm kiếm & Information Handling
    specifications = (
        (
            "time_ms",
            "chart_time_per_move",
            "Mean search time across games",
            "Time per search (ms)",
        ),
        (
            "lost_pct",
            "chart_lost_turn_rate",
            "Invalid move rate (lost turns / decisions)",
            "Invalid move rate (%)",
        ),
        (
            "tree_depth",
            "chart_tree_depth",
            "Mean observed search-tree depth",
            "Mean tree depth",
        ),
        (
            "nodes_created",
            "chart_mcts_nodes_created",
            "MCTS family: mean tree nodes created per search",
            "Nodes created",
        ),
        (
            "nodes_visited",
            "chart_minimax_nodes_visited",
            "Alpha-beta: mean nodes visited per search",
            "Nodes visited",
        ),
    )

    for value, filename, title, ylabel in specifications:
        line_chart(
            costs,
            value,
            output,
            filename,
            title,
            ylabel,
            lost_percentage=(value == "lost_pct"),
        )

    # 4. Biểu đồ Information Handling chi tiết khi có chế độ ImIn
    imin_info = info_df.loc[info_df["mode"].isin(["memory", "hidden"])].copy()
    if not imin_info.empty:
        line_chart(
            imin_info,
            "mean_repeated_invalid",
            output,
            "chart_repeated_invalid_attempts",
            "Mean repeated invalid attempts per game",
            "Repeated invalid attempts",
        )
        line_chart(
            imin_info,
            "mean_recovery_time",
            output,
            "chart_recovery_time",
            "Mean recovery time after invalid feedback",
            "Decisions to recover",
        )

    if not root_agg.empty:
        line_chart(
            root_agg,
            "mean_top1_visit_share",
            output,
            "chart_root_visit_concentration",
            "Root top-1 visit concentration (selected N / total N)",
            "Top-1 visit share",
        )

    root_charts(folder / "root_stats.csv", valid, output)

    print(f"\nHoàn tất! Biểu đồ nằm tại:\n{output}")
    print("Mỗi biểu đồ có bản PNG 300 dpi và PDF.")
    print("CSV tổng hợp: plot_matchup_summary.csv, plot_overall_summary.csv, "
          "plot_elo_ratings.csv, plot_search_metrics.csv, plot_info_handling.csv, plot_root_summary.csv")
    print("Các trận error/turn_limit được loại khỏi phép tính.")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"Lỗi: {exc}")

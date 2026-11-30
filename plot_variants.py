import argparse
import csv
import math
from pathlib import Path

import matplotlib

# Lưu biểu đồ ra file, không cần mở cửa sổ giao diện.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


PANEL_COLUMNS = ["mode", "param", "c", "minimax_depth"]

AGENT_LABELS = {
    "mcts_random": "MCTS random",
    "mcts_heuristic": "MCTS heuristic",
    "mcts_eval": "MCTS eval",
    "minimax": "Alpha-beta",
}

AGENT_COLORS = {
    "mcts_random": "#2563eb",
    "mcts_heuristic": "#ea580c",
    "mcts_eval": "#16a34a",
    "minimax": "#9333ea",
}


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
        for agent in AGENT_LABELS:
            series = part.loc[part["agent"].eq(agent)]
            if series.empty:
                continue

            series = series.sort_values("iterations")

            ax.plot(
                series["iterations"],
                series[value],
                marker="o",
                linewidth=1.8,
                label=AGENT_LABELS[agent],
                color=AGENT_COLORS[agent],
            )

        ax.set_title(panel_title(key), fontsize=10)
        ax.set_xlabel("MCTS iterations requested")
        ax.set_ylabel(ylabel)
        ax.set_xticks(sorted(part["iterations"].unique()))
        ax.set_ylim(bottom=0)

        if percentage:
            ax.set_ylim(0, 100)
        elif lost_percentage:
            # Trường hợp blocked có tất cả giá trị bằng 0:
            # giữ trục tung dễ đọc thay vì tự co về khoảng rất nhỏ.
            upper = max(5.0, float(part[value].max()) * 1.15)
            ax.set_ylim(0, min(100.0, upper))

        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    save_figure(fig, output, filename, title)


def outcome_chart(data, output):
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
            f"{row.agent.removeprefix('mcts_')}\n"
            f"I={int(row.iterations)}, n={int(row.games)}"
            for row in part.itertuples()
        ]

        ax.set_xticks(positions)
        ax.set_xticklabels(
            labels,
            rotation=40,
            ha="right",
            fontsize=8,
        )
        ax.set_ylim(0, 100)
        ax.set_ylabel("Completed games (%)")
        ax.set_title(panel_title(key), fontsize=10)
        ax.legend(fontsize=8)

    save_figure(
        fig,
        output,
        "chart_outcomes_vs_minimax",
        "Win / draw / loss against Alpha-beta",
    )


def root_charts(path, matches, output):
    if not path.is_file():
        print("  Không có root_stats.csv: bỏ qua biểu đồ nút gốc.")
        return

    lookup = matches.set_index("match_id")
    samples = {}

    # Chọn một quyết định có nút con của MCTS random
    # cho mỗi cấu hình luật. Đây là biểu đồ minh họa,
    # không phải số liệu trung bình toàn bộ trận.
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
            if row["agent"] != "mcts_random":
                continue

            match_id = int(row["match_id"])
            if match_id not in lookup.index:
                continue

            metadata = lookup.loc[match_id]
            key = tuple(
                metadata[column] for column in PANEL_COLUMNS
            )
            decision = (match_id, int(row["turn"]))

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

            match_id, turn = sample["decision"]
            ax.set_title(
                f"{panel_title(key)}\n"
                f"MCTS random: match {match_id}, turn {turn}",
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
            "match_id", "turn", "player", "agent", "event",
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

    moves = raw_moves.merge(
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
    )

    summary["win_pct"] = (
        100 * summary["wins"] / summary["games"]
    )
    summary["draw_pct"] = (
        100 * summary["draws"] / summary["games"]
    )
    summary["loss_pct"] = (
        100 * summary["losses"] / summary["games"]
    )
    summary["score_pct"] = (
        100
        * (summary["wins"] + 0.5 * summary["draws"])
        / summary["games"]
    )

    return summary


def build_search_summary(moves):
    moves = moves.copy()
    moves["lost"] = moves["event"].eq("lost").astype(int)

    summary = moves.groupby(
        PANEL_COLUMNS + ["iterations", "agent"],
        as_index=False,
        sort=False,
    ).agg(
        time_ms=("time_ms", "mean"),
        tree_depth=("tree_depth", "mean"),
        nodes_created=("nodes_created", "mean"),
        nodes_visited=("nodes_visited", "mean"),
        lost_rate=("lost", "mean"),
        search_calls=("turn", "size"),
    )

    summary["lost_pct"] = 100 * summary["lost_rate"]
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

    matchups = build_matchup_summary(valid)
    costs = build_search_summary(moves)

    matchups.to_csv(
        output / "plot_matchup_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    costs.to_csv(
        output / "plot_search_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # So sánh chất lượng chơi với cùng đối thủ Alpha-beta.
    reference = matchups.loc[
        matchups["opponent"].eq("minimax")
    ].copy()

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

    # Chi phí được tính trên tất cả lượt tìm kiếm
    # thuộc các trận hoàn thành trong lịch đấu vòng tròn.
    specifications = (
        (
            "time_ms",
            "chart_time_per_move",
            "Mean search time across round-robin games",
            "Time per search (ms)",
        ),
        (
            "lost_pct",
            "chart_lost_turn_rate",
            "Lost turns across round-robin games",
            "Lost turns / search calls (%)",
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
            "MCTS: mean tree nodes created per search",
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

    root_charts(folder / "root_stats.csv", valid, output)

    print(f"\nHoàn tất! Biểu đồ nằm tại:\n{output}")
    print("Mỗi biểu đồ có bản PNG 300 dpi và PDF.")
    print("plot_matchup_summary.csv: kết quả theo từng đối thủ.")
    print("plot_search_metrics.csv: số liệu chi phí tìm kiếm.")
    print("Các trận error/turn_limit được loại khỏi phép tính.")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"Lỗi: {exc}")
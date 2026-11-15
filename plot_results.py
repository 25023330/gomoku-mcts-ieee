import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Cấu hình font chữ chuẩn cho báo cáo khoa học
plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
})

df_match = pd.read_csv("data/match_results.csv")
df_move = pd.read_csv("data/move_metrics.csv")
Path("data").mkdir(exist_ok=True)

# ---------------------------------------------------------
# 1. BIỂU ĐỒ WIN RATE (%) THEO SỐ VÒNG LẶP (ITERATIONS)
# ---------------------------------------------------------
win_x = df_match.assign(agent=df_match["agent_x"], score=(df_match["winner"] == 1).astype(float))
win_o = df_match.assign(agent=df_match["agent_o"], score=(df_match["winner"] == -1).astype(float))

# Tính 0.5 điểm cho các ván hòa
is_draw = df_match["winner"] == 0
win_x.loc[is_draw, "score"] = 0.5
win_o.loc[is_draw, "score"] = 0.5

df_all = pd.concat([win_x, win_o], ignore_index=True)
win_rate = (df_all.groupby(["iterations", "agent"])["score"].mean() * 100).unstack()

plt.figure(figsize=(9.5, 5.5))
ax = win_rate.plot(kind="bar", ax=plt.gca(), rot=0, width=0.78, edgecolor="black", linewidth=0.5)

# Hiển thị số % trên đầu mỗi cột
for container in ax.containers:
    ax.bar_label(container, fmt="%.1f", fontsize=8, padding=2)

plt.title("Win Rate Comparison Across MCTS Iterations")
plt.xlabel("MCTS Iterations")
plt.ylabel("Win Rate (%)")
plt.ylim(0, 115)
plt.legend(title="Algorithm", loc="upper right", ncol=2)
plt.grid(axis="y", linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig("data/chart_win_rate.png", dpi=300)
plt.close()

# Tách dữ liệu riêng cho MCTS và Minimax
df_mcts = df_move[df_move["iterations"] > 0]
df_minimax = df_move[df_move["agent_name"] == "minimax"]
iters_ticks = sorted(df_mcts["iterations"].unique())

# ---------------------------------------------------------
# 2. BIỂU ĐỒ TREE DEPTH TRUNG BÌNH
# ---------------------------------------------------------
depth_summary = df_mcts.groupby(["iterations", "agent_name"])["tree_depth"].mean().unstack()

plt.figure(figsize=(8.5, 5))
depth_summary.plot(marker="s", linewidth=2, markersize=6, ax=plt.gca())
plt.title("Average Max Search Tree Depth vs. Iterations")
plt.xlabel("MCTS Iterations")
plt.ylabel("Average Tree Depth")
plt.xticks(iters_ticks)
plt.legend(title="Algorithm")
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig("data/chart_tree_depth.png", dpi=300)
plt.close()

# ---------------------------------------------------------
# 3. BIỂU ĐỒ TIME / MOVE (ms)
# ---------------------------------------------------------
time_summary = df_mcts.groupby(["iterations", "agent_name"])["time_ms"].mean().unstack()

plt.figure(figsize=(8.5, 5))
ax = plt.gca()
time_summary.plot(marker="o", linewidth=2, markersize=6, ax=ax)

if not df_minimax.empty:
    mm_time = df_minimax["time_ms"].mean()
    ax.axhline(
        mm_time,
        color="gray",
        linestyle="--",
        linewidth=1.6,
        label=f"minimax ({mm_time:.2f} ms)",
    )

plt.title("Average Time per Move vs. Iterations")
plt.xlabel("MCTS Iterations")
plt.ylabel("Time per Move (ms)")
plt.xticks(iters_ticks)
plt.legend(title="Algorithm")
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig("data/chart_time_per_move.png", dpi=300)
plt.close()

# In bảng tổng hợp số liệu ra Terminal để tiện đưa vào báo cáo
print("\n=== BẢNG TỔNG HỢP WIN RATE (%) ===")
print(win_rate.round(2))
print("\n=== BẢNG TỔNG HỢP TREE DEPTH TRUNG BÌNH ===")
print(depth_summary.round(2))
print("\n=== BẢNG TỔNG HỢP TIME / MOVE (ms) ===")
print(time_summary.round(2))
if not df_minimax.empty:
    print(f"Minimax trung bình: {df_minimax['time_ms'].mean():.2f} ms/nước")

print("\nĐã xuất xong 3 biểu đồ độ phân giải 300 DPI vào thư mục data/!")
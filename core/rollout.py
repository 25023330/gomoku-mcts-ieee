import math
import random

def _as_reward(winner):
    #Phần thưởng của X (người đi trước): thắng 1, hòa 0.5, thua 0
    return 0.5 if winner == 0 else (1.0 if winner == 1 else 0.0)


def random_rollout(state, rng=random):
    #Rollout ngẫu nhiên: mỗi nước chọn ngẫu nhiên trong các ô ứng viên
    g = state.copy()
    while g.check_winner() is None:
        g.place(rng.choice(g.legal_cells()))
    return _as_reward(g.check_winner())


def heuristic_rollout(state, rng=random, sample=3, max_plies=None, eval_scale=2000.0):
    g = state.copy()
    k1 = g.win_chain - 1
    cells = g.cells
    threats = {1: set(g.winning_cells(1)), -1: set(g.winning_cells(-1))}

    plies = 0
    while g.check_winner() is None:
        if max_plies is not None and plies >= max_plies:
            return 1.0 / (1.0 + math.exp(-g.score / eval_scale))   # cắt ngắn: chấm điểm bằng lượng giá tĩnh
        plies += 1
        p = g.current_player
        move = None
        for cell in threats[p]: # 1. thắng ngay
            if cells[cell] == 0:
                move = cell
                break
        if move is None:
            for cell in threats[-p]: # 2. chặn
                if cells[cell] == 0:
                    move = cell
                    break
        if move is None: # 3. chọn theo điểm
            legal = g.legal_cells()
            best, best_s = None, -1
            for _ in range(min(sample, len(legal))):
                c = legal[int(rng.random() * len(legal))]
                s = g.cell_score(c, p)
                if s > best_s:
                    best, best_s = c, s
            move = best

        g.place(move)

        # Nước vừa đánh có tạo thêm cửa sổ "k-1 quân, 0 quân đối thủ" nào không?
        mine, theirs = (g.cx, g.co) if p == 1 else (g.co, g.cx)
        for w in g._win_of[move]:
            if mine[w] == k1 and theirs[w] == 0:
                for i in g._windows[w]:
                    if cells[i] == 0:
                        threats[p].add(i)
                        break
    return _as_reward(g.check_winner())


def eval_rollout(state, rng=random, eval_scale=3000.0):
    x = max(-50.0, min(50.0, state.score / eval_scale))
    return 1.0 / (1.0 + math.exp(-x))


ROLLOUTS = {"random": random_rollout, "heuristic": heuristic_rollout, "eval": eval_rollout}
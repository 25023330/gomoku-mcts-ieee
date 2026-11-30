import math
import random

def _as_reward(winner):
    #Phần thưởng của X (người đi trước): thắng 1, hòa 0.5, thua 0
    return 0.5 if winner == 0 else (1.0 if winner == 1 else 0.0)

def random_rollout(state, rng=random, seed=None):
    if seed is not None:
        rng = random.Random(seed)
    elif isinstance(rng, int):
        rng = random.Random(rng)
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

def adv_heuristic_rollout(state, rng=random, sample=3, max_plies=None, eval_scale=2000.0):
    g = state.copy()
    k1 = g.win_chain - 1
    cells = g.cells
    threats = {1: set(g.winning_cells(1)), -1: set(g.winning_cells(-1))}

    plies = 0
    while g.check_winner() is None:
        if max_plies is not None and plies >= max_plies:
            return 1.0 / (1.0 + math.exp(-g.score / eval_scale))
        plies += 1
        p = g.current_player
        move = None

        border = _border_cells(g)

        def in_border(idx):
            return True if border is None else (idx in border)

        # 1. Thắng ngay (ưu tiên trong vùng biên + 1 ô)
        for cell in threats[p]:
            if cells[cell] == 0 and in_border(cell):
                move = cell
                break
        if move is None:
            for cell in threats[p]:
                if cells[cell] == 0:
                    move = cell
                    break

        # 2. Chặn nước thắng ngay của đối thủ (ưu tiên trong vùng biên + 1 ô)
        if move is None:
            for cell in threats[-p]:
                if cells[cell] == 0 and in_border(cell):
                    move = cell
                    break
        if move is None:
            for cell in threats[-p]:
                if cells[cell] == 0:
                    move = cell
                    break

        # 3. Chọn nước theo điểm heuristic trong tập hợp ô trống thuộc vùng biên + 1 ô
        if move is None:
            all_legal = g.legal_cells()
            candidates = [idx for idx in all_legal if in_border(idx)]
            if not candidates:
                candidates = all_legal
            best, best_s = None, -1
            for _ in range(min(sample, len(candidates))):
                c = candidates[int(rng.random() * len(candidates))]
                s = g.cell_score(c, p)
                if s > best_s:
                    best, best_s = c, s
            move = best if best is not None else candidates[0]

        g.place(move)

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

def _border_cells(g):
    n = g.size
    cells = g.cells
    border = set()
    for idx, v in enumerate(cells):
        if v in (1, -1):
            border.add(idx)
            r, c = divmod(idx, n)
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < n and 0 <= nc < n:
                        border.add(nr * n + nc)
    return border if border else None

ROLLOUTS = {
    "random": random_rollout,
    "heuristic": heuristic_rollout,
    "adv_heuristic": adv_heuristic_rollout,
    "eval": eval_rollout,
}
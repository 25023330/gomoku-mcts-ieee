from functools import lru_cache

_DIRS = ((0, 1), (1, 0), (1, 1), (1, -1)) # ngang, dọc, chéo xuống, chéo lên

@lru_cache(maxsize=None)
def weights(k):
    #Giá trị cửa sổ theo số quân cùng màu: [0, 1, 10, 100, 1000, 100000] khi k=5
    w = [0] + [10 ** (i - 1) for i in range(1, k)]
    w.append(100 * w[-1])
    return tuple(w)

BLOCKED = 2   # giá trị của ô bị cấm / ô đã biết là có quân nhưng không rõ màu (trong cells)


@lru_cache(maxsize=256)
def _tables(n, k, radius, blocked=frozenset()):
    #Bảng tra dùng chung cho mọi ván cùng kích thước và cùng tập ô cấm (tính 1 lần)
    W = weights(k)
    # val[x][o]: giá trị 1 cửa sổ có x quân X và o quân O (góc nhìn X). Cửa sổ lẫn 2 màu = 0.
    val = tuple(tuple(W[x] if o == 0 else (-W[o] if x == 0 else 0) for o in range(k + 1))
                for x in range(k + 1))
    att = tuple(W[a + 1] for a in range(k))               # lợi ích khi thêm 1 quân của mình
    dfn = tuple((W[b + 1] * 9) // 10 for b in range(k))   # lợi ích khi chặn đối thủ (thấp hơn tấn công 1 chút)

    windows = []
    for r in range(n):
        for c in range(n):
            for dr, dc in _DIRS:
                er, ec = r + (k - 1) * dr, c + (k - 1) * dc
                if 0 <= er < n and 0 <= ec < n:
                    cells_w = tuple((r + i * dr) * n + (c + i * dc) for i in range(k))
                    if not blocked.intersection(cells_w):   # cửa sổ chứa ô cấm không bao giờ đủ quân -> bỏ
                        windows.append(cells_w)
    win_of = [[] for _ in range(n * n)]
    for w, cells in enumerate(windows):
        for cell in cells:
            win_of[cell].append(w)

    neigh = None
    if radius is not None:
        neigh = []
        for idx in range(n * n):
            r, c = divmod(idx, n)
            neigh.append(tuple((r + dr) * n + (c + dc)
                               for dr in range(-radius, radius + 1)
                               for dc in range(-radius, radius + 1)
                               if (dr or dc) and 0 <= r + dr < n and 0 <= c + dc < n))
    return tuple(windows), tuple(tuple(x) for x in win_of), (tuple(neigh) if neigh else None), val, att, dfn


class TicTacToeGame:
    def __init__(self, size=10, win_chain=5, radius=2, blocked=(), open_center_span=0):
        if win_chain > size:
            raise ValueError("win_chain không được lớn hơn size")
        self.size = size
        self.win_chain = win_chain
        self.radius = radius          # None = không cắt tỉa (mọi ô trống đều là nước hợp lệ)
        self.open_center_span = open_center_span  # >0: khi bàn trống, mở rộng nước đầu ra vùng (2*span)² quanh tâm
        self.blocked = frozenset(blocked)   # các ô bị cấm: không ai được đánh vào (chỉ số r*size + c)
        if any(not (0 <= b < size * size) for b in self.blocked):
            raise ValueError("Ô cấm nằm ngoài bàn cờ")
        (self._windows, self._win_of, self._neigh,
         self._val, self._att, self._dfn) = _tables(size, win_chain, radius, self.blocked)
        self._playable = size * size - len(self.blocked)   # số ô có thể có quân khi bàn đầy
        n_win = len(self._windows)
        self.cells = [0] * (size * size) # 0 trống, 1 = X, -1 = O, 2 = ô cấm (mảng phẳng, chỉ số = r*size + c)
        for b in self.blocked:
            self.cells[b] = BLOCKED
        self.cx = [0] * n_win
        self.co = [0] * n_win
        self.cand = set()
        self.score = 0
        self.current_player = 1
        self.last_move = None
        self.move_count = 0
        self._winner = None

    @property
    def board(self):
        #Bàn cờ dạng 2 chiều board[r][c] (chỉ để đọc / hiển thị)
        n = self.size
        return [self.cells[r * n:(r + 1) * n] for r in range(n)]

    def get_legal_actions(self):
        return [divmod(i, self.size) for i in self.legal_cells()]

    def make_move(self, action):
        return self.play(action[0] * self.size + action[1])

    def check_winner(self):
        return self._winner

    def is_terminal(self):
        return self._winner is not None

    def legal_cells(self):
        if self._winner is not None:
            return []
        if self._neigh is None:
            return [i for i, v in enumerate(self.cells) if v == 0]
        if self.move_count == 0:
            if self.open_center_span > 0:
                mid = self.size // 2
                lo = max(0, mid - self.open_center_span)
                hi = min(self.size, mid + self.open_center_span)
                center_cells = [
                    r * self.size + c
                    for r in range(lo, hi)
                    for c in range(lo, hi)
                    if self.cells[r * self.size + c] == 0
                ]
                if center_cells:
                    return center_cells
            return [self._center_cell()] # nước đầu: ô giữa bàn (hoặc ô trống gần giữa nhất nếu ô giữa bị cấm)
        if self.cand:
            return list(self.cand)
        return [i for i, v in enumerate(self.cells) if v == 0] # dự phòng

    def _center_cell(self):
        n = self.size
        mid = n // 2
        return min((i for i, v in enumerate(self.cells) if v == 0),
                   key=lambda i: (divmod(i, n)[0] - mid) ** 2 + (divmod(i, n)[1] - mid) ** 2)

    def copy(self):
        g = TicTacToeGame.__new__(TicTacToeGame)
        g.__dict__.update(self.__dict__) # bảng tra dùng chung (bất biến) nên chỉ cần copy nông
        g.cells = self.cells[:]
        g.cx = self.cx[:]
        g.co = self.co[:]
        g.cand = set(self.cand)
        return g

    def play(self, idx):
        #Trả về trạng thái mới sau khi người đang đến lượt đánh vào ô idx
        if self._winner is not None:
            raise ValueError("Ván cờ đã kết thúc")
        if not (0 <= idx < len(self.cells)) or self.cells[idx] != 0:
            raise ValueError(f"Nước đi không hợp lệ: {idx}")
        g = self.copy()
        g.place(idx)
        return g

    def place(self, idx):
        #Đánh vào ô idx ngay trên trạng thái này (dùng trong rollout để khỏi copy mỗi nước)
        p = self.current_player
        k = self.win_chain
        val = self._val
        score = self.score
        won = False
        cx, co = self.cx, self.co
        if p == 1:
            for w in self._win_of[idx]:
                x, o = cx[w], co[w]
                score += val[x + 1][o] - val[x][o]
                cx[w] = x + 1
                if x + 1 == k:
                    won = True
        else:
            for w in self._win_of[idx]:
                x, o = cx[w], co[w]
                score += val[x][o + 1] - val[x][o]
                co[w] = o + 1
                if o + 1 == k:
                    won = True
        self.score = score
        self.cells[idx] = p
        self.last_move = divmod(idx, self.size)
        self.move_count += 1
        if self._neigh is not None:
            cand, cells = self.cand, self.cells
            cand.discard(idx)
            for nb in self._neigh[idx]:
                if cells[nb] == 0:
                    cand.add(nb)
        if won:
            self._winner = p
        elif self.move_count == self._playable:
            self._winner = 0
        self.current_player = -p

    def winning_cells(self, player):
        #Các ô mà player đánh vào là thắng ngay (cửa sổ có k-1 quân của họ, 0 quân đối thủ)
        k1 = self.win_chain - 1
        mine, theirs = (self.cx, self.co) if player == 1 else (self.co, self.cx)
        cells = self.cells
        res = set()
        for w, (a, b) in enumerate(zip(mine, theirs)):
            if a == k1 and b == 0:
                for i in self._windows[w]:
                    if cells[i] == 0:
                        res.add(i)
                        break
        return list(res)

    def _scan(self, player):
        k1, k2 = self.win_chain - 1, self.win_chain - 2
        mine, theirs = (self.cx, self.co) if player == 1 else (self.co, self.cx)
        cells, windows = self.cells, self._windows
        wins, gives = set(), {}
        for w, (a, b) in enumerate(zip(mine, theirs)):
            if b == 0:
                if a == k1:
                    for i in windows[w]:
                        if cells[i] == 0:
                            wins.add(i)
                            break
                elif a == k2:
                    e0, e1 = [i for i in windows[w] if cells[i] == 0]
                    gives.setdefault(e0, set()).add(e1)
                    gives.setdefault(e1, set()).add(e0)
        return wins, gives

    def double_threat_cells(self, player):
        return [c for c, g in self._scan(player)[1].items() if len(g) >= 2]

    def forced_moves(self):
        me = self.current_player
        my_wins, my_gives = self._scan(me)
        if my_wins:
            return list(my_wins)[:1]
        op_wins, op_gives = self._scan(-me)
        if op_wins:
            return list(op_wins)
        mine = [c for c, g in my_gives.items() if len(g) >= 2]
        if mine:
            return mine[:1]
        if not any(len(g) >= 2 for g in op_gives.values()):
            return []
        safe = []
        for m in set(op_gives) | set(my_gives):
            g = self.play(m)
            if g.is_terminal() or g.winning_cells(me) or not g.double_threat_cells(-me):
                safe.append(m)
        return safe

    def cell_score(self, idx, player):
        mine, theirs = (self.cx, self.co) if player == 1 else (self.co, self.cx)
        att, dfn = self._att, self._dfn
        s = 0
        for w in self._win_of[idx]:
            a, b = mine[w], theirs[w]
            if b == 0:
                s += att[a]
            if a == 0:
                s += dfn[b]
        return s

    def __str__(self):
        sym = {0: ".", 1: "X", -1: "O", BLOCKED: "#"}
        n = self.size
        return "\n".join(" ".join(sym[self.cells[r * n + c]] for c in range(n)) for r in range(n))
import random
from dataclasses import dataclass
from games.tictactoe import TicTacToeGame, BLOCKED

@dataclass(frozen=True)
class ModeInfo:
    key: str
    title: str
    subtitle: str            # mô tả ngắn hiển thị trên nút
    param_label: str = ""    # tên tham số N ("" = không có)
    param_min: int = 0
    param_max: int = 0
    param_default: int = 0

MODES = {
    "basic": ModeInfo("basic", "Basic", "Luật gốc: thông tin đầy đủ, 10×10, 5 quân thẳng hàng"),
    "blocked": ModeInfo("blocked", "Cấm ô ngẫu nhiên",
                        "Mỗi ván có N ô bị cấm ngẫu nhiên, không ai được đánh vào",
                        "Số ô cấm", 1, 16, 6),
    "memory": ModeInfo("memory", "Chỉ nhớ N nước gần nhất",
                       "AI quên các nước cũ. Đi vào ô đã quên: báo \"đã bị chiếm\" và mất lượt",
                       "Số nước nhớ", 2, 20, 8),
    "hidden": ModeInfo("hidden", "Ẩn N nước gần nhất",
                       "Ẩn N nước mới nhất của cả 2 bên. Đi trúng ô bị ẩn thì mất lượt",
                       "Số nước ẩn", 1, 20, 4),
}
MODE_ORDER = ("basic", "blocked", "memory", "hidden")

def default_param(mode):
    return MODES[mode].param_default

def clamp_param(mode, value):
    info = MODES[mode]
    return max(info.param_min, min(info.param_max, value)) if info.param_label else 0

def random_blocked_cells(size, count, rng, half_span=2):
    # Chọn `count` ô cấm ngẫu nhiên, luôn chừa vùng 4x4 quanh tâm (mid-2 .. mid+1) để trống
    mid = size // 2
    lo, hi = mid - half_span, mid + half_span
    pool = [
        r * size + c
        for r in range(size)
        for c in range(size)
        if not (lo <= r < hi and lo <= c < hi)
    ]
    return frozenset(rng.sample(pool, min(count, len(pool))))

class Match:
    def __init__(self, mode="basic", param=None, size=10, win_chain=5, rng=None):
        if mode not in MODES:
            raise ValueError(f"Kiểu chơi không hợp lệ: {mode}")
        self.mode = mode
        self.param = clamp_param(mode, default_param(mode) if param is None else param)
        self.size = size
        self.win_chain = win_chain
        self.rng = rng or random.Random()
        blocked = random_blocked_cells(size, self.param, self.rng) if mode == "blocked" else ()
        self.game = TicTacToeGame(size=size, win_chain=win_chain, blocked=blocked)
        self.history = []                       # [(chỉ số ô, màu)] theo thứ tự thật của ván
        self.known = {1: set(), -1: set()}      # ô mỗi bên đã được báo "bị chiếm" (không rõ màu)
        self.lost_turns = {1: 0, -1: 0}
        self.last_event = None                  # ("move"|"lost", player, (r, c))

    def visible_history(self, player):
        #Các nước (chỉ số ô, màu) mà `player` còn nhìn thấy
        h = self.history
        if self.mode == "memory":
            return h[-self.param:] if self.param > 0 else []
        if self.mode == "hidden":
            return h[:-self.param] if self.param > 0 else h
        return h

    def hidden_cells(self, player):
        #Các ô có quân mà `player` KHÔNG thấy (để giao diện làm mờ). Rỗng nếu ván đã kết thúc
        if self.mode not in ("memory", "hidden") or self.game.is_terminal():
            return set()
        seen = {idx for idx, _ in self.visible_history(player)}
        return {idx for idx, _ in self.history if idx not in seen}

    def view(self, player, include_known=True):
        # Ván cờ như `player` biết. Với basic và blocked thì chính là ván thật
        # include_known=False: AI hành động thuần trên observation (không được môi trường nhớ hộ ô va chạm)
        if self.mode in ("basic", "blocked"):
            return self.game
        real = self.game
        visible = self.visible_history(player)
        seen = {idx for idx, _ in visible}
        extra = {idx for idx in self.known[player] if idx not in seen} if include_known else set()
        v = TicTacToeGame(
            real.size,
            real.win_chain,
            real.radius,
            blocked=real.blocked | extra,
            open_center_span=2,
        )
        for idx, color in visible:
            v.current_player = color
            v.place(idx)
        v.current_player = player
        return v

    def apply(self, player, move):
        #Áp dụng nước đi (r, c) của `player`. Trả về "move" hoặc "lost" (đi vào ô đã có quân mà AI không biết)
        if self.game.is_terminal():
            raise ValueError("Ván cờ đã kết thúc")
        if player != self.game.current_player:
            raise ValueError("Chưa đến lượt người này")
        idx = move[0] * self.size + move[1]
        cell = self.game.cells[idx]
        if cell == BLOCKED:
            raise ValueError(f"Ô {move} bị cấm")
        if cell != 0:                                   # ô đã có quân nhưng AI không nhớ / không thấy
            self.known[player].add(idx)
            self.lost_turns[player] += 1
            g = self.game.copy()
            g.current_player = -player                  # mất lượt: đối thủ đi tiếp
            self.game = g
            self.last_event = ("lost", player, move)
            return "lost"
        self.game = self.game.make_move(move)
        self.history.append((idx, player))
        self.last_event = ("move", player, move)
        return "move"

    @property
    def blocked_cells(self):
        return sorted(divmod(b, self.size) for b in self.game.blocked)

    def winning_line(self):
        # Danh sách ô (r, c) của chuỗi thắng, hoặc [] nếu chưa có
        g = self.game
        w = g.check_winner()
        if not w or g.last_move is None:
            return []
        r0, c0 = g.last_move
        n, k = g.size, g.win_chain
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            line = [(r0, c0)]
            for sign in (1, -1):
                r, c = r0 + sign * dr, c0 + sign * dc
                while 0 <= r < n and 0 <= c < n and g.cells[r * n + c] == w:
                    line.append((r, c))
                    r, c = r + sign * dr, c + sign * dc
            if len(line) >= k:
                return sorted(line)
        return []
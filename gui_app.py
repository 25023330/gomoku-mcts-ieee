import random
import sys
import threading
import time

import pygame

from games.tictactoe import BLOCKED
from core.minimax import MinimaxAlphaBeta
from core.mcts import MCTS
from core.so_ismcts import SOISMCTS
from variants.modes import MODES, MODE_ORDER, Match, clamp_param, default_param

BOARD_SIZE = 10
WIN_CHAIN = 5

ITER_STEPS = [100, 300, 500, 1000, 5000]

UCT_VARIANTS = [
    ("std", "Standard UCT", "W/N + c·√(ln N / n)"),
    ("no_sqrt", "No Sqrt variant UCT", "W/N + c·ln N / n"),
    ("no_log", "No Log variant UCT", "W/N + c·√(N / n)"),
    ("anneal", "Annealed c UCT (improved)", "W/N + c(t)·√(ln N / n),  c(t): c → c/2"),
    ("gen", "Exponent n^q UCT (improved)", "W/N + c·√(ln N) / n^q,  q = 0.4"),
]
MENU_APPLY_TO = (1, -1)   # công thức UCT được chọn áp dụng cho quân nào

MODE_PARAMS = {
    "std": dict(c_param=0.5),
    "no_sqrt": dict(c_param=0.5),
    "no_log": dict(c_param=0.1),    # đặt thành 0.5 nếu muốn như cũ
    "anneal": dict(c_param=1.0),
    "gen": dict(c_param=0.5, q=0.4),
}

STRATEGIES = ["minimax", "mcts_random", "mcts_heuristic", "mcts_adv_heuristic", "mcts_eval"]
AI_NAMES = {
    "minimax": "Minimax",
    "mcts_random": "MCTS-Rand",
    "mcts_heuristic": "MCTS-Heur",
    "mcts_adv_heuristic": "MCTS-AdvHeur",
    "mcts_eval": "MCTS-Eval",
}

OPENING_PLIES = 0                 # số nước khai cuộc ngẫu nhiên mỗi ván (0 = tắt) - giữ cho tương thích bản cũ
MINIMAX_RANDOM_FIRST = True       # nước đầu tiên của Minimax chọn ngẫu nhiên
SPEEDS = [("Tức thì", 0.0), ("Nhanh", 0.15), ("Vừa", 0.4), ("Chậm", 0.9)]

C_BG = (11, 17, 32)
C_SURFACE = (20, 30, 48)
C_SURFACE2 = (30, 41, 59)
C_HOVER = (42, 56, 80)
C_BORDER = (51, 65, 85)
C_TEXT = (241, 245, 249)
C_MUTED = (148, 163, 184)
C_ACCENT = (251, 191, 36)
C_X = (244, 63, 94)
C_O = (16, 185, 129)
C_BLOCK = (6, 10, 20)
C_HATCH = (71, 85, 105)
C_DANGER = (248, 113, 113)
MODE_COLORS = {
    "basic": (96, 165, 250),
    "blocked": (251, 146, 60),
    "memory": (167, 139, 250),
    "hidden": (45, 212, 191),
}
FONT_NAMES = "segoeui,helveticaneue,arial,dejavusans,notosans,freesans"

def mix(a, b, t):
    """Trộn màu a -> b theo tỉ lệ t (0..1)."""
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))

def fill_alpha(surf, rect, rgba, radius=0):
    layer = pygame.Surface(rect.size, pygame.SRCALPHA)
    pygame.draw.rect(layer, rgba, layer.get_rect(), border_radius=radius)
    surf.blit(layer, rect.topleft)

def cell_label(rc):
    r, c = rc
    return f"{chr(ord('A') + c)}{r + 1}"

def random_first_move(game):
    # Nước đầu ván: ngẫu nhiên trong vùng 4x4 quanh tâm; các nước sau: ngẫu nhiên trong nước hợp lệ
    if game.move_count == 0:
        mid = game.size // 2
        candidates = [
            (r, c)
            for r in range(max(0, mid - 2), min(game.size, mid + 2))
            for c in range(max(0, mid - 2), min(game.size, mid + 2))
            if game.cells[r * game.size + c] == 0
        ]
        if candidates:
            return random.choice(candidates)
    return random.choice(game.get_legal_actions())

class Worker:
    #Một lượt suy nghĩ của AI chạy ở luồng riêng để cửa sổ không bị treo

    def __init__(self, fn, player, gen):
        self.player, self.gen = player, gen
        self.result = None
        self.error = None
        self.cancelled = False
        self.t0 = time.perf_counter()
        self.dt = 0.0
        self.thread = threading.Thread(target=self._run, args=(fn,), daemon=True)
        self.thread.start()

    def _run(self, fn):
        try:
            self.result = fn()
        except Exception as exc:          # hiển thị lỗi thay vì chết luồng im lặng
            self.error = exc
        self.dt = time.perf_counter() - self.t0

    @property
    def done(self):
        return not self.thread.is_alive()

class App:
    def __init__(self):
        pygame.init()
        pygame.font.init()
        try:                                              # Windows: tránh bị phóng to làm mờ chữ
            import ctypes
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass
        sys.setswitchinterval(0.002)                      # nhường luồng giao diện thường xuyên hơn khi AI đang tính
        info = pygame.display.Info()
        w = max(900, min(1180, info.current_w - 80))
        h = max(640, min(780, info.current_h - 120))
        self.screen = pygame.display.set_mode((w, h), pygame.RESIZABLE)
        pygame.display.set_caption("Gomoku AI Arena")
        self.clock = pygame.time.Clock()
        mk = lambda size, bold=False: pygame.font.SysFont(FONT_NAMES, size, bold=bold)
        self.f_title, self.f_h1, self.f_h2 = mk(34, True), mk(22, True), mk(18, True)
        self.f_body, self.f_small, self.f_tiny = mk(16), mk(14), mk(12)
        self.f_small_b = mk(14, True)
        self._text_cache = {}

        # trạng thái chung
        self.scene = "engine"                 # engine | home | uct | setup | game
        self.search_engine = "mcts"
        self.human_side = None              # 1 = X, -1 = O, None = AI vs AI
        self.setup_bot = "mcts_adv_heuristic"
        self.mode = "basic"
        self.params = {m: default_param(m) for m in MODE_ORDER}
        self.kind = {1: "mcts_random", -1: "mcts_heuristic"}
        self.current_uct = {1: "std", -1: "std"}
        self.iter_idx = 4
        self.speed_idx = 2
        self.bots = {
            "minimax": MinimaxAlphaBeta(max_depth=2),
            "so_ismcts": SOISMCTS(rollout="adv_heuristic"),
        }
        self.mcts_cache = {}
        self.tally = {1: 0, -1: 0, 0: 0}
        self.click = None
        self.running = True
        self.new_match()

    # trạng thái ván
    def get_bot(self, kind_key, uct):
        if kind_key == "minimax":
            return self.bots["minimax"]

        rollout_name = kind_key.replace("mcts_", "")
        use_so = (getattr(self, "search_engine", "mcts") == "so_ismcts")
        cache_key = ("so_ismcts" if use_so else "mcts", kind_key, uct)

        if cache_key not in self.mcts_cache:
            if use_so:
                self.mcts_cache[cache_key] = SOISMCTS(
                    mode=uct,
                    rollout=rollout_name,
                    variation=0.8,
                    **MODE_PARAMS[uct],
                )
            else:
                self.mcts_cache[cache_key] = MCTS(
                    mode=uct,
                    rollout=rollout_name,
                    variation=0.8,
                    **MODE_PARAMS[uct],
                )
        return self.mcts_cache[cache_key]

    def new_match(self):
        """Ván mới: ô cấm (nếu có) được random lại mỗi lần gọi."""
        if getattr(self, "worker", None) is not None:
            self.worker.cancelled = True                 # kết quả của luồng cũ sẽ bị bỏ
        else:
            self.worker = None
        self.gen = getattr(self, "gen", 0) + 1
        param = self.params[self.mode]
        self.match = Match(self.mode, param, size=BOARD_SIZE, win_chain=WIN_CHAIN, rng=random.Random())
        for _ in range(OPENING_PLIES):
            p = self.match.game.current_player
            self.match.apply(p, random.choice(self.match.game.get_legal_actions()))
        self.moves_made = {1: 0, -1: 0}
        self.log = []
        self.playing = False
        self.next_time = 0.0
        self.counted = False
        if self.human_side is not None:
            side_txt = "X" if self.human_side == 1 else "O"
            self.status = f"Bạn cầm quân {side_txt}. Bấm ô trên bàn cờ hoặc [SPACE] để bắt đầu"
        else:
            self.status = "Bấm [SPACE] hoặc nút Bắt đầu để chạy ván đấu"
        self.status_tone = "info"

    def ai_label(self, p):
        k = self.kind[p]
        return AI_NAMES[k] if k == "minimax" else f"{AI_NAMES[k]} · {self.current_uct[p]}"

    def set_status(self, text, tone="info"):
        self.status, self.status_tone = text, tone

    # vòng lặp
    def run(self):
        while self.running:
            now = time.time()
            self.click = None
            for event in pygame.event.get():
                self.handle_event(event)
            if self.scene == "game":
                self.update(now)
            self.screen = pygame.display.get_surface()
            self.screen.fill(C_BG)
            {
                "engine": self.draw_engine,
                "home": self.draw_home,
                "uct": self.draw_uct,
                "setup": self.draw_setup,
                "game": self.draw_game,
            }[self.scene]()
            pygame.display.flip()
            self.clock.tick(60)
        pygame.quit()
        sys.exit()

    # sự kiện
    def handle_event(self, event):
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self.click = event.pos
        elif event.type == pygame.KEYDOWN:
            key = event.key
            if self.scene == "engine":
                if key == pygame.K_1:
                    self.choose_engine("mcts")
                elif key == pygame.K_2:
                    self.choose_engine("so_ismcts")
            elif self.scene == "home":
                if pygame.K_1 <= key < pygame.K_1 + len(MODE_ORDER):
                    self.choose_mode(MODE_ORDER[key - pygame.K_1])
                elif key == pygame.K_ESCAPE:
                    self.scene = "engine"
            elif self.scene == "uct":
                if pygame.K_1 <= key < pygame.K_1 + len(UCT_VARIANTS):
                    self.choose_uct(UCT_VARIANTS[key - pygame.K_1][0])
                elif key == pygame.K_ESCAPE:
                    self.scene = "home"
            elif self.scene == "setup":
                if key == pygame.K_1:
                    self.start_human_match(1)
                elif key == pygame.K_2:
                    self.start_human_match(-1)
                elif key == pygame.K_3:
                    self.start_ai_vs_ai_match()
                elif key == pygame.K_ESCAPE:
                    self.scene = "uct"
            else:
                self.game_key(key)

    def game_key(self, key):
        if key == pygame.K_SPACE:
            self.toggle_play()
        elif key == pygame.K_r:
            self.new_match()
        elif key == pygame.K_x:
            self.cycle_kind(1, 1)
        elif key == pygame.K_o:
            self.cycle_kind(-1, 1)
        elif key == pygame.K_UP:
            self.iter_idx = min(self.iter_idx + 1, len(ITER_STEPS) - 1)
        elif key == pygame.K_DOWN:
            self.iter_idx = max(self.iter_idx - 1, 0)
        elif key == pygame.K_RIGHTBRACKET:
            self.change_param(+1)
        elif key == pygame.K_LEFTBRACKET:
            self.change_param(-1)
        elif key == pygame.K_ESCAPE:
            self.playing = False
            self.scene = "uct"

    def choose_mode(self, mode):
        self.mode = mode
        self.scene = "uct"

    def choose_uct(self, uct):
        for p in (1, -1):
            self.current_uct[p] = uct if p in MENU_APPLY_TO else "std"
        self.scene = "setup"

    def start_human_match(self, human_p):
        self.human_side = human_p
        ai_p = -human_p
        self.kind[ai_p] = self.setup_bot
        self.tally = {1: 0, -1: 0, 0: 0}
        self.new_match()
        self.playing = True
        self.scene = "game"

    def start_ai_vs_ai_match(self):
        self.human_side = None
        self.tally = {1: 0, -1: 0, 0: 0}
        self.new_match()
        self.scene = "game"

    def toggle_play(self):
        if self.match.game.is_terminal():
            return
        self.playing = not self.playing
        self.set_status("Trận đấu đang diễn ra..." if self.playing else "Tạm dừng trận đấu.")

    def cycle_kind(self, p, step):
        i = STRATEGIES.index(self.kind[p])
        self.kind[p] = STRATEGIES[(i + step) % len(STRATEGIES)]

    def change_param(self, step, mode=None):
        mode = mode or self.mode
        if not MODES[mode].param_label:
            return
        new = clamp_param(mode, self.params[mode] + step)
        if new != self.params[mode]:
            self.params[mode] = new
            if self.scene == "game" and mode == self.mode:
                self.new_match()                          # đổi thông số -> ván mới (ô cấm được random lại)

    # logic ván đấu
    def update(self, now):
        w = self.worker
        if w is not None and w.done:
            self.worker = None
            if not w.cancelled and w.gen == self.gen:
                if w.error is not None:
                    self.playing = False
                    self.set_status(f"Lỗi khi AI tính nước đi: {w.error}", "bad")
                else:
                    self.apply_move(w.player, w.result, w.dt)

        m = self.match
        if m.game.is_terminal():
            return

        if self.click is not None and self.human_side == m.game.current_player and self.worker is None:
            self.handle_board_click()
            return

        # Nếu là lượt người chơi thì chờ người click (trừ khi người dùng muốn AI đánh hộ thì bấm SPACE)
        if self.human_side == m.game.current_player:
            return

        if (self.playing and self.worker is None and now >= self.next_time):
            self.start_turn(now)

    def handle_board_click(self):
        W, H = self.screen.get_size()
        panel_w = max(300, min(380, int(W * 0.31)))
        area = pygame.Rect(16, 60, W - panel_w - 48, H - 60 - 16)
        x0, y0, cell = self.board_geometry(area)
        mx, my = self.click
        c = (mx - x0) // cell
        r = (my - y0) // cell
        if 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE:
            p = self.match.game.current_player
            self.apply_move(p, (r, c), 0.0)

    def start_turn(self, now):
        m = self.match
        p = m.game.current_player
        view = m.view(p)
        kind = self.kind[p]
        if m.game.move_count == 0 or (kind == "minimax" and MINIMAX_RANDOM_FIRST and self.moves_made[p] == 0):
            self.apply_move(p, random_first_move(view), 0.0)      # nước ngẫu nhiên, không cần luồng
            return
        bot = self.get_bot(kind, self.current_uct[p])
        if isinstance(bot, SOISMCTS):
            iters = ITER_STEPS[self.iter_idx]
            known = tuple(m.known[p])
            hidden_cnt = len(m.hidden_cells(p))
            ply = m.game.move_count
            fn = lambda: bot.search(view, iterations=iters, unknown_occupied=known, hidden_count=hidden_cnt, ply=ply)
        elif kind.startswith("mcts"):
            iters = ITER_STEPS[self.iter_idx]
            ply = m.game.move_count
            fn = lambda: bot.search(view, iterations=iters, ply=ply)
        else:
            fn = lambda: bot.search(view)
        self.worker = Worker(fn, p, self.gen)

    def apply_move(self, p, move, dt):
        m = self.match
        side = "X" if p == 1 else "O"
        if move is None:
            self.playing = False
            self.set_status(f"{side} không còn nước đi hợp lệ.", "bad")
            return
        outcome = m.apply(p, move)
        self.moves_made[p] += 1
        n = len(self.log) + 1
        self.log.append(dict(n=n, p=p, cell=cell_label(move), dt=dt, lost=(outcome == "lost")))
        if outcome == "lost":
            self.set_status(f"{side} đi vào {cell_label(move)}: ô đã bị chiếm → MẤT LƯỢT", "bad")
        else:
            self.set_status(f"{side} ({self.ai_label(p)}) chọn {cell_label(move)}")
        self.next_time = time.time() + SPEEDS[self.speed_idx][1]
        if m.game.is_terminal():
            self.playing = False
            winner = m.game.check_winner()
            if not self.counted:
                self.tally[winner] += 1
                self.counted = True
            if winner == 0:
                self.set_status("TRẬN ĐẤU HÒA!", "info")
            else:
                self.set_status(f"KẾT THÚC: {'X' if winner == 1 else 'O'} ({self.ai_label(winner)}) THẮNG!", "good")

    # tiện ích vẽ
    def text(self, s, font, color, pos, anchor="topleft"):
        key = (id(font), s, color)
        surf = self._text_cache.get(key)
        if surf is None:
            if len(self._text_cache) > 600:
                self._text_cache.clear()
            surf = self._text_cache[key] = font.render(s, True, color)
        rect = surf.get_rect()
        setattr(rect, anchor, pos)
        self.screen.blit(surf, rect)
        return rect

    def wrap(self, s, font, max_w):
        lines, cur = [], ""
        for word in s.split(" "):
            trial = word if not cur else cur + " " + word
            if font.size(trial)[0] <= max_w or not cur:
                cur = trial
            else:
                lines.append(cur)
                cur = word
        if cur:
            lines.append(cur)
        return lines

    def hovered(self, rect):
        return rect.collidepoint(pygame.mouse.get_pos())

    def clicked(self, rect):
        return self.click is not None and rect.collidepoint(self.click)

    def button(self, rect, label, kind="ghost", enabled=True):
        hov = enabled and self.hovered(rect)
        if kind == "primary":
            fill = mix(C_ACCENT, (255, 255, 255), 0.15) if hov else C_ACCENT
            fg, border = (20, 20, 20), fill
        else:
            fill = C_HOVER if hov else C_SURFACE2
            fg, border = C_TEXT, C_BORDER
        if not enabled:
            fill, fg, border = C_SURFACE, C_BORDER, C_SURFACE2
        pygame.draw.rect(self.screen, fill, rect, border_radius=8)
        pygame.draw.rect(self.screen, border, rect, width=1, border_radius=8)
        self.text(label, self.f_small_b, fg, rect.center, "center")
        return enabled and self.clicked(rect)

    def arrow(self, rect, direction, enabled=True):
        #Nút tam giác ◀ / ▶. Trả về True nếu vừa được bấm
        hov = enabled and self.hovered(rect)
        pygame.draw.rect(self.screen, C_HOVER if hov else C_SURFACE, rect, border_radius=6)
        cx, cy, s = rect.centerx, rect.centery, max(4, rect.h // 5)
        pts = [(cx + s, cy - s - 1), (cx + s, cy + s + 1), (cx - s, cy)] if direction < 0 else \
              [(cx - s, cy - s - 1), (cx - s, cy + s + 1), (cx + s, cy)]
        pygame.draw.polygon(self.screen, C_TEXT if enabled else C_BORDER, pts)
        return enabled and self.clicked(rect)

    def stepper_rects(self, rect, value_w):
        b = rect.h - 8
        right = pygame.Rect(rect.right - 4 - b, rect.y + 4, b, b)
        value = pygame.Rect(right.x - value_w, rect.y, value_w, rect.h)
        left = pygame.Rect(value.x - b, rect.y + 4, b, b)
        return left, value, right

    def stepper(self, rect, label, value_text, can_dec=True, can_inc=True, value_w=118, accent=None):
        #Một hàng thiết lập: nhãn bên trái, [◀ giá trị ▶] bên phải. Trả về -1, 0 hoặc +1
        pygame.draw.rect(self.screen, C_SURFACE2, rect, border_radius=8)
        self.text(label, self.f_small, C_MUTED, (rect.x + 12, rect.centery), "midleft")
        left, value, right = self.stepper_rects(rect, value_w)
        self.text(value_text, self.f_small_b, accent or C_TEXT, value.center, "center")
        if self.arrow(left, -1, can_dec):
            return -1
        if self.arrow(right, +1, can_inc):
            return +1
        return 0

    def chip(self, text, pos, color, anchor="topleft"):
        surf = self.f_small_b.render(text, True, color)
        r = surf.get_rect()
        r.inflate_ip(20, 10)
        setattr(r, anchor, pos)
        fill_alpha(self.screen, r, (*color, 36), radius=r.h // 2)
        pygame.draw.rect(self.screen, color, r, width=1, border_radius=r.h // 2)
        self.screen.blit(surf, surf.get_rect(center=r.center))
        return r

    def choose_engine(self, engine):
        self.search_engine = engine
        if engine != "so_ismcts":
            if self.setup_bot == "so_ismcts":
                self.setup_bot = "mcts_adv_heuristic"
            for p in (1, -1):
                if self.kind[p] == "so_ismcts":
                    self.kind[p] = "mcts_adv_heuristic"
        self.scene = "home"

    def draw_engine(self):
        W, H = self.screen.get_size()
        self.text("Gomoku AI Arena", self.f_title, C_TEXT, (W // 2, int(H * 0.12)), "center")
        self.text("Bước 1: Chọn bộ tìm kiếm cho AI", self.f_body, C_ACCENT, (W // 2, int(H * 0.12) + 42), "center")

        cards = [
            (
                "mcts",
                "1. MCTS thường (Không dùng SO-ISMCTS)",
                "Tìm kiếm trên 1 trạng thái quan sát cố định (view) bằng cây MCTS chuẩn & các biến thể UCT.",
                C_ACCENT,
            ),
            (
                "so_ismcts",
                "2. SO-ISMCTS (Information Set MCTS)",
                "Lấy mẫu nhiều determinization khả dĩ từ thông tin quan sát được & ô đã biết bị chiếm (known).",
                (45, 212, 191),
            ),
        ]

        box_w = min(820, W - 64)
        x = (W - box_w) // 2
        card_h = 112
        gap = 18
        top = int(H * 0.28)

        for i, (eng_key, title, desc, accent) in enumerate(cards):
            rect = pygame.Rect(x, top + i * (card_h + gap), box_w, card_h)
            hov = self.hovered(rect)
            active = (self.search_engine == eng_key)
            pygame.draw.rect(self.screen, C_HOVER if hov else C_SURFACE2, rect, border_radius=14)
            pygame.draw.rect(self.screen, accent if (hov or active) else C_BORDER, rect, width=2, border_radius=14)
            self.text(title, self.f_h1, C_TEXT, (rect.x + 24, rect.y + 26), "midleft")
            for j, line in enumerate(self.wrap(desc, self.f_small, box_w - 48)[:2]):
                self.text(line, self.f_small, C_MUTED, (rect.x + 24, rect.y + 62 + j * 18))
            if self.clicked(rect):
                self.choose_engine(eng_key)

        self.text("Bấm 1 / 2 hoặc click chọn bộ tìm kiếm để tiếp tục",
                  self.f_tiny, C_MUTED, (W // 2, H - 24), "center")
    
    def draw_mode_icon(self, rect, mode, color):
        #Biểu tượng 3x3 nhỏ minh hoạ từng kiểu chơi
        g = 3
        gap = 3
        s = (min(rect.w, rect.h) - gap * (g - 1)) // g
        x0 = rect.centerx - (s * g + gap * (g - 1)) // 2
        y0 = rect.centery - (s * g + gap * (g - 1)) // 2
        stones = {(0, 0): C_X, (1, 1): C_O, (2, 2): C_X, (0, 2): C_O}
        for r in range(g):
            for c in range(g):
                t = pygame.Rect(x0 + c * (s + gap), y0 + r * (s + gap), s, s)
                pygame.draw.rect(self.screen, C_BLOCK if (mode == "blocked" and (r, c) in ((0, 1), (2, 0))) else C_SURFACE2,
                                 t, border_radius=3)
                if mode == "blocked" and (r, c) in ((0, 1), (2, 0)):
                    pygame.draw.line(self.screen, color, t.topleft, t.bottomright, 2)
                    pygame.draw.line(self.screen, color, t.topright, t.bottomleft, 2)
                elif (r, c) in stones:
                    col = stones[(r, c)]
                    if mode == "memory" and (r, c) in ((0, 0), (0, 2)):
                        col = mix(col, C_SURFACE2, 0.7)
                    if mode == "hidden" and (r, c) == (2, 2):
                        self.text("?", self.f_small_b, color, t.center, "center")
                        continue
                    pygame.draw.circle(self.screen, col, t.center, max(2, s // 3))

    # màn hình 1: chọn kiểu chơi
    def draw_home(self):
        W, H = self.screen.get_size()
        if self.button(pygame.Rect(24, 22, 130, 36), "←  Quay lại"):
            self.scene = "engine"
            return
        self.text("Gomoku AI Arena", self.f_title, C_TEXT, (W // 2, int(H * 0.09)), "center")
        self.text("Chọn kiểu chơi", self.f_body, C_ACCENT, (W // 2, int(H * 0.09) + 40), "center")
        n = len(MODE_ORDER)
        gap = 14
        top = int(H * 0.09) + 78
        card_h = max(84, min(116, (H - top - 70) // n - gap))
        card_w = min(840, W - 64)
        x = (W - card_w) // 2
        for i, key in enumerate(MODE_ORDER):
            info, color = MODES[key], MODE_COLORS[key]
            rect = pygame.Rect(x, top + i * (card_h + gap), card_w, card_h)
            hov = self.hovered(rect)
            pygame.draw.rect(self.screen, C_HOVER if hov else C_SURFACE2, rect, border_radius=14)
            pygame.draw.rect(self.screen, color if hov else C_BORDER, rect, width=2, border_radius=14)
            pygame.draw.rect(self.screen, color, pygame.Rect(rect.x, rect.y + 14, 5, rect.h - 28), border_radius=3)
            icon = pygame.Rect(rect.x + 24, rect.y + 12, card_h - 24, card_h - 24)
            self.draw_mode_icon(icon, key, color)
            tx = icon.right + 22
            self.text(f"{i + 1}", self.f_tiny, color, (tx, rect.y + 14))
            self.text(info.title, self.f_h1, C_TEXT, (tx + 14, rect.y + 10))
            right_pad = 270 if info.param_label else 24
            for j, line in enumerate(self.wrap(info.subtitle, self.f_small, card_w - (tx - rect.x) - right_pad - 10)[:2]):
                self.text(line, self.f_small, C_MUTED, (tx + 14, rect.y + 46 + j * 19))
            consumed = False
            if info.param_label:
                srect = pygame.Rect(rect.right - 250, rect.centery - 24, 232, 48)
                p = self.params[key]
                self.text(info.param_label, self.f_tiny, C_MUTED, (srect.centerx, srect.y - 2), "midbottom")
                l, v, r = self.stepper_rects(srect, 96)
                pygame.draw.rect(self.screen, C_SURFACE, srect, border_radius=10)
                self.text(str(p), self.f_h2, color, v.center, "center")
                if self.arrow(l, -1, p > info.param_min):
                    self.params[key] = clamp_param(key, p - 1)
                    consumed = True
                if self.arrow(r, +1, p < info.param_max):
                    self.params[key] = clamp_param(key, p + 1)
                    consumed = True
                consumed = consumed or self.clicked(srect)
            if self.clicked(rect) and not consumed:
                self.choose_mode(key)
        self.text("Bấm vào một kiểu chơi (hoặc phím 1 → 4)   ·   ◀ ▶ để chỉnh thông số   ·   ô cấm được random lại mỗi ván",
                  self.f_tiny, C_MUTED, (W // 2, H - 24), "center")

    # màn hình 2: chọn công thức UCT
    def draw_uct(self):
        W, H = self.screen.get_size()
        color = MODE_COLORS[self.mode]
        if self.button(pygame.Rect(24, 22, 130, 36), "←  Quay lại"):
            self.scene = "home"
        self.text("Chọn công thức UCT cho MCTS", self.f_h1, C_TEXT, (W // 2, 46), "center")
        info = MODES[self.mode]
        label = info.title + (f"  ·  {self.params[self.mode]}" if info.param_label else "")
        self.chip(label, (W // 2, 86), color, "midtop")
        n = len(UCT_VARIANTS)
        gap = 12
        top = 140
        h = max(60, min(96, (H - top - 60) // n - gap))
        w = min(820, W - 64)
        x = (W - w) // 2
        for i, (key, name, formula) in enumerate(UCT_VARIANTS):
            rect = pygame.Rect(x, top + i * (h + gap), w, h)
            hov = self.hovered(rect)
            pygame.draw.rect(self.screen, C_HOVER if hov else C_SURFACE2, rect, border_radius=12)
            pygame.draw.rect(self.screen, C_ACCENT if hov else C_BORDER, rect, width=2, border_radius=12)
            self.text(str(i + 1), self.f_h2, C_ACCENT if hov else C_MUTED, (rect.x + 26, rect.centery), "center")
            self.text(name, self.f_h2, C_TEXT, (rect.x + 54, rect.y + h * 0.36), "midleft")
            self.text(formula, self.f_body, C_ACCENT, (rect.x + 54, rect.y + h * 0.72), "midleft")
            if self.clicked(rect):
                self.choose_uct(key)
        self.text("Bấm vào một nút (hoặc phím 1 → 5)   ·   [ESC] quay lại", self.f_tiny, C_MUTED, (W // 2, H - 24), "center")

    # màn hình 3: ván đấu
    def board_geometry(self, area):
        n = BOARD_SIZE
        label = 24
        side = min(area.w, area.h)
        cell = max(20, (side - label) // n)
        gw = cell * n
        x0 = area.x + label + (area.w - label - gw) // 2
        y0 = area.y + label + (area.h - label - gw) // 2
        return x0, y0, cell

    def draw_game(self):
        W, H = self.screen.get_size()
        m = self.match
        color = MODE_COLORS[self.mode]
        # --- thanh tiêu đề
        self.text("Gomoku AI Arena", self.f_h1, C_TEXT, (24, 28), "midleft")
        info = MODES[self.mode]
        chip_text = info.title + (f"  ·  {self.params[self.mode]}" if info.param_label else "")
        self.chip(chip_text, (240, 28), color, "midleft")
        self.text(f"{BOARD_SIZE}×{BOARD_SIZE}  ·  {WIN_CHAIN} quân thẳng hàng", self.f_small, C_MUTED, (W - 24, 28), "midright")
        panel_w = max(300, min(380, int(W * 0.31)))
        panel = pygame.Rect(W - panel_w - 16, 60, panel_w, H - 60 - 16)
        area = pygame.Rect(16, 60, W - panel_w - 48, H - 60 - 16)
        self.draw_board(area)
        self.draw_panel(panel)

    def draw_board(self, area):
        m = self.match
        g = m.game
        n = BOARD_SIZE
        x0, y0, cell = self.board_geometry(area)
        gap = max(2, cell // 16)
        board_rect = pygame.Rect(x0 - 10, y0 - 10, cell * n + 20, cell * n + 20)
        pygame.draw.rect(self.screen, C_SURFACE, board_rect, border_radius=14)
        pygame.draw.rect(self.screen, C_BORDER, board_rect, width=1, border_radius=14)
        for i in range(n):                                                # toạ độ
            self.text(chr(ord("A") + i), self.f_tiny, C_MUTED, (x0 + i * cell + cell // 2, y0 - 16), "center")
            self.text(str(i + 1), self.f_tiny, C_MUTED, (x0 - 18, y0 + i * cell + cell // 2), "center")

        mover = g.current_player
        hidden = m.hidden_cells(mover) if not g.is_terminal() else set()
        win_line = set(m.winning_line())
        ev = m.last_event
        for r in range(n):
            for c in range(n):
                t = pygame.Rect(x0 + c * cell + gap // 2, y0 + r * cell + gap // 2, cell - gap, cell - gap)
                v = g.cells[r * n + c]
                if v == BLOCKED:
                    self.draw_blocked_tile(t)
                    continue
                fill = mix(C_SURFACE2, C_ACCENT, 0.28) if (r, c) in win_line else C_SURFACE2
                pygame.draw.rect(self.screen, fill, t, border_radius=max(3, cell // 10))
                if v in (1, -1):
                    self.draw_stone(t, v, dim=((r * n + c) in hidden))
                    if (r * n + c) in hidden:
                        self.text("?", self.f_tiny, C_MUTED, (t.right - 6, t.y + 8), "center")
        if g.last_move is not None:                                       # đánh dấu nước vừa đi
            r, c = g.last_move
            t = pygame.Rect(x0 + c * cell + gap // 2, y0 + r * cell + gap // 2, cell - gap, cell - gap)
            pygame.draw.rect(self.screen, C_ACCENT, t, width=3, border_radius=max(3, cell // 10))
        if ev and ev[0] == "lost":                                        # ô vừa bị báo "đã bị chiếm"
            r, c = ev[2]
            t = pygame.Rect(x0 + c * cell + gap // 2, y0 + r * cell + gap // 2, cell - gap, cell - gap)
            pygame.draw.rect(self.screen, C_DANGER, t, width=3, border_radius=max(3, cell // 10))
            self.text("!", self.f_h2, C_DANGER, t.center, "center")
        if g.is_terminal():
            self.draw_result_banner(board_rect)

    def draw_setup(self):
        W, H = self.screen.get_size()
        color = MODE_COLORS[self.mode]
        if self.button(pygame.Rect(24, 22, 130, 36), "←  Quay lại"):
            self.scene = "uct"
        self.text("Chọn phe X / O và Bot đối thủ", self.f_h1, C_TEXT, (W // 2, 46), "center")
        uct_active = self.current_uct[1]
        self.chip(f"{MODES[self.mode].title}  ·  UCT: {uct_active}", (W // 2, 86), color, "midtop")

        box_w = min(760, W - 64)
        x = (W - box_w) // 2

        # Chọn bot đánh cùng
        bot_row = pygame.Rect(x, 140, box_w, 48)
        d = self.stepper(bot_row, "Bot đánh cùng", AI_NAMES[self.setup_bot], value_w=170, accent=C_ACCENT)
        if d:
            idx = STRATEGIES.index(self.setup_bot)
            self.setup_bot = STRATEGIES[(idx + d) % len(STRATEGIES)]

        # 3 lựa chọn: Cầm X, Cầm O, hoặc AI vs AI
        btn_h = 84
        gap = 14
        options = [
            ("1. Đánh quân X (Đi trước)", f"Bạn là X · Bot ({AI_NAMES[self.setup_bot]}) là O", C_X, lambda: self.start_human_match(1)),
            ("2. Đánh quân O (Đi sau)", f"Bot ({AI_NAMES[self.setup_bot]}) là X · Bạn là O", C_O, lambda: self.start_human_match(-1)),
            ("3. Chế độ AI vs AI", "Cả hai bên do AI tự điều khiển", C_ACCENT, self.start_ai_vs_ai_match),
        ]
        for i, (title, desc, accent, action) in enumerate(options):
            rect = pygame.Rect(x, 212 + i * (btn_h + gap), box_w, btn_h)
            hov = self.hovered(rect)
            pygame.draw.rect(self.screen, C_HOVER if hov else C_SURFACE2, rect, border_radius=12)
            pygame.draw.rect(self.screen, accent if hov else C_BORDER, rect, width=2, border_radius=12)
            self.text(title, self.f_h2, C_TEXT, (rect.x + 24, rect.y + 24), "midleft")
            self.text(desc, self.f_small, C_MUTED, (rect.x + 24, rect.y + 56), "midleft")
            if self.clicked(rect):
                action()

        self.text("Bấm chọn 1 / 2 / 3 hoặc click nút   ·   [ESC] quay lại chọn UCT",
                  self.f_tiny, C_MUTED, (W // 2, H - 24), "center")

    def draw_blocked_tile(self, t):
        pygame.draw.rect(self.screen, C_BLOCK, t, border_radius=max(3, t.w // 10))
        step = max(6, t.w // 5)
        for k in range(step, t.w + t.h, step):                           # đường chéo, tự cắt theo hình vuông
            a = (t.x + min(k, t.w), t.y + max(0, k - t.w))
            b = (t.x + max(0, k - t.h), t.y + min(k, t.h))
            pygame.draw.line(self.screen, C_HATCH, a, b, 1)
        pygame.draw.rect(self.screen, C_HATCH, t, width=1, border_radius=max(3, t.w // 10))

    def draw_stone(self, t, v, dim=False):
        col = C_X if v == 1 else C_O
        if dim:
            col = mix(col, C_SURFACE2, 0.62)
        w = max(3, t.w // 9)
        if v == 1:
            pad = t.w * 0.26
            a, b = (t.x + pad, t.y + pad), (t.right - pad, t.bottom - pad)
            c, d = (t.right - pad, t.y + pad), (t.x + pad, t.bottom - pad)
            pygame.draw.line(self.screen, col, a, b, w)
            pygame.draw.line(self.screen, col, c, d, w)
            for p in (a, b, c, d):
                pygame.draw.circle(self.screen, col, p, w // 2)
        else:
            pygame.draw.circle(self.screen, col, t.center, int(t.w * 0.28), w)

    def draw_result_banner(self, board_rect):
        # Biển kết quả nằm ở mép trên hoặc mép dưới bàn cờ, chọn phía xa đường thắng để không che nó
        g = self.match.game
        w = g.check_winner()
        text = "HÒA" if w == 0 else f"{'X' if w == 1 else 'O'} THẮNG"
        col = C_ACCENT if w == 0 else (C_X if w == 1 else C_O)
        line = self.match.winning_line()
        mean_row = sum(r for r, _ in line) / len(line) if line else BOARD_SIZE / 2
        r = pygame.Rect(0, 0, min(board_rect.w - 40, 380), 56)
        r.centerx = board_rect.centerx
        r.y = board_rect.bottom - r.h - 14 if mean_row < BOARD_SIZE / 2 else board_rect.y + 14
        fill_alpha(self.screen, r, (11, 17, 32, 235), radius=14)
        pygame.draw.rect(self.screen, col, r, width=2, border_radius=14)
        self.text(text, self.f_h1, col, (r.x + 22, r.centery), "midleft")
        self.text("Nhấn R để chơi ván mới", self.f_small, C_MUTED, (r.right - 18, r.centery), "midright")

    # bảng điều khiển bên phải
    def draw_panel(self, panel):
        m = self.match
        g = m.game
        info = MODES[self.mode]
        x, w = panel.x, panel.w
        y = panel.y
        compact = panel.h < 620                       # cửa sổ thấp: thu gọn các khối cho vừa
        card_h, status_h, row_h, btn_h = (56, 54, 30, 34) if compact else (66, 62, 34, 40)

        # hai thẻ người chơi
        for p in (1, -1):
            card = pygame.Rect(x, y, w, card_h)
            active = (g.current_player == p) and not g.is_terminal()
            pygame.draw.rect(self.screen, C_SURFACE2, card, border_radius=12)
            pygame.draw.rect(self.screen, C_ACCENT if active else C_BORDER, card, width=2 if active else 1, border_radius=12)
            side = pygame.Rect(card.x + 12, card.y + (card_h - 44) // 2, 44, 44)
            pygame.draw.rect(self.screen, C_SURFACE, side, border_radius=8)
            self.draw_stone(side, p)
            self.text(f"Quân {'X' if p == 1 else 'O'}" + ("  ·  đang đi" if active else ""), self.f_small_b,
                      C_X if p == 1 else C_O, (card.x + 68, card.y + card_h // 2 - 21))
            who = "Người chơi" if self.human_side == p else self.ai_label(p)
            self.text(who, self.f_small, C_TEXT, (card.x + 68, card.y + card_h // 2 + 3))
            self.text(f"{self.tally[p]}", self.f_h1, C_TEXT, (card.right - 16, card.y + 8), "topright")
            sub = "thắng"
            if self.mode in ("memory", "hidden"):
                sub = f"thắng · mất lượt {m.lost_turns[p]}"
            self.text(sub, self.f_tiny, C_MUTED, (card.right - 16, card.bottom - 18), "topright")
            y += card_h + 8
        if self.tally[0]:
            self.text(f"Hòa: {self.tally[0]}", self.f_tiny, C_MUTED, (panel.right, y - 6), "topright")

        # trạng thái
        y += 6
        tone = {"info": C_ACCENT, "good": C_O, "bad": C_DANGER}[self.status_tone]
        thinking = self.worker is not None and not self.worker.cancelled
        status_rect = pygame.Rect(x, y, w, status_h)
        pygame.draw.rect(self.screen, C_SURFACE, status_rect, border_radius=10)
        pygame.draw.rect(self.screen, mix(tone, C_BG, 0.55), status_rect, width=1, border_radius=10)
        tx = status_rect.x + 14
        if thinking:
            self.draw_spinner((status_rect.x + 24, status_rect.centery), C_ACCENT)
            tx = status_rect.x + 46
            el = time.perf_counter() - self.worker.t0
            lines = [f"{'X' if self.worker.player == 1 else 'O'} đang suy nghĩ…  {el:.1f}s"]
        else:
            lines = self.wrap(self.status, self.f_small, w - 28)[:3]
        for i, line in enumerate(lines):
            self.text(line, self.f_small, tone if not thinking else C_TEXT, (tx, status_rect.y + 8 + i * 17))
        y = status_rect.bottom + 8

        # nút điều khiển
        half = (w - 8) // 2
        label = "Tạm dừng" if self.playing else ("Tiếp tục" if m.game.move_count and not g.is_terminal() else "Bắt đầu")
        if self.button(pygame.Rect(x, y, half, btn_h), label, "primary", enabled=not g.is_terminal()):
            self.toggle_play()
        if self.button(pygame.Rect(x + half + 8, y, half, btn_h), "Ván mới  (R)"):
            self.new_match()
        y += btn_h + 8
        if self.button(pygame.Rect(x, y, half, btn_h - 6), "Đổi công thức UCT"):
            self.playing = False
            self.scene = "uct"
        if self.button(pygame.Rect(x + half + 8, y, half, btn_h - 6), "Đổi X/O & Bot"):
            self.playing = False
            self.scene = "setup"
        y += btn_h + 4

        # thiết lập
        rows = []
        if info.param_label:
            rows.append("param")
        rows += ["ai_x", "ai_o", "iters", "speed"]
        for key in rows:
            r = pygame.Rect(x, y, w, row_h)
            y += row_h + 4
            if key == "param":
                d = self.stepper(r, info.param_label, str(self.params[self.mode]),
                                 self.params[self.mode] > info.param_min, self.params[self.mode] < info.param_max,
                                 accent=MODE_COLORS[self.mode], value_w=70)
                if d:
                    self.change_param(d)
            elif key in ("ai_x", "ai_o"):
                p = 1 if key == "ai_x" else -1
                d = self.stepper(r, f"AI quân {'X' if p == 1 else 'O'}", AI_NAMES[self.kind[p]], value_w=120)
                if d:
                    self.cycle_kind(p, d)
            elif key == "iters":
                d = self.stepper(r, "Lượt lặp MCTS", f"{ITER_STEPS[self.iter_idx]:,}",
                                 self.iter_idx > 0, self.iter_idx < len(ITER_STEPS) - 1, value_w=90)
                self.iter_idx = max(0, min(len(ITER_STEPS) - 1, self.iter_idx + d))
            else:
                d = self.stepper(r, "Tốc độ ván", SPEEDS[self.speed_idx][0],
                                 self.speed_idx > 0, self.speed_idx < len(SPEEDS) - 1, value_w=90)
                self.speed_idx = max(0, min(len(SPEEDS) - 1, self.speed_idx + d))

        # chú thích riêng từng kiểu chơi
        legend = {"memory": "Quân mờ có dấu ? là quân AI đang đến lượt không nhìn thấy.",
                  "hidden": "Quân mờ có dấu ? là quân AI đang đến lượt không nhìn thấy.",
                  "blocked": "Ô gạch chéo là ô cấm. Ô cấm được random lại mỗi ván."}.get(self.mode)
        if legend:
            for line in self.wrap(legend, self.f_tiny, w):
                self.text(line, self.f_tiny, C_MUTED, (x, y + 2))
                y += 15
            y += 4

        # nhật ký nước đi (chỉ hiện nếu còn chỗ)
        y += 4
        foot = panel.bottom - 24
        lh = 20
        fit = (foot - (y + 24)) // lh
        if fit >= 2:
            self.text("Nhật ký nước đi", self.f_small_b, C_TEXT, (x, y))
            y += 24
        else:
            fit = 0
        for e in self.log[-fit:] if fit else []:
            col = C_X if e["p"] == 1 else C_O
            self.text(f"{e['n']:>3}.", self.f_small, C_MUTED, (x, y))
            self.text("X" if e["p"] == 1 else "O", self.f_small_b, col, (x + 40, y))
            if e["lost"]:
                self.text(f"{e['cell']}  ô đã bị chiếm → mất lượt", self.f_small, C_DANGER, (x + 62, y))
            else:
                self.text(e["cell"], self.f_small, C_TEXT, (x + 62, y))
                if e["dt"] >= 0.005:
                    self.text(f"{e['dt']:.2f}s", self.f_tiny, C_MUTED, (x + w, y + 2), "topright")
            y += lh
        self.text("[SPACE] chạy/dừng  ·  [R] ván mới  ·  [ESC] menu", self.f_tiny, C_MUTED, (x, panel.bottom - 4), "bottomleft")

    def draw_spinner(self, center, color):
        t = time.time() * 8
        for i in range(8):
            a = i * 0.785398
            dx, dy = pygame_cos_sin(a)
            k = ((t - i) % 8) / 8
            pygame.draw.circle(self.screen, mix(C_BORDER, color, 1 - k), (int(center[0] + dx * 11), int(center[1] + dy * 11)),
                               2 + int((1 - k) * 2))


def pygame_cos_sin(a):
    import math
    return math.cos(a), math.sin(a)

def main():
    App().run()

if __name__ == "__main__":
    main()

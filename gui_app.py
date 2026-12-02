import math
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
MENU_APPLY_TO = (1, -1)

MODE_PARAMS = {
    "std": dict(c_param=0.5),
    "no_sqrt": dict(c_param=0.5),
    "no_log": dict(c_param=0.1),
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

OPENING_PLIES = 0
MINIMAX_RANDOM_FIRST = True
SPEEDS = [("Tức thì", 0.0), ("Nhanh", 0.15), ("Vừa", 0.4), ("Chậm", 0.9)]

# Bảng màu tối hiện đại, độ tương phản cao
C_BG = (9, 13, 24)
C_BG_TOP = (14, 21, 38)
C_SURFACE = (18, 26, 44)
C_SURFACE2 = (26, 37, 60)
C_HOVER = (36, 51, 80)
C_BORDER = (52, 69, 99)
C_SHADOW = (4, 7, 14)
C_TEXT = (244, 247, 252)
C_MUTED = (148, 163, 184)
C_ACCENT = (251, 191, 36)
C_TEAL = (45, 212, 191)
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
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def fill_alpha(surf, rect, rgba, radius=0):
    if rect.w <= 0 or rect.h <= 0:
        return
    layer = pygame.Surface(rect.size, pygame.SRCALPHA)
    pygame.draw.rect(layer, rgba, layer.get_rect(), border_radius=radius)
    surf.blit(layer, rect.topleft)


def cell_label(rc):
    r, c = rc
    return f"{chr(ord('A') + c)}{r + 1}"


def random_first_move(game):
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
        except Exception as exc:
            self.error = exc
        self.dt = time.perf_counter() - self.t0

    @property
    def done(self):
        return not self.thread.is_alive()


class App:
    def __init__(self):
        pygame.init()
        pygame.font.init()
        try:
            import ctypes
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass
        sys.setswitchinterval(0.002)

        info = pygame.display.Info()
        self.desktop_size = (info.current_w, info.current_h)
        self.windowed_size = (
            max(1080, min(1360, info.current_w - 80)),
            max(700, min(860, info.current_h - 100)),
        )
        self.fullscreen = True
        self._apply_display_mode()

        pygame.display.set_caption("Gomoku AI Arena")
        self.clock = pygame.time.Clock()
        mk = lambda size, bold=False: pygame.font.SysFont(FONT_NAMES, size, bold=bold)
        self.f_title = mk(36, True)
        self.f_h1 = mk(23, True)
        self.f_h2 = mk(18, True)
        self.f_body = mk(16)
        self.f_small = mk(14)
        self.f_small_b = mk(14, True)
        self.f_tiny = mk(12)
        self.f_tiny_b = mk(12, True)
        self._text_cache = {}

        # Trạng thái chung
        self.scene = "engine"  # engine | home | uct | setup | game
        self.search_engine = "mcts"
        self.human_side = None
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

    def _apply_display_mode(self):
        if self.fullscreen:
            self.screen = pygame.display.set_mode(self.desktop_size, pygame.FULLSCREEN)
        else:
            self.screen = pygame.display.set_mode(self.windowed_size, pygame.RESIZABLE)

    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        self._apply_display_mode()

    def get_bot(self, kind_key, uct):
        if kind_key == "minimax":
            return self.bots["minimax"]

        rollout_name = kind_key.replace("mcts_", "")
        use_so = getattr(self, "search_engine", "mcts") == "so_ismcts"
        cache_key = ("so_ismcts" if use_so else "mcts", kind_key, uct)

        if cache_key not in self.mcts_cache:
            cls = SOISMCTS if use_so else MCTS
            self.mcts_cache[cache_key] = cls(
                mode=uct,
                rollout=rollout_name,
                variation=0.8,
                **MODE_PARAMS[uct],
            )
        return self.mcts_cache[cache_key]

    def new_match(self):
        if getattr(self, "worker", None) is not None:
            self.worker.cancelled = True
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
            self.status = f"Bạn cầm quân {side_txt}. Bấm ô trống trên bàn cờ để đi nước đầu tiên"
        else:
            self.status = "Bấm [SPACE] hoặc nút Bắt đầu để chạy ván đấu"
        self.status_tone = "info"

    def ai_label(self, p):
        k = self.kind[p]
        if k == "minimax":
            return AI_NAMES[k]
        prefix = "SO-ISMCTS" if self.search_engine == "so_ismcts" else AI_NAMES[k]
        if self.search_engine == "so_ismcts":
            prefix = f"SO-{AI_NAMES[k]}"
        return f"{prefix} · {self.current_uct[p]}"

    def set_status(self, text, tone="info"):
        self.status, self.status_tone = text, tone

    # --- Vòng lặp chính ---
    def run(self):
        while self.running:
            now = time.time()
            self.click = None
            for event in pygame.event.get():
                self.handle_event(event)
            if self.scene == "game":
                self.update(now)
            self.screen = pygame.display.get_surface()
            self.draw_background()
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

    def draw_background(self):
        W, H = self.screen.get_size()
        self.screen.fill(C_BG)
        # Dải sáng nhẹ trên cùng tạo chiều sâu
        top_band = pygame.Rect(0, 0, W, min(220, H // 3))
        fill_alpha(self.screen, top_band, (*C_BG_TOP, 180))
        pygame.draw.line(self.screen, (28, 39, 64), (0, 64), (W, 64), 1)

    # --- Sự kiện ---
    def handle_event(self, event):
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self.click = event.pos
        elif event.type == pygame.KEYDOWN:
            key = event.key
            if key == pygame.K_F11:
                self.toggle_fullscreen()
                return
            if self.scene == "engine":
                if key == pygame.K_1:
                    self.choose_engine("mcts")
                elif key == pygame.K_2:
                    self.choose_engine("so_ismcts")
                elif key == pygame.K_ESCAPE and self.fullscreen:
                    self.toggle_fullscreen()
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
            self.scene = "setup"

    def choose_engine(self, engine):
        self.search_engine = engine
        if engine != "so_ismcts":
            if self.setup_bot == "so_ismcts":
                self.setup_bot = "mcts_adv_heuristic"
            for p in (1, -1):
                if self.kind[p] == "so_ismcts":
                    self.kind[p] = "mcts_adv_heuristic"
        self.scene = "home"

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
                self.new_match()

    # --- Logic ván đấu ---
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

        if self.human_side == m.game.current_player:
            return

        if self.playing and self.worker is None and now >= self.next_time:
            self.start_turn(now)

    def get_game_layout(self):
        W, H = self.screen.get_size()
        top_y = 76
        margin = 20
        panel_w = max(350, min(440, int(W * 0.28)))
        panel = pygame.Rect(W - panel_w - margin, top_y, panel_w, H - top_y - margin)
        area = pygame.Rect(margin, top_y, W - panel_w - margin * 3, H - top_y - margin)
        return area, panel

    def handle_board_click(self):
        area, _ = self.get_game_layout()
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
            self.apply_move(p, random_first_move(view), 0.0)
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
            who = "Bạn" if self.human_side == p else self.ai_label(p)
            self.set_status(f"{side} ({who}) chọn {cell_label(move)}")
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
                who = "Bạn" if self.human_side == winner else self.ai_label(winner)
                self.set_status(f"KẾT THÚC: {'X' if winner == 1 else 'O'} ({who}) THẮNG!", "good")

    # --- Tiện ích vẽ UI ---
    def text(self, s, font, color, pos, anchor="topleft"):
        key = (id(font), s, color)
        surf = self._text_cache.get(key)
        if surf is None:
            if len(self._text_cache) > 800:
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

    def draw_card_box(self, rect, accent=None, active=False, hov=False, radius=14):
        shadow = rect.move(0, 4)
        fill_alpha(self.screen, shadow, (*C_SHADOW, 140), radius=radius)
        fill = C_HOVER if hov else C_SURFACE2
        pygame.draw.rect(self.screen, fill, rect, border_radius=radius)
        border_col = accent if (hov or active) and accent else C_BORDER
        pygame.draw.rect(self.screen, border_col, rect, width=2 if (hov or active) else 1, border_radius=radius)

    def draw_key_badge(self, rect, key_text, accent, active=False):
        fill_alpha(self.screen, rect, (*accent, 42 if active else 24), radius=10)
        pygame.draw.rect(self.screen, accent, rect, width=1, border_radius=10)
        self.text(key_text, self.f_h2, accent, rect.center, "center")

    def button(self, rect, label, kind="ghost", enabled=True):
        hov = enabled and self.hovered(rect)
        if kind == "primary":
            fill = mix(C_ACCENT, (255, 255, 255), 0.16) if hov else C_ACCENT
            fg, border = (18, 22, 32), fill
        elif kind == "danger":
            fill = (68, 28, 36) if hov else (50, 22, 29)
            fg, border = C_DANGER, (136, 45, 58)
        else:
            fill = C_HOVER if hov else C_SURFACE2
            fg, border = C_TEXT, C_BORDER
        if not enabled:
            fill, fg, border = C_SURFACE, C_BORDER, C_SURFACE2
        pygame.draw.rect(self.screen, fill, rect, border_radius=9)
        pygame.draw.rect(self.screen, border, rect, width=1, border_radius=9)
        self.text(label, self.f_small_b, fg, rect.center, "center")
        return enabled and self.clicked(rect)

    def arrow(self, rect, direction, enabled=True):
        hov = enabled and self.hovered(rect)
        pygame.draw.rect(self.screen, C_HOVER if hov else C_SURFACE, rect, border_radius=6)
        cx, cy, s = rect.centerx, rect.centery, max(4, rect.h // 5)
        pts = (
            [(cx + s, cy - s - 1), (cx + s, cy + s + 1), (cx - s, cy)]
            if direction < 0
            else [(cx - s, cy - s - 1), (cx - s, cy + s + 1), (cx + s, cy)]
        )
        pygame.draw.polygon(self.screen, C_TEXT if enabled else C_BORDER, pts)
        return enabled and self.clicked(rect)

    def stepper_rects(self, rect, value_w):
        b = rect.h - 8
        right = pygame.Rect(rect.right - 4 - b, rect.y + 4, b, b)
        value = pygame.Rect(right.x - value_w, rect.y, value_w, rect.h)
        left = pygame.Rect(value.x - b, rect.y + 4, b, b)
        return left, value, right

    def stepper(self, rect, label, value_text, can_dec=True, can_inc=True, value_w=118, accent=None):
        pygame.draw.rect(self.screen, C_SURFACE2, rect, border_radius=9)
        pygame.draw.rect(self.screen, C_BORDER, rect, width=1, border_radius=9)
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
        r.inflate_ip(22, 10)
        setattr(r, anchor, pos)
        fill_alpha(self.screen, r, (*color, 34), radius=r.h // 2)
        pygame.draw.rect(self.screen, color, r, width=1, border_radius=r.h // 2)
        self.screen.blit(surf, surf.get_rect(center=r.center))
        return r

    def draw_topbar(self, step_idx, back_target=None):
        W, _ = self.screen.get_size()
        if back_target is not None:
            if self.button(pygame.Rect(24, 14, 124, 36), "←  Quay lại"):
                self.playing = False
                self.scene = back_target
                return True
        else:
            self.text("GOMOKU AI ARENA", self.f_h2, C_ACCENT, (24, 32), "midleft")

        # Thanh tiến trình 5 bước ở giữa thanh tiêu đề
        steps = [
            ("engine", "1. Bộ tìm kiếm"),
            ("home", "2. Kiểu chơi"),
            ("uct", "3. Công thức UCT"),
            ("setup", "4. Phe & Bot"),
            ("game", "5. Ván đấu"),
        ]
        pill_w = 132
        gap = 8
        total_w = len(steps) * pill_w + (len(steps) - 1) * gap
        sx = (W - total_w) // 2
        if sx > 170:
            for i, (sc_key, label) in enumerate(steps):
                r = pygame.Rect(sx + i * (pill_w + gap), 17, pill_w, 30)
                is_cur = i == step_idx
                is_past = i < step_idx
                col = C_ACCENT if is_cur else (C_TEAL if is_past else C_MUTED)
                if is_cur:
                    fill_alpha(self.screen, r, (*C_ACCENT, 32), radius=15)
                    pygame.draw.rect(self.screen, C_ACCENT, r, width=1, border_radius=15)
                elif is_past:
                    fill_alpha(self.screen, r, (*C_TEAL, 18), radius=15)
                self.text(label, self.f_tiny_b if is_cur else self.f_tiny, col, r.center, "center")
                if is_past and self.clicked(r):
                    self.playing = False
                    self.scene = sc_key
                    return True

        # Nút Toàn màn hình / Thu nhỏ & Thoát ở góc phải
        win_label = "Thu nhỏ (F11)" if self.fullscreen else "Toàn màn hình (F11)"
        if self.button(pygame.Rect(W - 246, 14, 152, 36), win_label):
            self.toggle_fullscreen()
        if self.button(pygame.Rect(W - 86, 14, 62, 36), "Thoát", kind="danger"):
            self.running = False
        return False

    # --- Màn hình 0: Chọn bộ tìm kiếm ---
    def draw_engine(self):
        if self.draw_topbar(0, back_target=None):
            return
        W, H = self.screen.get_size()
        self.text("Gomoku AI Arena", self.f_title, C_TEXT, (W // 2, int(H * 0.16)), "center")
        self.text("Chọn kiến trúc tìm kiếm cho tác nhân MCTS", self.f_body, C_MUTED, (W // 2, int(H * 0.16) + 42), "center")

        cards = [
            (
                "mcts",
                "1",
                "MCTS Chuẩn (Không dùng SO-ISMCTS)",
                "Tìm kiếm trên trạng thái quan sát hiện tại bằng cây MCTS chuẩn và các biến thể công thức UCT.",
                C_ACCENT,
            ),
            (
                "so_ismcts",
                "2",
                "SO-ISMCTS (Single-Observer Information Set MCTS)",
                "Lấy mẫu nhiều determinization nhất quán với vùng quan sát & tập ô đã biết bị chiếm (known).",
                C_TEAL,
            ),
        ]

        box_w = min(880, W - 80)
        x = (W - box_w) // 2
        card_h = 122
        gap = 20
        top = int(H * 0.30)

        for i, (eng_key, num, title, desc, accent) in enumerate(cards):
            rect = pygame.Rect(x, top + i * (card_h + gap), box_w, card_h)
            hov = self.hovered(rect)
            active = self.search_engine == eng_key
            self.draw_card_box(rect, accent=accent, active=active, hov=hov, radius=16)

            badge = pygame.Rect(rect.x + 22, rect.centery - 22, 44, 44)
            self.draw_key_badge(badge, num, accent, active or hov)

            self.text(title, self.f_h1, C_TEXT, (badge.right + 20, rect.y + 34), "midleft")
            for j, line in enumerate(self.wrap(desc, self.f_small, box_w - 115)[:2]):
                self.text(line, self.f_small, C_MUTED, (badge.right + 20, rect.y + 64 + j * 20))
            if self.clicked(rect):
                self.choose_engine(eng_key)

        self.text(
            "Phím tắt: [1] MCTS Chuẩn  ·  [2] SO-ISMCTS  ·  [F11] Đổi chế độ màn hình",
            self.f_tiny,
            C_MUTED,
            (W // 2, H - 26),
            "center",
        )

    def draw_mode_icon(self, rect, mode, color):
        g = 3
        gap = 3
        s = (min(rect.w, rect.h) - gap * (g - 1)) // g
        x0 = rect.centerx - (s * g + gap * (g - 1)) // 2
        y0 = rect.centery - (s * g + gap * (g - 1)) // 2
        stones = {(0, 0): C_X, (1, 1): C_O, (2, 2): C_X, (0, 2): C_O}
        for r in range(g):
            for c in range(g):
                t = pygame.Rect(x0 + c * (s + gap), y0 + r * (s + gap), s, s)
                is_blk = mode == "blocked" and (r, c) in ((0, 1), (2, 0))
                pygame.draw.rect(self.screen, C_BLOCK if is_blk else C_SURFACE, t, border_radius=4)
                if is_blk:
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

    # --- Màn hình 1: Chọn kiểu chơi ---
    def draw_home(self):
        if self.draw_topbar(1, back_target="engine"):
            return
        W, H = self.screen.get_size()
        self.text("Chọn chế độ môi trường", self.f_title, C_TEXT, (W // 2, 108), "center")
        eng_label = "SO-ISMCTS" if self.search_engine == "so_ismcts" else "MCTS Chuẩn"
        self.chip(f"Bộ tìm kiếm: {eng_label}", (W // 2, 142), C_TEAL if self.search_engine == "so_ismcts" else C_ACCENT, "midtop")

        n = len(MODE_ORDER)
        gap = 14
        top = 190
        card_h = max(88, min(118, (H - top - 64) // n - gap))
        card_w = min(920, W - 80)
        x = (W - card_w) // 2

        for i, key in enumerate(MODE_ORDER):
            info, color = MODES[key], MODE_COLORS[key]
            rect = pygame.Rect(x, top + i * (card_h + gap), card_w, card_h)
            hov = self.hovered(rect)
            self.draw_card_box(rect, accent=color, active=self.mode == key, hov=hov, radius=15)
            pygame.draw.rect(self.screen, color, pygame.Rect(rect.x, rect.y + 14, 5, rect.h - 28), border_radius=3)

            icon = pygame.Rect(rect.x + 22, rect.y + 14, card_h - 28, card_h - 28)
            self.draw_mode_icon(icon, key, color)

            tx = icon.right + 20
            badge = pygame.Rect(tx, rect.y + 16, 26, 26)
            self.draw_key_badge(badge, str(i + 1), color, hov)
            self.text(info.title, self.f_h1, C_TEXT, (badge.right + 12, badge.centery), "midleft")

            right_pad = 275 if info.param_label else 24
            for j, line in enumerate(self.wrap(info.subtitle, self.f_small, card_w - (tx - rect.x) - right_pad)[:2]):
                self.text(line, self.f_small, C_MUTED, (tx, rect.y + 50 + j * 19))

            consumed = False
            if info.param_label:
                srect = pygame.Rect(rect.right - 252, rect.centery - 22, 234, 46)
                p = self.params[key]
                self.text(info.param_label, self.f_tiny, C_MUTED, (srect.centerx, srect.y - 4), "midbottom")
                l, v, r = self.stepper_rects(srect, 96)
                pygame.draw.rect(self.screen, C_SURFACE, srect, border_radius=10)
                pygame.draw.rect(self.screen, C_BORDER, srect, width=1, border_radius=10)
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

        self.text(
            "Bấm vào thẻ hoặc phím [1 → 4] để chọn  ·  Dùng ◀ ▶ để chỉnh tham số môi trường",
            self.f_tiny,
            C_MUTED,
            (W // 2, H - 26),
            "center",
        )

    # --- Màn hình 2: Chọn công thức UCT ---
    def draw_uct(self):
        if self.draw_topbar(2, back_target="home"):
            return
        W, H = self.screen.get_size()
        color = MODE_COLORS[self.mode]
        self.text("Chọn công thức chọn nhánh UCT", self.f_title, C_TEXT, (W // 2, 108), "center")
        info = MODES[self.mode]
        label = info.title + (f"  ·  {self.params[self.mode]}" if info.param_label else "")
        self.chip(label, (W // 2, 142), color, "midtop")

        n = len(UCT_VARIANTS)
        gap = 12
        top = 192
        h = max(64, min(96, (H - top - 64) // n - gap))
        w = min(880, W - 80)
        x = (W - w) // 2

        for i, (key, name, formula) in enumerate(UCT_VARIANTS):
            rect = pygame.Rect(x, top + i * (h + gap), w, h)
            hov = self.hovered(rect)
            active = self.current_uct[1] == key
            self.draw_card_box(rect, accent=C_ACCENT, active=active, hov=hov, radius=13)

            badge = pygame.Rect(rect.x + 20, rect.centery - 18, 36, 36)
            self.draw_key_badge(badge, str(i + 1), C_ACCENT, hov or active)

            self.text(name, self.f_h2, C_TEXT, (badge.right + 18, rect.y + h * 0.34), "midleft")
            self.text(formula, self.f_body, C_ACCENT, (badge.right + 18, rect.y + h * 0.70), "midleft")
            if self.clicked(rect):
                self.choose_uct(key)

        self.text("Bấm chọn biến thể UCT (hoặc phím [1 → 5])  ·  [ESC] quay lại", self.f_tiny, C_MUTED, (W // 2, H - 26), "center")

    # --- Màn hình 3: Chọn phe & Bot ---
    def draw_setup(self):
        if self.draw_topbar(3, back_target="uct"):
            return
        W, H = self.screen.get_size()
        color = MODE_COLORS[self.mode]
        self.text("Thiết lập phe đấu và đối thủ", self.f_title, C_TEXT, (W // 2, 108), "center")
        uct_active = self.current_uct[1]
        self.chip(f"{MODES[self.mode].title}  ·  UCT: {uct_active}", (W // 2, 142), color, "midtop")

        box_w = min(820, W - 80)
        x = (W - box_w) // 2

        bot_row = pygame.Rect(x, 196, box_w, 52)
        d = self.stepper(bot_row, "Bot đối thủ (khi bạn tham gia chơi)", AI_NAMES[self.setup_bot], value_w=190, accent=C_ACCENT)
        if d:
            idx = STRATEGIES.index(self.setup_bot)
            self.setup_bot = STRATEGIES[(idx + d) % len(STRATEGIES)]

        btn_h = 92
        gap = 16
        options = [
            ("1", "Cầm quân X (Đi trước)", f"Bạn cầm X · Bot ({AI_NAMES[self.setup_bot]}) cầm O", C_X, lambda: self.start_human_match(1)),
            ("2", "Cầm quân O (Đi sau)", f"Bot ({AI_NAMES[self.setup_bot]}) cầm X · Bạn cầm O", C_O, lambda: self.start_human_match(-1)),
            ("3", "Chế độ AI vs AI (Tự động đối kháng)", "Quan sát hai tác nhân AI tự thi đấu và theo dõi thông số", C_ACCENT, self.start_ai_vs_ai_match),
        ]
        for i, (num, title, desc, accent, action) in enumerate(options):
            rect = pygame.Rect(x, 272 + i * (btn_h + gap), box_w, btn_h)
            hov = self.hovered(rect)
            self.draw_card_box(rect, accent=accent, active=False, hov=hov, radius=14)

            badge = pygame.Rect(rect.x + 22, rect.centery - 20, 40, 40)
            self.draw_key_badge(badge, num, accent, hov)

            self.text(title, self.f_h2, C_TEXT, (badge.right + 18, rect.y + 30), "midleft")
            self.text(desc, self.f_small, C_MUTED, (badge.right + 18, rect.y + 62), "midleft")
            if self.clicked(rect):
                action()

        self.text("Phím tắt: [1] Quân X  ·  [2] Quân O  ·  [3] AI vs AI  ·  [ESC] Quay lại", self.f_tiny, C_MUTED, (W // 2, H - 26), "center")

    # --- Màn hình 4: Bàn cờ & Ván đấu ---
    def board_geometry(self, area):
        n = BOARD_SIZE
        label = 28
        side = min(area.w, area.h)
        cell = max(24, (side - label - 24) // n)
        gw = cell * n
        x0 = area.x + label + (area.w - label - gw) // 2
        y0 = area.y + label + (area.h - label - gw) // 2
        return x0, y0, cell

    def draw_game(self):
        if self.draw_topbar(4, back_target="setup"):
            return
        W, H = self.screen.get_size()
        color = MODE_COLORS[self.mode]
        info = MODES[self.mode]
        chip_text = f"{info.title}" + (f" ({self.params[self.mode]})" if info.param_label else "") + f"  ·  {BOARD_SIZE}×{BOARD_SIZE} ({WIN_CHAIN} quân)"
        self.chip(chip_text, (162, 32), color, "midleft")

        area, panel = self.get_game_layout()
        self.draw_board(area)
        self.draw_panel(panel)

    def draw_board(self, area):
        m = self.match
        g = m.game
        n = BOARD_SIZE
        x0, y0, cell = self.board_geometry(area)
        gap = max(2, cell // 16)
        board_rect = pygame.Rect(x0 - 12, y0 - 12, cell * n + 24, cell * n + 24)

        fill_alpha(self.screen, board_rect.move(0, 6), (*C_SHADOW, 170), radius=16)
        pygame.draw.rect(self.screen, C_SURFACE, board_rect, border_radius=16)
        pygame.draw.rect(self.screen, C_BORDER, board_rect, width=1, border_radius=16)

        for i in range(n):
            self.text(chr(ord("A") + i), self.f_tiny_b, C_MUTED, (x0 + i * cell + cell // 2, y0 - 20), "center")
            self.text(str(i + 1), self.f_tiny_b, C_MUTED, (x0 - 22, y0 + i * cell + cell // 2), "center")

        mover = g.current_player
        hidden = m.hidden_cells(mover) if not g.is_terminal() else set()
        win_line = set(m.winning_line())
        ev = m.last_event
        can_human_hover = (self.human_side == mover) and not g.is_terminal() and (self.worker is None)

        for r in range(n):
            for c in range(n):
                t = pygame.Rect(x0 + c * cell + gap // 2, y0 + r * cell + gap // 2, cell - gap, cell - gap)
                v = g.cells[r * n + c]
                if v == BLOCKED:
                    self.draw_blocked_tile(t)
                    continue

                is_win = (r, c) in win_line
                is_hov = can_human_hover and v == 0 and self.hovered(t)
                fill = mix(C_SURFACE2, C_ACCENT, 0.30) if is_win else (C_HOVER if is_hov else C_SURFACE2)
                pygame.draw.rect(self.screen, fill, t, border_radius=max(4, cell // 10))

                if v in (1, -1):
                    self.draw_stone(t, v, dim=((r * n + c) in hidden))
                    if (r * n + c) in hidden:
                        self.text("?", self.f_tiny_b, C_MUTED, (t.right - 7, t.y + 9), "center")
                elif is_hov:
                    self.draw_stone(t, mover, dim=True)

        if g.last_move is not None:
            r, c = g.last_move
            t = pygame.Rect(x0 + c * cell + gap // 2, y0 + r * cell + gap // 2, cell - gap, cell - gap)
            pygame.draw.rect(self.screen, C_ACCENT, t, width=3, border_radius=max(4, cell // 10))

        if ev and ev[0] == "lost":
            r, c = ev[2]
            t = pygame.Rect(x0 + c * cell + gap // 2, y0 + r * cell + gap // 2, cell - gap, cell - gap)
            pygame.draw.rect(self.screen, C_DANGER, t, width=3, border_radius=max(4, cell // 10))
            self.text("!", self.f_h2, C_DANGER, t.center, "center")

        if g.is_terminal():
            self.draw_result_banner(board_rect)

    def draw_blocked_tile(self, t):
        pygame.draw.rect(self.screen, C_BLOCK, t, border_radius=max(4, t.w // 10))
        step = max(6, t.w // 5)
        for k in range(step, t.w + t.h, step):
            a = (t.x + min(k, t.w), t.y + max(0, k - t.w))
            b = (t.x + max(0, k - t.h), t.y + min(k, t.h))
            pygame.draw.line(self.screen, C_HATCH, a, b, 1)
        pygame.draw.rect(self.screen, C_HATCH, t, width=1, border_radius=max(4, t.w // 10))

    def draw_stone(self, t, v, dim=False):
        col = C_X if v == 1 else C_O
        if dim:
            col = mix(col, C_SURFACE2, 0.62)
        w = max(3, t.w // 9)
        if v == 1:
            pad = t.w * 0.25
            a, b = (t.x + pad, t.y + pad), (t.right - pad, t.bottom - pad)
            c, d = (t.right - pad, t.y + pad), (t.x + pad, t.bottom - pad)
            pygame.draw.line(self.screen, col, a, b, w)
            pygame.draw.line(self.screen, col, c, d, w)
            for pt in (a, b, c, d):
                pygame.draw.circle(self.screen, col, pt, w // 2)
        else:
            pygame.draw.circle(self.screen, col, t.center, int(t.w * 0.29), w)

    def draw_result_banner(self, board_rect):
        g = self.match.game
        w = g.check_winner()
        text = "KẾT QUẢ: HÒA" if w == 0 else f"{'X' if w == 1 else 'O'} GIÀNH CHIẾN THẮNG!"
        col = C_ACCENT if w == 0 else (C_X if w == 1 else C_O)
        line = self.match.winning_line()
        mean_row = sum(r for r, _ in line) / len(line) if line else BOARD_SIZE / 2
        r = pygame.Rect(0, 0, min(board_rect.w - 36, 440), 58)
        r.centerx = board_rect.centerx
        r.y = board_rect.bottom - r.h - 14 if mean_row < BOARD_SIZE / 2 else board_rect.y + 14
        fill_alpha(self.screen, r, (9, 13, 24, 240), radius=14)
        pygame.draw.rect(self.screen, col, r, width=2, border_radius=14)
        self.text(text, self.f_h2, col, (r.x + 20, r.centery), "midleft")
        self.text("[R] Ván mới", self.f_small_b, C_TEXT, (r.right - 18, r.centery), "midright")

    # --- Bảng điều khiển bên phải ---
    def draw_panel(self, panel):
        m = self.match
        g = m.game
        info = MODES[self.mode]
        x, w = panel.x, panel.w
        y = panel.y
        compact = panel.h < 680
        card_h, status_h, row_h, btn_h = (60, 56, 32, 36) if compact else (70, 62, 36, 42)

        # Thẻ 2 người chơi
        for p in (1, -1):
            card = pygame.Rect(x, y, w, card_h)
            active = (g.current_player == p) and not g.is_terminal()
            self.draw_card_box(card, accent=C_ACCENT if active else None, active=active, radius=12)

            side = pygame.Rect(card.x + 12, card.y + (card_h - 46) // 2, 46, 46)
            pygame.draw.rect(self.screen, C_SURFACE, side, border_radius=9)
            self.draw_stone(side, p)

            self.text(
                f"Quân {'X' if p == 1 else 'O'}" + ("  ·  Đang đi" if active else ""),
                self.f_small_b,
                C_X if p == 1 else C_O,
                (card.x + 70, card.y + card_h // 2 - 21),
            )
            who = "Người chơi (Bạn)" if self.human_side == p else self.ai_label(p)
            self.text(who, self.f_small, C_TEXT, (card.x + 70, card.y + card_h // 2 + 3))
            self.text(f"{self.tally[p]}", self.f_h1, C_TEXT, (card.right - 16, card.y + 8), "topright")
            sub = "thắng" if self.mode not in ("memory", "hidden") else f"thắng · mất lượt {m.lost_turns[p]}"
            self.text(sub, self.f_tiny, C_MUTED, (card.right - 16, card.bottom - 18), "topright")
            y += card_h + 8

        if self.tally[0]:
            self.text(f"Số ván hòa: {self.tally[0]}", self.f_tiny, C_MUTED, (panel.right, y - 4), "topright")

        # Khung trạng thái
        y += 6
        tone = {"info": C_ACCENT, "good": C_O, "bad": C_DANGER}[self.status_tone]
        thinking = self.worker is not None and not self.worker.cancelled
        status_rect = pygame.Rect(x, y, w, status_h)
        pygame.draw.rect(self.screen, C_SURFACE, status_rect, border_radius=10)
        pygame.draw.rect(self.screen, mix(tone, C_BG, 0.45), status_rect, width=1, border_radius=10)
        tx = status_rect.x + 14
        if thinking:
            self.draw_spinner((status_rect.x + 24, status_rect.centery), C_ACCENT)
            tx = status_rect.x + 46
            el = time.perf_counter() - self.worker.t0
            lines = [f"{'X' if self.worker.player == 1 else 'O'} đang tính toán nước đi…  {el:.1f}s"]
        else:
            lines = self.wrap(self.status, self.f_small, w - 28)[:3]
        for i, line in enumerate(lines):
            self.text(line, self.f_small, tone if not thinking else C_TEXT, (tx, status_rect.y + 9 + i * 18))
        y = status_rect.bottom + 10

        # Nút điều khiển
        half = (w - 8) // 2
        label = "Tạm dừng" if self.playing else ("Tiếp tục" if m.game.move_count and not g.is_terminal() else "Bắt đầu")
        if self.button(pygame.Rect(x, y, half, btn_h), label, "primary", enabled=not g.is_terminal()):
            self.toggle_play()
        if self.button(pygame.Rect(x + half + 8, y, half, btn_h), "Ván mới  (R)"):
            self.new_match()
        y += btn_h + 8
        if self.button(pygame.Rect(x, y, half, btn_h - 6), "Đổi UCT"):
            self.playing = False
            self.scene = "uct"
        if self.button(pygame.Rect(x + half + 8, y, half, btn_h - 6), "Đổi X/O & Bot"):
            self.playing = False
            self.scene = "setup"
        y += btn_h + 4

        # Tham số trực tiếp
        rows = (["param"] if info.param_label else []) + ["ai_x", "ai_o", "iters", "speed"]
        for key in rows:
            r = pygame.Rect(x, y, w, row_h)
            y += row_h + 5
            if key == "param":
                d = self.stepper(
                    r,
                    info.param_label,
                    str(self.params[self.mode]),
                    self.params[self.mode] > info.param_min,
                    self.params[self.mode] < info.param_max,
                    accent=MODE_COLORS[self.mode],
                    value_w=76,
                )
                if d:
                    self.change_param(d)
            elif key in ("ai_x", "ai_o"):
                p = 1 if key == "ai_x" else -1
                d = self.stepper(r, f"AI quân {'X' if p == 1 else 'O'}", AI_NAMES[self.kind[p]], value_w=132)
                if d:
                    self.cycle_kind(p, d)
            elif key == "iters":
                d = self.stepper(
                    r,
                    "Số vòng lặp MCTS",
                    f"{ITER_STEPS[self.iter_idx]:,}",
                    self.iter_idx > 0,
                    self.iter_idx < len(ITER_STEPS) - 1,
                    value_w=96,
                )
                self.iter_idx = max(0, min(len(ITER_STEPS) - 1, self.iter_idx + d))
            else:
                d = self.stepper(
                    r,
                    "Tốc độ đánh",
                    SPEEDS[self.speed_idx][0],
                    self.speed_idx > 0,
                    self.speed_idx < len(SPEEDS) - 1,
                    value_w=96,
                )
                self.speed_idx = max(0, min(len(SPEEDS) - 1, self.speed_idx + d))

        legend = {
            "memory": "Quân mờ có dấu ? là quân AI đang đến lượt không nhìn thấy.",
            "hidden": "Quân mờ có dấu ? là quân AI đang đến lượt không nhìn thấy.",
            "blocked": "Ô gạch chéo là ô cấm (tự động random lại mỗi ván mới).",
        }.get(self.mode)
        if legend:
            for line in self.wrap(legend, self.f_tiny, w):
                self.text(line, self.f_tiny, C_MUTED, (x, y + 2))
                y += 16
            y += 4

        # Nhật ký nước đi
        y += 6
        foot = panel.bottom - 24
        lh = 21
        fit = (foot - (y + 26)) // lh
        if fit >= 2:
            pygame.draw.line(self.screen, C_BORDER, (x, y), (x + w, y), 1)
            y += 6
            self.text("Nhật ký nước đi", self.f_small_b, C_TEXT, (x, y))
            y += 24
        else:
            fit = 0

        for e in self.log[-fit:] if fit else []:
            col = C_X if e["p"] == 1 else C_O
            self.text(f"{e['n']:>3}.", self.f_small, C_MUTED, (x, y))
            self.text("X" if e["p"] == 1 else "O", self.f_small_b, col, (x + 40, y))
            if e["lost"]:
                self.text(f"{e['cell']}  bị chiếm → mất lượt", self.f_small, C_DANGER, (x + 62, y))
            else:
                self.text(e["cell"], self.f_small, C_TEXT, (x + 62, y))
                if e["dt"] >= 0.005:
                    self.text(f"{e['dt']:.2f}s", self.f_tiny, C_MUTED, (x + w, y + 2), "topright")
            y += lh

        self.text("[SPACE] Chạy/Dừng  ·  [R] Ván mới  ·  [F11] Toàn màn hình", self.f_tiny, C_MUTED, (x, panel.bottom - 2), "bottomleft")

    def draw_spinner(self, center, color):
        t = time.time() * 8
        for i in range(8):
            a = i * 0.785398
            dx, dy = math.cos(a), math.sin(a)
            k = ((t - i) % 8) / 8
            pygame.draw.circle(
                self.screen,
                mix(C_BORDER, color, 1 - k),
                (int(center[0] + dx * 11), int(center[1] + dy * 11)),
                2 + int((1 - k) * 2),
            )


def main():
    App().run()


if __name__ == "__main__":
    main()
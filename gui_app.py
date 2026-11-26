import pygame
import sys
import time
import random
from games.tictactoe import TicTacToeGame
from core.minimax import MinimaxAlphaBeta
from core.mcts import MCTS

BOARD_SIZE = 10
CELL_SIZE = 50
MARGIN = 5
GRID_ORIGIN_Y = 100

WINDOW_WIDTH = BOARD_SIZE * (CELL_SIZE + MARGIN) + MARGIN
WINDOW_HEIGHT = BOARD_SIZE * (CELL_SIZE + MARGIN) + MARGIN + GRID_ORIGIN_Y

# Mẫu màu sắc (Dark Theme)
COLOR_BG = (15, 23, 42)
COLOR_GRID_BG = (51, 65, 85)
COLOR_CELL = (30, 41, 59)
COLOR_TEXT = (248, 250, 252)
COLOR_HELP = (148, 163, 184)
COLOR_PLAYER1 = (244, 63, 94)    # Đỏ: quân X (người đi trước)
COLOR_PLAYER2 = (16, 185, 129)   # Xanh: quân O (người đi sau)
COLOR_LAST_MOVE = (251, 191, 36)  # Vàng đánh dấu nước vừa đi

# Các mức số lượt lặp của MCTS, đổi bằng phím [↑] [↓]
ITER_STEPS = [100, 300, 500, 1000, 5000]
COLOR_BTN_HOVER = (42, 54, 74)

UCT_VARIANTS = [
    ("std", "Standard UCT", "W/N + c·√(ln N / n)"),
    ("no_sqrt", "No Sqrt variant UCT", "W/N + c·ln N / n"),
    ("no_log", "No Log variant UCT", "W/N + c·√(N / n)"),
    ("anneal", "Annealed c UCT (improved)", "W/N c(t)·√(ln N / n),  c(t): c → c/2"),
    ("gen", "Exponent n^q UCT (improved)", "W/N + c·√(ln N) / n^q,  q = 0.4"),
]
MENU_APPLY_TO = (1, -1)

MODE_PARAMS = {
    "std": dict(c_param = 0.5),
    "no_sqrt": dict(c_param = 0.5),
    "no_log": dict(c_param = 0.1),  #dat thanh 0.5 neu muon nhu cu
    "anneal": dict(c_param = 1.0),
    "gen": dict(c_param = 0.5, q = 0.4),
}

def menu_rects():
    #w, h, gap = WINDOW_WIDTH - 60, 100, 18
    n = len(UCT_VARIANTS)
    w, gap = WINDOW_WIDTH - 60, 12
    h = min(100, (WINDOW_HEIGHT - 210) // n - gap)
    return [pygame.Rect(30, 150 + i * (h + gap), w, h) for i in range(len(UCT_VARIANTS))]

def draw_menu(screen, fonts, mouse):
    font_title, font_status, font_help = fonts
    screen.fill(COLOR_BG)
    title = font_title.render("Tictactoe AI Arena", True, COLOR_TEXT)
    screen.blit(title, (WINDOW_WIDTH // 2 - title.get_width() // 2, 30))
    sub = font_status.render("Chọn biến thể công thức UCT cho MCTS", True, COLOR_LAST_MOVE)
    screen.blit(sub, (WINDOW_WIDTH // 2 - sub.get_width() // 2, 85))
    for rect, (mode, name, formula) in zip(menu_rects(), UCT_VARIANTS):
        pygame.draw.rect(screen, COLOR_BTN_HOVER if rect.collidepoint(mouse) else COLOR_CELL, rect, border_radius=10)
        pygame.draw.rect(screen, COLOR_GRID_BG, rect, width=2, border_radius=10)
        n = font_title.render(name, True, COLOR_TEXT)
        f = font_status.render(formula, True, COLOR_LAST_MOVE)
        #screen.blit(n, n.get_rect(center=(rect.centerx, rect.y + 34)))
        screen.blit(n, n.get_rect(center=(rect.centerx, rect.y + int(rect.h * 0.34))))
        #screen.blit(f, f.get_rect(center=(rect.centerx, rect.y + 70)))
        screen.blit(f, f.get_rect(center=(rect.centerx, rect.y + int(rect.h * 0.72))))
    hint = font_help.render("Bấm vào một nút (hoặc phím 1 -> 5)  |  trong ván: [ESC] quay về menu", True, COLOR_HELP)
    screen.blit(hint, (WINDOW_WIDTH // 2 - hint.get_width() // 2, menu_rects()[-1].bottom + 24))

def handle_menu_event(event):
    if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
        for rect, variant in zip(menu_rects(), UCT_VARIANTS):
            if rect.collidepoint(event.pos):
                return variant[0]
    #elif event.type == pygame.KEYDOWN and event.key in (pygame.K_1, pygame.K_2, pygame.K_3):
    elif event.type == pygame.KEYDOWN and event.key in pygame.K_1 <= event.key < pygame.K_1 + len(UCT_VARIANTS):
        return UCT_VARIANTS[event.key - pygame.K_1][0]
    return None

def random_opening(game, plies):
    for _ in range(plies):
        game = game.make_move(random.choice(game.get_legal_actions()))
    return game


def random_first_move(game):
    if game.move_count == 0:
        mid = game.size // 2
        return (mid + random.randint(-1, 1), mid + random.randint(-1, 1))
    return random.choice(game.get_legal_actions())

def fmt_name(k):
    mapping = {
        "minimax": "Minimax",
        "mcts_random": "MCTS-Rand",
        "mcts_heuristic": "MCTS-Heur",
        "mcts_eval": "MCTS-Eval",
    }
    return mapping.get(k, k.upper())

def main():
    pygame.init()
    pygame.font.init()

    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("Tictactoe AI Arena")

    font_title = pygame.font.SysFont("Segoe UI", 22, bold=True)
    font_status = pygame.font.SysFont("Segoe UI", 16)
    font_help = pygame.font.SysFont("Segoe UI", 13)
    font_cell = pygame.font.SysFont("Segoe UI", 28, bold=True)

    kind = {1: "minimax", -1: "mcts"}       # thuật toán của X (1) và O (-1): "mcts" hoặc "minimax"
    iter_idx = 4                            # chỉ số trong ITER_STEPS
    OPENING_PLIES = 0                       # số nước khai cuộc ngẫu nhiên mỗi ván (0 = tắt)
    MINIMAX_RANDOM_FIRST = True             # nước đầu tiên của Minimax chọn ngẫu nhiên
    DELAY_SECONDS = 0.3                     # độ trễ giữa các nước (MCTS tự mất thêm thời gian nghĩ)

    # Hai bot dùng chung cho cả hai bên
    # Khởi tạo tập hợp các con Bot AI với đầy đủ các biến thể rollout
    bots = {
        "minimax": MinimaxAlphaBeta(max_depth=2),
        "mcts_random": MCTS(c_param=0.5, rollout='random', variation=0.8),
        "mcts_heuristic": MCTS(c_param=0.5, rollout='heuristic', variation=0.8),
        "mcts_eval": MCTS(c_param=0.5, rollout='eval', eval_scale=3000, variation=0.8),
    }
    strategy_list = ["minimax", "mcts_random", "mcts_heuristic", "mcts_eval"]
    kind = {1: "mcts_random", -1: "mcts_heuristic"}
    uct_variants = [v[0] for v in UCT_VARIANTS]
    current_uct = {1: "std", -1: "std"}                 
    scene = "menu"                                      
    mcts_cache = {}

    def get_bot(kind_key, uct):
        if kind_key == "minimax":
            return bots["minimax"]
        if (kind_key, uct) not in mcts_cache:
            #mcts_cache[(kind_key, uct)] = MCTS(c_param=0.5, mode=uct, rollout=kind_key.replace("mcts_", ""), variation=0.8)
            mcts_cache[(kind_key, uct)] = MCTS(mode=uct, rollout=kind_key.replace("mcts_", ""), variation=0.8, **MODE_PARAMS[uct])
        return mcts_cache[(kind_key, uct)]

    game = random_opening(TicTacToeGame(size=BOARD_SIZE, win_chain=5), OPENING_PLIES)
    moves_made = {1: 0, -1: 0}              # số nước mỗi bên đã đi trong ván hiện tại

    is_playing = False
    last_move_time = 0
    status_text = "Bấm [SPACE] để Bắt đầu / Tạm dừng"

    running = True
    while running:
        current_time = time.time()

        # Xử lý sự kiện từ bàn phím
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif scene == "menu":
                chosen = handle_menu_event(event)
                if chosen is not None:
                    for p in (1, -1):
                        current_uct[p] = chosen if p in MENU_APPLY_TO else "std"
                    game = random_opening(TicTacToeGame(size=BOARD_SIZE, win_chain=5), OPENING_PLIES)
                    moves_made = {1: 0, -1: 0}
                    is_playing = False
                    status_text = "Bấm [SPACE] để Bắt đầu / Tạm dừng"
                    scene = "game"
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE and not game.is_terminal():
                    is_playing = not is_playing
                    status_text = "Trận đấu đang diễn ra..." if is_playing else "Tạm dừng trận đấu."
                elif event.key == pygame.K_r:
                    game = random_opening(TicTacToeGame(size=BOARD_SIZE, win_chain=5), OPENING_PLIES)
                    moves_made = {1: 0, -1: 0}
                    is_playing = False
                    status_text = "Đã làm mới ván đấu. Bấm [SPACE] để bắt đầu!"
                elif event.key == pygame.K_x:
                    curr_idx = strategy_list.index(kind[1])
                    kind[1] = strategy_list[(curr_idx + 1) % len(strategy_list)]
                elif event.key == pygame.K_o:                  
                    curr_idx = strategy_list.index(kind[-1])
                    kind[-1] = strategy_list[(curr_idx + 1) % len(strategy_list)]
                elif event.key == pygame.K_UP:                 
                    iter_idx = min(iter_idx + 1, len(ITER_STEPS) - 1)
                elif event.key == pygame.K_DOWN:               
                    iter_idx = max(iter_idx - 1, 0)
                # elif event.key == pygame.K_c:
                #     current_uct[1] = uct_variants[(uct_variants.index(current_uct[1]) + 1) % len(uct_variants)]
                # elif event.key == pygame.K_v:
                #     current_uct[-1] = uct_variants[(uct_variants.index(current_uct[-1]) + 1) % len(uct_variants)]
                elif event.key == pygame.K_ESCAPE:
                    scene = "menu"
                    is_playing = False

        # Xử lý logic lượt đi của AI
        if is_playing and not game.is_terminal():
            if current_time - last_move_time >= DELAY_SECONDS:
                current_p = game.current_player
                if game.move_count == 0:
                    move = random_first_move(game)              # nước đầu ván: ngẫu nhiên quanh tâm bàn
                elif kind[current_p].startswith("mcts"):
                    move = get_bot(kind[current_p], current_uct[current_p]).search(game, iterations=ITER_STEPS[iter_idx])
                else:
                    if MINIMAX_RANDOM_FIRST and moves_made[current_p] == 0:
                        move = random_first_move(game)
                    else:
                        move = bots["minimax"].search(game)
                moves_made[current_p] += 1

                if move is not None:
                    game = game.make_move(move)
                    last_move_time = time.time()
                    status_text = (f"Lượt vừa đi: {'X' if current_p == 1 else 'O'} "
                                   f"({kind[current_p].upper()}) chọn {move}")

                if game.is_terminal():
                    is_playing = False
                    winner = game.check_winner()
                    if winner == 0:
                        status_text = "TRẬN ĐẤU HÒA!"
                    else:
                        status_text = (f"KẾT THÚC: {'X' if winner == 1 else 'O'} "
                                       f"({kind[winner].upper()}) THẮNG!")
        if scene == "menu":
            draw_menu(screen, (font_title, font_status, font_help), pygame.mouse.get_pos())
            pygame.display.flip()
            continue
        screen.fill(COLOR_BG)
    
        title_surf = font_title.render(
            f"X: {fmt_name(kind[1])} ({current_uct[1]})  |  O: {fmt_name(kind[-1])} ({current_uct[-1]})",
            True, COLOR_TEXT,
        )
        status_surf = font_status.render(status_text, True, COLOR_LAST_MOVE)
        help_surf = font_help.render(
            f"MCTS: {ITER_STEPS[iter_idx]:,} lượt  |  [X] [O] đổi AI  |  [↑] [↓] đổi lượt  |  [R] làm mới",
            True, COLOR_HELP)
        screen.blit(title_surf, (WINDOW_WIDTH // 2 - title_surf.get_width() // 2, 15))
        screen.blit(status_surf, (WINDOW_WIDTH // 2 - status_surf.get_width() // 2, 50))
        screen.blit(help_surf, (WINDOW_WIDTH // 2 - help_surf.get_width() // 2, 78))

        # Vẽ bàn cờ
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                x = MARGIN + c * (CELL_SIZE + MARGIN)
                y = GRID_ORIGIN_Y + r * (CELL_SIZE + MARGIN)

                cell_rect = pygame.Rect(x, y, CELL_SIZE, CELL_SIZE)
                pygame.draw.rect(screen, COLOR_CELL, cell_rect, border_radius=4)

                if game.last_move == (r, c):
                    pygame.draw.rect(screen, COLOR_LAST_MOVE, cell_rect, width=3, border_radius=4)

                val = game.board[r][c]
                if val == 1:
                    txt = font_cell.render("X", True, COLOR_PLAYER1)
                    screen.blit(txt, txt.get_rect(center=cell_rect.center))
                elif val == -1:
                    txt = font_cell.render("O", True, COLOR_PLAYER2)
                    screen.blit(txt, txt.get_rect(center=cell_rect.center))

        pygame.display.flip()

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
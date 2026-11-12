import argparse
import random
import time

from games.tictactoe import TicTacToeGame
from core.minimax import MinimaxAlphaBeta
from core.mcts import MCTS

def make_ai(kind, depth, seed):
    if kind == "mcts":
        return MCTS(c_param=0.5, rollout='eval', eval_scale=3000, variation=0.8, seed=seed)
    return MinimaxAlphaBeta(max_depth=depth)

def random_first_move(game):
    #Ván trống: chọn ngẫu nhiên trong 3x3 quanh tâm bàn. Ván đã có quân: chọn ngẫu nhiên nước hợp lệ
    if game.move_count == 0:
        mid = game.size // 2
        return (mid + random.randint(-1, 1), mid + random.randint(-1, 1))
    return random.choice(game.get_legal_actions())

def play_game(kinds, bots, args, verbose):
    #kinds = {1: thuật toán của X, -1: thuật toán của O}. Trả về (người thắng, số nước, bàn cờ cuối)
    game = TicTacToeGame(size=10, win_chain=5)
    moves_made = {1: 0, -1: 0}
    step = 1
    while not game.is_terminal():
        p = game.current_player
        label = f"{'X' if p == 1 else 'O'} ({kinds[p].upper()})"
        time.sleep(args.delay)

        t0 = time.perf_counter()
        if not args.no_random and game.move_count == 0:
            move = random_first_move(game)                 # nước đầu ván: ngẫu nhiên quanh tâm bàn
        elif kinds[p] == "mcts":
            move = bots["mcts"].search(game, iterations=args.iters)
        elif not args.no_random and moves_made[p] == 0:
            move = random_first_move(game)                 # nước đầu của Minimax: ngẫu nhiên
        else:
            move = bots["minimax"].search(game)
        dt = time.perf_counter() - t0

        if move is None:
            print("Không còn nước đi hợp lệ!")
            break
        game = game.make_move(move)
        moves_made[p] += 1
        if verbose:
            print(f"Lượt {step:3d}: {label} chọn {move}  ({dt:.2f}s)")
            if args.board:
                print(game, end="\n\n")
        step += 1
    return game.check_winner(), step - 1, game


def main():
    ap = argparse.ArgumentParser(description="Cho hai AI (Minimax / MCTS) đấu nhau trên bàn 10x10.")
    ap.add_argument("--x", choices=["mcts", "minimax"], default="minimax", help="AI của quân X (đi trước)")
    ap.add_argument("--o", choices=["mcts", "minimax"], default="mcts", help="AI của quân O (đi sau)")
    ap.add_argument("--iters", type=int, default=30000, help="số lượt lặp của MCTS mỗi nước")
    ap.add_argument("--depth", type=int, default=2, help="độ sâu của Minimax")
    ap.add_argument("--games", type=int, default=1, help="số ván")
    ap.add_argument("--swap", action="store_true", help="đổi bên sau mỗi ván (công bằng hơn khi chơi nhiều ván)")
    ap.add_argument("--delay", type=float, default=0.3, help="giây dừng trước mỗi nước (đặt 0 để chạy nhanh)")
    ap.add_argument("--board", action="store_true", help="in bàn cờ sau mỗi nước")
    ap.add_argument("--verbose", action="store_true", help="in từng nước khi chơi nhiều ván")
    ap.add_argument("--no-random", action="store_true", help="tắt nước đầu ngẫu nhiên (ván sẽ lặp lại y hệt)")
    ap.add_argument("--seed", type=int, default=None, help="hạt giống ngẫu nhiên để tái lập kết quả")
    args = ap.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
    bots = {"mcts": make_ai("mcts", args.depth, args.seed), "minimax": make_ai("minimax", args.depth, args.seed)}
    verbose = args.games == 1 or args.verbose

    # Người chơi A dùng thuật toán của --x, người chơi B dùng thuật toán của --o
    kind_a, kind_b = args.x, args.o
    tally = {"A": 0, "B": 0, "hòa": 0}
    for g in range(args.games):
        a_is_x = not (args.swap and g % 2 == 1)
        kinds = {1: kind_a if a_is_x else kind_b, -1: kind_b if a_is_x else kind_a}
        print(f"\n===== VÁN {g + 1}/{args.games}: X = {kinds[1].upper()}  |  O = {kinds[-1].upper()} =====")

        winner, n_moves, game = play_game(kinds, bots, args, verbose)

        if winner == 0:
            tally["hòa"] += 1
            result = "HÒA"
        else:
            a_won = (winner == 1) == a_is_x
            tally["A" if a_won else "B"] += 1
            result = f"{'X' if winner == 1 else 'O'} ({kinds[winner].upper()}) THẮNG"
        print(game)
        print(f">>> {result} sau {n_moves} nước")

    if args.games > 1:
        print("\n==============================")
        print(f"TỔNG KẾT {args.games} ván:")
        print(f"  {kind_a.upper()} (người chơi A): {tally['A']} thắng")
        print(f"  {kind_b.upper()} (người chơi B): {tally['B']} thắng")
        print(f"  Hòa: {tally['hòa']}")
        print("==============================")


if __name__ == "__main__":
    main()
import math

WIN = 1_000_000

class MinimaxAlphaBeta:
    def __init__(self, max_depth=3, use_alpha_beta=True, heuristics=True, branch=12):
        self.max_depth = max_depth
        self.use_alpha_beta = use_alpha_beta
        self.heuristics = heuristics
        self.branch = branch
        self.nodes = 0
        self.last_value = 0

    def _moves(self, game, limit):
        if not self.heuristics:
            return game.legal_cells()
        forced = game.forced_moves()
        if forced:
            return forced
        p = game.current_player
        cells = game.legal_cells()
        cells.sort(key=lambda i: game.cell_score(i, p), reverse=True)
        return cells[:limit] if limit else cells

    def _leaf(self, game, depth, root):
        #Giá trị (góc nhìn người ở gốc) nếu là nút kết thúc / hết độ sâu, ngược lại None
        w = game.check_winner()
        if w is not None:
            if w == 0:
                return 0
            return (WIN + depth) if w == root else -(WIN + depth)
        if depth == 0:
            return root * game.score
        return None
    
    def search(self, game):
        self.nodes = 1
        root = game.current_player
        moves = self._moves(game, self.branch + 6 if self.branch else None)
        if not moves:
            return None
        best_move, best_score = moves[0], -math.inf
        alpha, beta = -math.inf, math.inf
        for idx in moves:
            score = self.min_value(game.play(idx), self.max_depth - 1, alpha, beta, root)
            if score > best_score:
                best_score, best_move = score, idx
            if self.use_alpha_beta:
                alpha = max(alpha, best_score)
        self.last_value = best_score
        return divmod(best_move, game.size)

    def max_value(self, game, depth, alpha, beta, root):
        self.nodes += 1
        leaf = self._leaf(game, depth, root)
        if leaf is not None:
            return leaf
        v = -math.inf
        for idx in self._moves(game, self.branch):
            v = max(v, self.min_value(game.play(idx), depth - 1, alpha, beta, root))
            if self.use_alpha_beta:
                if v >= beta:
                    return v
                alpha = max(alpha, v)
        return v

    def min_value(self, game, depth, alpha, beta, root):
        self.nodes += 1
        leaf = self._leaf(game, depth, root)
        if leaf is not None:
            return leaf
        v = math.inf
        for idx in self._moves(game, self.branch):
            v = min(v, self.max_value(game.play(idx), depth - 1, alpha, beta, root))
            if self.use_alpha_beta:
                if v <= alpha:
                    return v
                beta = min(beta, v)
        return v
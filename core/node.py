class Node:
    __slots__ = ("state", "parent", "move", "children", "visits", "wins",
                 "player_just_moved", "terminal", "untried")

    def __init__(self, state, parent = None, move = None):
        self.state = state                          # Trạng thái bàn cờ
        self.parent = parent                        # Nút cha
        self.move = move                            # Nước đi (chỉ số ô) dẫn từ cha tới nút này
        self.children = []                          # Các nút con đã mở rộng
        self.visits = 0                             # N_i: số lần thăm
        self.wins = 0.0                             # W_i: tổng phần thưởng (thắng 1, hòa 0.5, thua 0)
        self.player_just_moved = -state.current_player
        self.terminal = state.is_terminal()
        # Danh sách nước chưa mở rộng. Để None, chỉ tính khi nút thật sự được mở rộng).
        self.untried = None

    def is_fully_expanded(self):
        return self.untried is not None and len(self.untried) == 0
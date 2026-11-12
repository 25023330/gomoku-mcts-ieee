# Tic-Tac-Toe AI: Minimax + Alpha-Beta vs MCTS

Bài tập lớn môn Trí tuệ nhân tạo 2026–2027. Dự án cài đặt và so sánh hai thuật toán tìm kiếm cho trò chơi hai người
**Tic-Tac-Toe tổng quát (Gomoku 10×10, 5 quân thắng)**:

- **Minimax + cắt tỉa Alpha-Beta**
- **Monte Carlo Tree Search (MCTS)** với công thức UCT, có nhiều biến thể UCT và nhiều chính sách mô phỏng (rollout)

Kèm giao diện **pygame** để xem hai AI đấu nhau, đổi thuật toán và số lượt lặp ngay trong lúc chạy.

## Tính năng

- Bàn cờ `size × size`, `win_chain` quân liên tiếp thì thắng (mặc định 10×10, 5 quân; cũng chạy được 3×3, 3 quân).
- Minimax / Alpha-Beta có đếm số nút duyệt, bật/tắt được cắt tỉa để so sánh.
- MCTS với 3 công thức khám phá (`std`, `no_log`, `no_sqrt`), 3 kiểu rollout (`random`, `heuristic`, `eval`),
  chọn nước cuối theo `visits` hoặc `win_rate`, xuất bảng W, N, W/N tại nút gốc.
- Giao diện đấu cờ: đổi AI của từng bên và số lượt lặp bằng phím, nước đầu ván ngẫu nhiên nên mỗi ván một khác.

## Cấu trúc thư mục

```
gomoku-mcts-ieee/
├── games/
│   ├── tictactoe.py        # Luật chơi + trạng thái bàn cờ (TicTacToeGame)
│   └── gomoku_10x10.py     # (chưa làm) Gomoku có luật chặn 2 đầu
├── core/
│   ├── minimax.py          # Minimax + Alpha-Beta (MinimaxAlphaBeta)
│   ├── mcts.py             # MCTS (MCTS)
│   ├── node.py             # Nút của cây MCTS
│   └── rollout.py          # Các chính sách mô phỏng: random / heuristic / eval
├── variants/               # (chưa làm) các biến thể quan sát một phần
├── tests/                  # Kiểm thử (python -m unittest)
├── data/                   # Kết quả benchmark (benchmark_result.csv, charts/)
├── gui_app.py              # Giao diện pygame
├── main_demo.py            # Demo dòng lệnh (Minimax vs MCTS)
└── benchmark.py            # (chưa làm) Chạy thực nghiệm hàng loạt
```

## Cài đặt và chạy

Yêu cầu Python 3.9 trở lên (đã chạy thử với Python 3.12). Chỉ giao diện cần thư viện ngoài:

```bash
pip install pygame
```

Chạy từ **thư mục gốc của repo**:

```bash
python gui_app.py        # giao diện đồ họa
python main_demo.py      # demo dòng lệnh
python -m unittest discover -s tests -v    # chạy kiểm thử
```

> Giao diện dùng font Segoe UI (có sẵn trên Windows). Máy khác sẽ tự dùng font mặc định.

## Điều khiển giao diện

| Phím | Tác dụng |
|---|---|
| **SPACE** | Bắt đầu / tạm dừng |
| **R** | Làm mới ván |
| **X** | Đổi AI của quân X (đỏ, đi trước): MCTS ↔ Minimax |
| **O** | Đổi AI của quân O (xanh, đi sau): MCTS ↔ Minimax |
| **↑ / ↓** | Tăng / giảm số lượt lặp MCTS (1.000 → 50.000) |

Tiêu đề cửa sổ luôn hiện `X = ... | O = ...`. Mặc định: X là Minimax (độ sâu 2), O là MCTS, 30.000 lượt.
Nước đầu tiên của ván và nước đầu tiên của Minimax được chọn ngẫu nhiên để các ván không giống hệt nhau
(cả hai thuật toán tự thân đều không có yếu tố ngẫu nhiên).

## Cách hoạt động

### Trạng thái bàn cờ (`games/tictactoe.py`)

Để tìm kiếm nhanh, trạng thái lưu sẵn và cập nhật tăng dần (khoảng 20 phép tính mỗi nước):

- **Cửa sổ**: mọi đoạn thẳng gồm `win_chain` ô (ngang, dọc, hai chéo). Bàn 10×10, 5 quân có 192 cửa sổ.
  Với mỗi cửa sổ lưu số quân X và số quân O. Cửa sổ đủ `k` quân cùng màu thì người đó thắng.
- **Điểm lượng giá tĩnh** `score` (góc nhìn X): tổng giá trị các cửa sổ chỉ chứa quân một bên
  (1, 10, 100, 1000, ... theo số quân).
- **Ô ứng viên**: chỉ xét các ô trống trong bán kính 2 quanh quân đã đánh (`radius=2`).
  Đặt `radius=None` để không cắt tỉa (dùng cho 3×3).
- **Chiến thuật cục bộ** (`forced_moves`): theo thứ tự ưu tiên là thắng ngay, chặn nước thắng ngay của đối thủ,
  tạo "đòn đôi" (hai nước thắng khác nhau, thắng chắc sau 2 nước), hóa giải đòn đôi của đối thủ.

### Minimax + Alpha-Beta (`core/minimax.py`)

Giá trị luôn tính theo góc nhìn của người đang đi ở gốc. Thắng sớm được ưu tiên, thua muộn được ưu tiên.

| Tham số | Ý nghĩa |
|---|---|
| `max_depth` | Độ sâu tối đa (mặc định 3) |
| `use_alpha_beta` | `False` để chạy Minimax thuần, so số nút trong báo cáo |
| `heuristics` | `True`: sắp xếp nước theo điểm sơ bộ, chỉ giữ `branch` nước tốt nhất, đi thẳng nước bắt buộc. `False`: bản "sách giáo khoa" xét mọi nước |
| `branch` | Số nước tối đa mỗi nút khi `heuristics=True` (mặc định 12) |

Sau mỗi lần `search`: `nodes` là số nút đã duyệt, `last_value` là giá trị nước chọn.

### MCTS (`core/mcts.py`)

Bốn bước chuẩn: Selection (UCT), Expansion, Simulation, Backpropagation. Phần thưởng: thắng 1, hòa 0,5, thua 0.

| Tham số | Ý nghĩa |
|---|---|
| `c_param` | Hằng số khám phá `c` (mặc định 1,41) |
| `mode` | `'std'`: `X + c·√(ln N / n)`, `'no_log'`: `X + c·√(N / n)`, `'no_sqrt'`: `X + c·ln N / n` |
| `rollout` | `'random'`, `'heuristic'`, hoặc `'eval'` (xem bên dưới) |
| `branch` | Số nước tối đa xét mỗi nút, lấy theo điểm sơ bộ cao nhất (mặc định 12) |
| `tactics` | Bật chiến thuật thắng ngay / chặn / đòn đôi ở mỗi nút |
| `final_move` | `'visits'` (nút con thăm nhiều nhất) hoặc `'win_rate'` (W/N cao nhất) |
| `variation`, `variation_plies` | Ở `variation_plies` nước đầu ván, chọn ngẫu nhiên giữa các nước có số lượt thăm ≥ `variation` × nước nhiều nhất. `1.0` = tắt |
| `seed` | Cố định hạt giống để tái lập kết quả |

Các chính sách mô phỏng (`core/rollout.py`):

- **`random`**: chơi ngẫu nhiên trong các ô ứng viên tới khi hết ván.
- **`heuristic`**: thắng ngay nếu được, chặn nếu đối thủ sắp thắng, còn lại bốc ngẫu nhiên vài ô và chọn ô điểm cao nhất; chơi tới khi hết ván.
- **`eval`**: **không mô phỏng**, chấm điểm thế cờ bằng `score` qua hàm sigmoid. Rất nhanh nên cây sâu hơn nhiều.
  Đây là cải tiến thuộc bước Simulation, giá trị lá đến từ hàm lượng giá thay vì mô phỏng, cần ghi rõ khi báo cáo.

Sau `search`, các thuộc tính `nodes_created`, `max_depth`, `elapsed` cho biết số nút, độ sâu cây và thời gian.
`root_stats()` trả về bảng W, N, W/N của các nước con tại nút gốc.

### Ví dụ dùng trong code

```python
from games.tictactoe import TicTacToeGame
from core.minimax import MinimaxAlphaBeta
from core.mcts import MCTS

game = TicTacToeGame(size=10, win_chain=5)
mcts = MCTS(c_param=0.5, rollout='eval', eval_scale=3000)
minimax = MinimaxAlphaBeta(max_depth=2)

game = game.make_move((5, 5))                 # nước đi là (hàng, cột)
move = mcts.search(game, iterations=5000)     # MCTS chọn nước
print(move, mcts.root_stats()[:3])
game = game.make_move(move)

# Tic-Tac-Toe 3x3 cho phần Minimax vs Alpha-Beta (cây đầy đủ, không cắt tỉa ô)
g3 = TicTacToeGame(3, 3, radius=None)
plain = MinimaxAlphaBeta(9, use_alpha_beta=False, heuristics=False)
ab = MinimaxAlphaBeta(9, use_alpha_beta=True, heuristics=False)
plain.search(g3); ab.search(g3)
print(plain.nodes, ab.nodes)                  # 549946 và 20866
```
# Gomoku / Tic-Tac-Toe AI: Minimax + Alpha-Beta vs MCTS

Bài tập lớn môn Trí tuệ nhân tạo 2026–2027. Dự án cài đặt và so sánh hai thuật toán tìm kiếm cho trò chơi hai người
**Tic-Tac-Toe tổng quát (Gomoku 10×10, 5 quân thắng)**:

- **Minimax + cắt tỉa Alpha-Beta**
- **Monte Carlo Tree Search (MCTS)** với công thức UCT, có nhiều biến thể UCT và nhiều chính sách mô phỏng (rollout)

Kèm giao diện **pygame** để xem các AI đấu nhau, bộ **benchmark tự động** và script vẽ biểu đồ.

## Tính năng

- Bàn cờ `size × size`, `win_chain` quân liên tiếp thì thắng (mặc định 10×10, 5 quân; cũng chạy được 3×3, 3 quân).
- Minimax / Alpha-Beta có đếm số nút duyệt, bật/tắt được cắt tỉa để so sánh.
- MCTS với 3 công thức khám phá (`std`, `no_log`, `no_sqrt`), 3 kiểu rollout (`random`, `heuristic`, `eval`),
  chọn nước cuối theo `visits` hoặc `win_rate`, xuất bảng W, N, W/N tại nút gốc.
- Giao diện đấu cờ: màn hình chọn 1 trong 4 kiểu chơi (Basic, Cấm ô ngẫu nhiên, Chỉ nhớ N nước, Ẩn N nước),
  đổi AI của từng bên và số lượt lặp bằng chuột hoặc phím, nước đầu ván ngẫu nhiên nên mỗi ván một khác.
- Biến thể trò chơi: ô cấm ngẫu nhiên mỗi ván, và hai biến thể thiếu thông tin (AI quên / không thấy một số nước).
- Demo dòng lệnh chơi nhiều ván, đổi bên, in thống kê.
- Benchmark vòng tròn giữa 4 AI, ghi log từng ván và từng nước ra CSV, vẽ biểu đồ 300 DPI.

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
├── variants/
│   └── modes.py            # 4 kiểu chơi: basic / blocked / memory / hidden (lớp Match)
├── tests/                  # Kiểm thử (python -m unittest)
├── data/
│   ├── match_results.csv   # Kết quả từng ván của benchmark
│   ├── move_metrics.csv    # Thời gian và độ sâu cây của từng nước
│   └── chart_*.png         # 3 biểu đồ do plot_results.py sinh ra
├── gui_app.py              # Giao diện pygame
├── main_demo.py            # Demo dòng lệnh (chơi 1 hoặc nhiều ván)
├── benchmark.py            # Chạy thực nghiệm hàng loạt, ghi CSV
└── plot_results.py         # Đọc CSV, vẽ biểu đồ và in bảng tổng hợp
```

## Cài đặt và chạy

Yêu cầu Python 3.9 trở lên (đã chạy thử với Python 3.11 và 3.12). Thư viện ngoài:

```bash
pip install pygame               # giao diện
pip install pandas matplotlib    # vẽ biểu đồ (plot_results.py)
```

Chạy từ **thư mục gốc của repo**:

```bash
python gui_app.py                          # giao diện đồ họa
python main_demo.py                        # demo dòng lệnh
python benchmark.py                        # chạy benchmark (xem bên dưới)
python plot_results.py                     # vẽ biểu đồ từ data/*.csv
python -m unittest discover -s tests -v    # chạy kiểm thử
```

> Giao diện ưu tiên font Segoe UI (có sẵn trên Windows), nếu không có sẽ tự chọn Arial / DejaVu Sans.

## Bốn loại AI

| Tên | Thuật toán |
|---|---|
| `minimax` | Minimax + Alpha-Beta, độ sâu mặc định 2 trong GUI, demo và benchmark |
| `mcts_random` | MCTS, rollout ngẫu nhiên |
| `mcts_heuristic` | MCTS, rollout có heuristic (thắng ngay, chặn, ưu tiên ô nối quân) |
| `mcts_eval` | MCTS, không mô phỏng mà chấm điểm lá bằng hàm lượng giá tĩnh |

Cả ba biến thể MCTS dùng `c_param=0.5` và `variation=0.8`.

## Giao diện

Luồng màn hình: **Trang chủ (4 kiểu chơi)** → **Chọn công thức UCT** → **Ván đấu**. Mọi nút đều bấm được bằng chuột.
AI tính ở luồng riêng nên cửa sổ không bị treo khi MCTS chạy nhiều lượt lặp; cửa sổ kéo giãn được và bàn cờ tự co theo.

| Phím | Tác dụng |
|---|---|
| **1 → 4** (trang chủ), **1 → 5** (chọn UCT) | Chọn kiểu chơi / công thức UCT |
| **SPACE** | Bắt đầu / tạm dừng |
| **R** | Ván mới (ô cấm được random lại) |
| **X** | Đổi AI của quân X (đỏ, đi trước), xoay vòng qua 4 loại AI |
| **O** | Đổi AI của quân O (xanh, đi sau), xoay vòng qua 4 loại AI |
| **↑ / ↓** | Tăng / giảm số lượt lặp MCTS (100 → 5.000) |
| **[ / ]** | Giảm / tăng thông số của kiểu chơi (số ô cấm, số nước nhớ, số nước ẩn), sẽ mở ván mới |
| **ESC** | Về màn hình trước |

### Bốn kiểu chơi

| Kiểu chơi | Luật | Thông số (mặc định) |
|---|---|---|
| `basic` | Luật gốc, thông tin đầy đủ | không có |
| `blocked` | Mỗi ván có N ô bị cấm ngẫu nhiên, không ai được đánh vào. Cả hai AI đều biết ô cấm. Vùng 3×3 quanh tâm luôn trống để nước mở đầu không bị cản | số ô cấm 1–16 (**6**) |
| `memory` | AI chỉ nhớ N nước gần nhất (cả hai bên). Quân cũ vẫn nằm trên bàn nhưng AI không còn thấy. Đi vào ô đó thì bị báo "ô đã bị chiếm" và **mất lượt**, từ đó AI biết ô ấy có quân | số nước nhớ 2–20 (**8**) |
| `hidden` | AI không thấy N nước gần nhất của đối thủ, đi trúng ô đó cũng mất lượt | số nước ẩn 1–6 (**1**) |

Vì sao mặc định 6 ô cấm: trên bàn 10×10 có 192 cửa sổ 5 ô, mỗi ô cấm làm hỏng trung bình khoảng 8 cửa sổ. 6 ô cấm
còn khoảng 144 cửa sổ (mất khoảng 25%) nên ván đủ khác basic mà vẫn chơi bình thường. 8 ô mất khoảng 32%, 12 ô mất khoảng 44%.

Trong code, `variants/modes.py` có lớp `Match`: giữ ván thật, AI chỉ nhận `match.view(player)` (một `TicTacToeGame` chỉ chứa phần AI được biết)
nên Minimax và MCTS dùng lại nguyên. Ô cấm được truyền cho engine qua `TicTacToeGame(..., blocked={...})`: các cửa sổ chứa ô cấm bị loại,
ô cấm không bao giờ là nước hợp lệ, và bàn đầy được tính là hòa khi hết ô chơi được.

Nước đầu tiên của ván và nước đầu tiên của Minimax được chọn ngẫu nhiên để các ván không giống hệt nhau
(cả hai thuật toán tự thân đều không có yếu tố ngẫu nhiên).

## Demo dòng lệnh

```bash
python main_demo.py                                           # X = minimax, O = mcts_heuristic
python main_demo.py --x mcts_eval --o minimax --iters 10000
python main_demo.py --games 10 --swap --delay 0               # 10 ván, đổi bên mỗi ván, in thống kê
python main_demo.py --board                                   # in bàn cờ sau mỗi nước
```

| Tham số | Ý nghĩa |
|---|---|
| `--x`, `--o` | AI của X và O: `minimax`, `mcts_random`, `mcts_heuristic`, `mcts_eval` |
| `--iters` | Số lượt lặp MCTS mỗi nước (mặc định 30.000) |
| `--depth` | Độ sâu Minimax (mặc định 2) |
| `--games`, `--swap` | Số ván; `--swap` đổi bên sau mỗi ván |
| `--delay` | Giây dừng trước mỗi nước (đặt 0 để chạy nhanh) |
| `--board`, `--verbose` | In bàn cờ sau mỗi nước; in từng nước khi chơi nhiều ván |
| `--no-random` | Tắt nước đầu ngẫu nhiên (ván sẽ lặp lại y hệt) |
| `--seed` | Cố định hạt giống để tái lập kết quả |

## Benchmark và biểu đồ

`benchmark.py` cho 4 AI đấu vòng tròn (6 cặp). Mỗi cặp, ở mỗi mức số lượt lặp, mỗi bên lần lượt cầm quân đi trước
`--games` ván, nên số ván = 6 cặp × số mức lượt lặp × `--games` × 2. Nước đầu của ván và nước đầu của Minimax là ngẫu nhiên.

```bash
python benchmark.py --quick                                 # chạy thử nhanh để kiểm tra lỗi
python benchmark.py                                         # mặc định: --iters 100 300 500 1000, --games 10, --depth 2 (480 ván)
python benchmark.py --iters 500 2000 --games 5 --depth 3    # tuỳ chỉnh
python plot_results.py                                      # vẽ 3 biểu đồ vào data/ và in bảng tổng hợp
```

Kết quả ghi vào:

- `data/match_results.csv`: `match_id, agent_x, agent_o, iterations, winner, total_moves, match_time_sec`
  (`winner`: 1 = X thắng, -1 = O thắng, 0 = hòa)
- `data/move_metrics.csv`: `match_id, move_number, agent_name, iterations, time_ms, tree_depth`
  (bỏ qua các nước đầu ngẫu nhiên)

### Kết quả hiện có (480 ván, 100–1000 lượt lặp, Minimax độ sâu 2)

Tỷ lệ điểm (thắng = 1, hòa = 0,5), cùng cách tính với `plot_results.py`:

| Lượt lặp | mcts_random | mcts_heuristic | mcts_eval | minimax |
|---|---|---|---|---|
| 100 | 32,5 | 50,0 | 50,8 | 66,7 |
| 300 | 34,2 | 48,3 | 56,7 | 60,8 |
| 500 | 45,8 | 53,3 | 53,3 | 47,5 |
| 1000 | 55,8 | 60,0 | 42,5 | 41,7 |
| **Trung bình** | 42,1 | 52,9 | 50,8 | 54,2 |

Kết quả đối đầu từng cặp (gộp mọi mức lượt lặp và cả hai bên, mỗi cặp 80 ván):

| Cặp | Thắng – hòa – thua |
|---|---|
| mcts_random vs mcts_heuristic | 23 – 22 – 35 |
| mcts_random vs mcts_eval | 28 – 17 – 35 |
| mcts_random vs minimax | 17 – 27 – 36 |
| mcts_heuristic vs mcts_eval | 35 – 19 – 26 |
| mcts_heuristic vs minimax | 18 – 37 – 25 |
| mcts_eval vs minimax | 31 – 24 – 25 |

Chi phí mỗi nước (trung bình):

| Lượt lặp | mcts_random | mcts_heuristic | mcts_eval |
|---|---|---|---|
| 100 | 18,1 ms · sâu 3,0 | 25,8 ms · sâu 2,7 | 4,3 ms · sâu 2,6 |
| 300 | 69,8 ms · sâu 4,2 | 87,0 ms · sâu 3,8 | 15,9 ms · sâu 3,4 |
| 500 | 111,5 ms · sâu 4,4 | 138,9 ms · sâu 4,1 | 24,1 ms · sâu 4,0 |
| 1000 | 175,1 ms · sâu 5,1 | 335,3 ms · sâu 4,5 | 47,9 ms · sâu 4,3 |

Minimax độ sâu 2 mất trung bình khoảng 2,1 ms mỗi nước.

![Win rate](data/chart_win_rate.png)
![Độ sâu cây](data/chart_tree_depth.png)
![Thời gian mỗi nước](data/chart_time_per_move.png)

Nhận xét ngắn:

- `mcts_random` yếu nhất ở số lượt lặp thấp (32,5% ở 100 lượt) và tăng rõ khi có nhiều lượt lặp hơn (55,8% ở 1000 lượt).
- `mcts_eval` nhanh nhất trong ba biến thể MCTS (nhanh hơn khoảng 4–7 lần ở cùng số lượt lặp), nên cùng thời gian chạy sẽ cho nhiều lượt lặp hơn.
- Quân X thắng 215 ván, O thắng 119 ván, hòa 146 ván: đi trước có lợi thế rất lớn, nên cần đổi bên khi so sánh.
- Mỗi ô trong bảng tỷ lệ điểm chỉ dựa trên khoảng 60 ván, sai số khoảng ±6–7 điểm phần trăm. Khác biệt nhỏ giữa các AI
  chưa đủ để kết luận chắc chắn. Mức 100–1000 lượt lặp cũng thấp hơn nhiều so với 10.000–30.000 lượt dùng trong giao diện.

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
`root_stats()` trả về bảng W, N, W/N của các nước con tại nút gốc (rỗng nếu chỉ có một nước, ví dụ nước đầu ván hoặc nước bắt buộc).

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
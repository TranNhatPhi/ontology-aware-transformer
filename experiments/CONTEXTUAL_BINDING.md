# PA-OAT 5.2.6 · Tách yếu tố học thuộc, tổng hợp sau ngữ cảnh và vực sâu suy luận

**Kết quả chính** — Thử nghiệm tách từng yếu tố trên 16 bộ ba `within` cho thấy thất bại `0/186` trên tập học của [5.2.5](ROLE_PRESERVING.md) chủ yếu đến từ ngân sách tối ưu quá ngắn (140 bước kèm `dropout=0,1` chỉ khớp được **3/144** ngay trên 16 bộ ba cố định ở `lr=0,001`), không phải do loss ghép cặp. Đưa bước tổng hợp ký hiệu `bound` ra **sau** mỗi khối Transformer (`binding="post"`, giữ nguyên `135.313` tham số và trọng số khởi tạo) tăng nhất quán khả năng khớp 16 bộ ba (+15 đến +24/144) và tổng hợp trên các ontology lạ cùng độ sâu 3–4 (`val` chưa chọn lọc ở epoch 80 tăng từ 79 lên **96/387**, `dev` chưa từng tham gia chọn checkpoint tăng trung bình từ 31,53% lên **36,13%** Macro-F1). Tuy nhiên, trên tập sâu độ sâu 5–7 (`challenge32`), cả `pre` lẫn `post` đều sụt mạnh xuống **0–4/96** và chẩn đoán định vị tiên đề bị đổi không vượt trội ổn định so với mô hình chưa huấn luyện (`init`). Giữ mặc định `binding="pre"` và chưa có bằng chứng tổng quát hóa suy luận sâu sang độ sâu 5–7.

[Thiết kế trước đó](ROLE_PRESERVING.md) · [Tách yếu tố 16 bộ ba](../runs/phase526/factors/summary.json) · [Định vị 16 bộ ba](../runs/phase526/localization.json) · [So sánh toàn tập 36 checkpoint](../runs/phase526/full_evidence/comparison.json)

## 1. Câu hỏi và thiết kế có kiểm soát

Mục 6 của [5.2.5](ROLE_PRESERVING.md) đặt ba câu hỏi kế tiếp khi giữ nguyên dữ liệu và cấu hình mặc định:

1. Trên đúng 16 bộ ba `within` cân bằng theo 4 hướng chuyển nhãn, yếu tố nào (loss `ce` / `weighted_ce` / `paired`, `dropout=0,1`, hay ngân sách bước) chi phối khả năng khớp?
2. Trong [mô hình](../paoat/model.py) với `symbols="bound"`, mọi ký hiệu cùng loại (`E`, `i`, `r`) dùng chung một embedding token ban đầu. Do đó trước `Block_0`, mọi lần xuất hiện của một cá thể ở cùng vị trí cục bộ có biểu diễn giống hệt nhau; phép cộng `peers` ở tầng 0 (`binding="pre"`) hoàn toàn bất biến trước các phép hoán đổi `within`, khiến mô hình 2 lớp chỉ còn **một** bước truyền thông tin chung ký hiệu đã có ngữ cảnh (giữa `Block_0` và `Block_1`) và không có bước truyền nào sau `Block_1` trước `query_pool`. Nếu chuyển bước `peers` ra **sau** từng khối Transformer (`binding="post"`), giữ nguyên `135.313` tham số và trọng số khởi tạo, mỗi lớp đều cho phép token nhận ngữ cảnh tiên đề và bias cấu trúc trước khi tổng hợp các lần xuất hiện cùng ký hiệu.
3. Khi kiểm tra bằng nhãn bằng chứng HermiT và chỉ số hai tiên đề bị hoán đổi, mô hình đã khớp có thực sự định vị tiên đề nhân quả hơn mức khởi tạo ngẫu nhiên (`init`) hay không?

**Kiểm chứng tính bất biến và đối xứng** — [test_contextual_binding.py](../tests/test_contextual_binding.py) xác nhận `binding="post"` giữ nguyên số tham số (`135.313`), trùng khớp hoàn toàn `state_dict` khởi tạo theo seed với `pre`, bất biến với đổi tên ký hiệu, đảo thứ tự tiên đề (`order="set"`), padding, tương thích ngược checkpoint cũ (mặc định đọc `"pre"` khi thiếu khóa `"binding"`), và phá vỡ đối xứng hoán đổi `within` ngay tại bước tổng hợp tầng 0 (trong khi `pre` cho sai khác `< 1e-6`). Không sửa `data/generated/smoke.jsonl` (SHA-256 giữ nguyên `cce50c185d18394993ed7c1d54d154954e3063a6c712455707d6102d96139477`) cũng như dữ liệu 5.2.5.

## 2. Tách từng yếu tố trên 16 bộ ba `within`

Dùng đúng 16 bộ ba `within` từ 16 ontology học độc lập của 5.2.5 (4 bộ cho mỗi hướng `E→U`, `C→U`, `U→E`, `U→C`), kiểm tra khớp hoàn toàn với `runs/phase525/capacity/summary.json`. Mọi cấu hình dùng cùng khởi tạo theo seed 42, 43, 44, batch đầy đủ 16 bộ ba (48 đầu vào), AdamW `lr=0,001`, `weight_decay=0`, giảm cosine từ bước 250 xuống `1e-5`, tối đa 500 bước, đánh giá ở chế độ `eval()` mỗi 10 bước và dừng sớm nếu đạt trọn vẹn `48/48` hai lần liên tiếp. Mỗi cặp cấu hình liền kề chỉ đổi đúng một yếu tố.

Bảng ghi tổng số bộ ba đúng trên ba seed (`/48` mỗi readout, `/144` cộng cả ba readout) tại bước cuối (500 hoặc dừng sớm 16/16), cùng tổng tại bước 140 (bằng số bước huấn luyện chính của 5.2.5) và phân tách theo 4 hướng chuyển nhãn (`/36` mỗi hướng):

| Cấu hình | Loss | Dropout | Binding | `class` /48 | `interaction` /48 | `cross` /48 | Tổng /144 | Bước 140 /144 | E→U /36 | C→U /36 | U→E /36 | U→C /36 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ce_pre` | CE | 0,0 | pre | 27 `[9,9,9]` | 37 `[12,11,14]` | 38 `[15,10,13]` | **102** | 13 | 30 | 26 | 24 | 22 |
| `wce_pre` | Weighted CE | 0,0 | pre | 24 `[11,1,12]` | 36 `[12,9,15]` | 34 `[13,10,11]` | **94** | 9 | 22 | 20 | 25 | 27 |
| `paired_pre` | Paired | 0,0 | pre | 27 `[10,3,14]` | 43 `[14,14,15]` | 38 `[12,13,13]` | **108** | 24 | 24 | 24 | 30 | 30 |
| `ce_drop_pre` | CE | 0,1 | pre | 18 `[7,5,6]` | 24 `[9,8,7]` | 26 `[10,7,9]` | **68** | 3 | 19 | 20 | 18 | 11 |
| `paired_drop_pre` | Paired | 0,1 | pre | 23 `[8,6,9]` | 31 `[12,8,11]` | 21 `[9,3,9]` | **75** | 3 | 20 | 17 | 18 | 20 |
| `ce_post` | CE | 0,0 | post | 40 `[16,12,12]` | 42 `[13,15,14]` | 44 `[15,13,16]` | **126** | 16 | 32 | 30 | 34 | 30 |
| `paired_post` | Paired | 0,0 | post | 38 `[12,13,13]` | 42 `[13,13,16]` | 43 `[13,14,16]` | **123** | 16 | 29 | 26 | 34 | 34 |
| `paired_drop_post` | Paired | 0,1 | post | 27 `[10,7,10]` | 30 `[10,8,12]` | 33 `[10,10,13]` | **90** | 3 | 21 | 21 | 25 | 23 |

Các phát hiện chính từ bảng tách yếu tố ([role_factors.py](role_factors.py)):

- **Tái lập chính xác**: `ce_pre` khớp từng seed với bảng học thuộc 5.2.5 (`9,9,9`; `12,11,14`; `15,10,13`).
- **Ngân sách 140 bước + `dropout=0,1` là nút thắt tối ưu trực tiếp**: Ở bước 140 kèm `dropout=0,1`, cả ba cấu hình `ce_drop_pre`, `paired_drop_pre` và `paired_drop_post` đều chỉ khớp **3/144** ngay trên 16 bộ ba cố định (dù `lr=0,001` đã gấp đôi 5.2.5). Điều này giải thích vì sao 5.2.5 dừng ở CE `1,095` và `0/186` bộ ba học sau 140 bước tại `lr=0,0005`.
- **Tác dụng của loss theo hướng chuyển nhãn**: Riêng trọng số lớp (`wce_pre`, trọng số `[4/3, 4/3, 2/3]` vì `unknown` chiếm 24/48) làm giảm tổng từ 102 xuống 94 và gây lỗi cả ở O và C (do giảm phạt `unknown`, dịch độ chính xác từ `E/C→U` sang `U→E/C`). Thêm hai số hạng `rank + JS` (`paired_pre`) kéo tổng vượt lại `ce_pre` lên **108/144** (riêng `interaction` đạt 12/12 ở cả `U→E` và `U→C`, đồng thời đẩy bước 140 lên 24/144 khi không có dropout).
- **Tác dụng của `dropout=0,1`**: Giảm đồng nhất **33–34/144** bộ ba ở mọi chế độ (`ce_pre` 102→68, `paired_pre` 108→75, `paired_post` 123→90).
- **Tác dụng của `binding="post"`**: Với cùng số tham số và trọng số khởi tạo, `post` tăng đều ở cả ba chế độ: `ce` **102 → 126 (+24)** (riêng `class` tăng từ 27 lên 40 và cân bằng 10/12 ở cả bốn hướng), `paired` **108 → 123 (+15)**, `paired+drop` **75 → 90 (+15)**. Cả **4/4** lượt đạt tuyệt đối bền vững **16/16** trong toàn bộ 72 lượt đều thuộc `binding="post"` (`ce_post/class-42` bước 480, `ce_post/cross-44` bước 470, `paired_post/interaction-44` bước 420, `paired_post/cross-44` bước 470), so với `0/45` ở `binding="pre"`.

## 3. Chẩn đoán định vị tiên đề bị đổi và bằng chứng HermiT

[diagnose_role_localization.py](diagnose_role_localization.py) chạy HermiT xóa đơn từng tiên đề để xác định tập tiên đề thiết yếu (chỉ tính trên nhánh có chứng minh: `O` cho `E/C→U` và `F` cho `U→E/C`), sau đó đối chiếu trọng số attention và độ dịch chuyển biểu diễn `h` trước lớp phân loại của cả 72 mô hình trên 16 bộ ba học (`fit16`) với đối chứng **mô hình chưa huấn luyện (`init`)** cùng seed.

- **Kiểm toán HermiT**: Trên `fit16`, 16/16 bộ ba khớp dạng tiên đề giữa F và C; cả 8/8 ca `E/C→U` có F chạm tiên đề thiết yếu trong O và 0/8 ca có C chạm tiên đề thiết yếu; cả 8/8 ca `U→E/C` có F tạo ra tiên đề thiết yếu trong F. Trên `challenge32`, 30/32 khớp dạng, 23/23 ca `E/C→U` chạm thiết yếu ở F so với 0/23 ở C, và 9/9 ca `U→E/C` tạo thiết yếu ở F.
- **Tác dụng của đối chứng `init` trên `fit16` (`/48` bộ ba khớp dạng)**:
  - `rep_win` (`||h(F)-h(O)||₂ > ||h(C)-h(O)||₂`): tăng mạnh rõ rệt sau huấn luyện, đặc biệt ở `cross` từ **12/48** (`init`) lên **39–40/48** (`paired_post/cross`, `ce_post/cross`) và `interaction` từ **18–20/48** lên **34–40/48**.
  - `cross_win` (trọng số cross-attention trên hai tiên đề của F lớn hơn hai tiên đề của C khi đọc O): ngay từ `init`, cấu trúc đồ thị đã cho `43/48` (`pre`) và `44/48` (`post`); sau 500 bước học thuộc thậm chí giảm còn `30–38/48`.
  - `ess_fact_win` (so sánh trung bình self-attention trên dữ kiện thiết yếu vs dữ kiện thừa trong cùng loại dữ kiện): chỉ đạt `2–4/48` ở `init` và `2–20/48` sau huấn luyện (trung bình thấp hơn 50%).

Kết quả này cho thấy **một mình trọng số attention cao trên tiên đề bị đổi không đủ làm bằng chứng định vị nhân quả** nếu thiếu mốc `init`: nhiều dấu hiệu định vị bề mặt ở `cross` đến sẵn từ khoảng cách đồ thị trước khi học, trong khi mô hình học thuộc chủ yếu tách `F` khỏi `C` ở không gian biểu diễn `h` sau encoder.

## 4. Thí nghiệm toàn tập `within` với ngân sách tối ưu đủ lớn (5.2.6b)

Dựa trên kết quả mục 2, [train_binding.py](train_binding.py) và [compare_binding.py](compare_binding.py) so sánh trực tiếp `binding="pre"` với `binding="post"` trên đúng phân hoạch `within` của 5.2.5 (`103` nguồn / `186` bộ ba học từ 38 ontology; `23` nguồn / `43` bộ ba kiểm định nội bộ từ 8 ontology; `32` bộ ba chẩn đoán `deep-dev` từ 12 ontology), chỉ khác đúng hai yếu tố `binding ∈ {pre, post}` × `dropout ∈ {0,0; 0,1}` × 3 readout × 3 seed (`36` checkpoint). Giữ nguyên loss `paired` của 5.2.5, tăng ngân sách lên **80 epoch (560 bước)**, AdamW `lr=0,001`, `weight_decay=0`, giảm cosine từ epoch 40 xuống `1e-5`. Chọn checkpoint chỉ bằng `val` nội bộ (`43` bộ ba `within`, ưu tiên số bộ ba đúng, hòa xét CE thấp hơn rồi epoch sớm hơn); không dùng `dev`, `deep-dev` hay `pairs`.

### 4.1. Tổng hợp kết quả giữ lại (cộng 3 seed)

| Cấu hình | Readout | `val` ep80 /129 | `val` best /129 | `fit` best /558 | F1 `dev` | F1 `deep-dev` | `pairs` | Đúng O /96 | Đổi F | Đổi C | Đúng bộ ba `challenge32` /96 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pre_drop0` | `class` | 21 | 29 | 113 | 36,70% | 19,15% | 0,0% | 28 | 3 | 1 | **0** |
| `pre_drop0` | `interaction` | 28 | 36 | 161 | 25,58% | 25,34% | 0,0% | 30 | 22 | 10 | **2** |
| `pre_drop0` | `cross` | 30 | 34 | 155 | 32,30% | 25,11% | 0,0% | 31 | 13 | 10 | **2** |
| `post_drop0` | `class` | 29 | 34 | 140 | **40,37%** | 22,97% | **16,7%** | 31 | 11 | 4 | **0** |
| `post_drop0` | `interaction` | 35 | **42** | **178** | 33,35% | **28,22%** | 0,0% | 30 | 25 | 11 | **1** |
| `post_drop0` | `cross` | 32 | 40 | 161 | 34,66% | 19,54% | 0,0% | 27 | 11 | 6 | **0** |
| `pre_drop1` | `class` | 18 | 21 | 82 | 33,95% | 23,52% | 0,0% | 30 | 3 | 0 | **0** |
| `pre_drop1` | `interaction` | 25 | 30 | 122 | 25,99% | 25,55% | 0,0% | 30 | 15 | 10 | **1** |
| `pre_drop1` | `cross` | 24 | 27 | 109 | 30,39% | 25,25% | 0,0% | 31 | 13 | 10 | **4** |
| `post_drop1` | `class` | 16 | 20 | 96 | 33,21% | 22,16% | 0,0% | 29 | 6 | 1 | **0** |
| `post_drop1` | `interaction` | 32 | 34 | 150 | 30,05% | 19,55% | 0,0% | 27 | 16 | 7 | **0** |
| `post_drop1` | `cross` | 31 | 31 | 138 | 27,25% | 21,25% | 0,0% | 28 | 14 | 6 | **2** |

### 4.2. Phát hiện quyết định: Vực sâu suy luận giữa độ sâu 3–4 và độ sâu 5–7

Phân tách các tập đánh giá theo độ sâu chứng minh (`reference_depth`) làm lộ ra ranh giới rất sắc:

- **Độ sâu 3–4 trên ontology chưa từng gặp (`val`: 8 ontology, `dev`: 12 ontology)**:
  - Khác hoàn toàn với 5.2.5 (`0/129` trên `val`, `19–21%` trên `dev`), khi giải tỏa nút thắt tối ưu, mô hình tổng quát hóa rõ sang ontology mới **ở cùng độ sâu 3–4** với tính chọn lọc cao giữa F và C: `post_drop0/class` đổi dự đoán **58 lần** khi gặp F so với **15 lần** khi gặp C (`~3,9×`), `post_drop0/interaction` đạt **24/45 (53,3%)** ở độ sâu 3 (`F_flip=81` vs `C_flip=28`) và `18/84 (21,4%)` ở độ sâu 4; `post_drop0/cross` đạt `20/45 (44,4%)` ở độ sâu 3 và `20/84 (23,8%)` ở độ sâu 4.
  - `binding="post"` vượt `binding="pre"` nhất quán ngay cả khi **loại bỏ hoàn toàn sai lệch chọn checkpoint**: ở epoch cố định 80, tổng `val` tăng từ **79 → 96/387 (+17)** với `dropout=0` (thắng và có CE thấp hơn trên cả 3 readout) và từ **67 → 79/387 (+12)** với `dropout=0,1`. Trên `dev` (hoàn toàn không dùng chọn checkpoint), trung bình Macro-F1 của `post_drop0` đạt **36,13%** so với **31,53%** của `pre_drop0` (+4,60 điểm, thắng cả 3 readout). Riêng các hoán đổi chủ thể cạnh `(edge, 2) ↔ (edge, 2)` trên `val` tăng gần gấp đôi ở `post_drop0` (`36/135` so với `21/135` của `pre_drop0`).
- **Độ sâu 5–7 trên ontology chưa từng gặp (`deep-dev` / `challenge32`: 12 ontology)**:
  - Toàn bộ 12 cấu hình sụt mạnh xuống **0–4/96**: **0/36** ở độ sâu 5 trên mọi cấu hình, **0/27** cho hai hướng `U→E` và `U→C` trên mọi cấu hình. Cấu hình cao nhất trên `challenge32` là `pre_drop1/cross` (`4/96`, nhưng `F_flip=13` gần bằng `C_flip=10`). `post` **không** hơn `pre` trên `challenge32` (cộng 6 cấu hình: `3/576` so với `9/576`).
  - Sáu phép thử giai đoạn 5 trên `deep-dev`: `remove` tăng nhẹ từ `0–1/144` (5.2.5) lên cao nhất `7/144` (`post_drop0/interaction`) và `4/144` (`pre_drop1/cross`); `add` chỉ `0–1/72`; `query_contrasts` khớp hồ sơ vai trò vẫn **0/108** ở cả 12 cấu hình.
  - **Định vị trên `challenge32` (`/90` bộ ba khớp dạng)**: `cross` ở `init` vốn đạt `rep=25/90`, `crossO=55–56/90`; sau huấn luyện `rep` tăng lên `36–42/90` và `crossO` lên `57–65/90` (`pre_drop0/cross` đạt `65/90`), còn `attnO` dao động `26–51/90` so với `35–36/90` ở `init`, `essF` đạt cao nhất `49/90` ở `post_drop1/cross` (so với `18/90` ở `init`), nhưng vẫn chưa đủ để kéo đúng bộ ba `challenge32` lên khỏi vùng nhiễu `0–4/96`.
  - **Bất biến được bảo toàn tuyệt đối**: Cả 36 checkpoint (gồm toàn bộ 18 checkpoint `post`) đạt **0/34.560** lượt đổi nhãn khi đổi tên ký hiệu trên cả bốn tập và **0** lượt đổi nhãn khi đảo hoặc xáo thứ tự tiên đề.

## 5. Giới hạn và quyết định tiếp theo

1. **Giữ mặc định `binding="pre"`**: `binding="post"` cải thiện rõ khả năng khớp `within` và tổng quát hóa sang ontology lạ ở độ sâu 3–4 với 0 tham số thêm và giữ bất biến 100%, nhưng chưa cải thiện suy luận độ sâu 5–7 (`challenge32`). Vì vậy giữ `"pre"` làm mặc định trong `OAT` để bảo toàn tái lập các pha trước, giữ `"post"` là tùy chọn tường minh.
2. **Giả thuyết giải thích vực sâu 3–4 → 5–7 (chưa chứng minh, cần thử trực tiếp)**:
   - **Độ sâu mô hình**: V3 `tiny` chỉ có **2 khối Transformer** (tối đa 2 bước attention + 2 bước truyền `peers`), có thể chạm trần cấu trúc khi chuỗi suy luận dài 5–7 bước (dù trên `val` độ sâu 3 đã lên 53,3% và giảm còn 21–24% ở độ sâu 4).
   - **Bão hòa khoảng cách đồ thị**: Kênh `pairs[0]` trong [features.py](../paoat/features.py) gom mọi khoảng cách `>= 5` vào cùng một mã `6`.
   - **Quy mô tập ontology học**: Tập `smoke` hiện chỉ có **38 ontology** để học (103 câu gốc) — quá ít để học quy tắc tổng quát vượt độ sâu.
3. **Bước ưu tiên kế tiếp (gắn trở lại RQ-A trong [PLAN.md](../PLAN.md))**:
   - Kiểm chứng giả thuyết trần độ sâu: giữ cố định chiều rộng `64` và tập dữ liệu, chỉ đổi số tầng `layers ∈ {2, 4, 6}` (so sánh cả `pre` và `post`) để xem `challenge32` (độ sâu 5–7) có tách khỏi `0–4/96` hay không.
   - Nếu tăng số tầng trên 38 ontology vẫn không vượt vực sâu, mở rộng số ontology học trong D1 (hướng pilot của `PLAN.md`, vẫn chia tách tuyệt đối theo ontology và gán nhãn HermiT) rồi chạy lại so sánh quyết định **V3 vs V2 vs C1** theo Cổng 1.

## 6. Tái lập trong PowerShell

Cần bộ dữ liệu đã kiểm toán của 5.2.5 tại `runs/phase525/dataset`. Các lệnh ghi vào thư mục mới để không ghi đè kết quả cũ.

~~~powershell
$py = ".\.venv\Scripts\python.exe"
$out = "runs/phase526-$(Get-Date -Format yyyyMMdd-HHmmss)"
& $py -m experiments.role_factors --phase525 runs/phase525 --out "$out/factors"
& $py -m experiments.diagnose_role_localization --phase525 runs/phase525 --factors "$out/factors" --out "$out/localization.json"
& $py -m experiments.train_binding --phase525 runs/phase525 --out "$out/full_models"
$models = foreach ($cfg in "pre_drop0","post_drop0","pre_drop1","post_drop1") {
    foreach ($mode in "class","interaction","cross") {
        foreach ($seed in 42,43,44) { "$out/full_models/$cfg/$mode-$seed/best.pt" }
    }
}
& $py -m experiments.evidence_dependency @models --out "$out/full_evidence"
& $py -m experiments.diagnose_shortcuts --evidence "$out/full_evidence"
& $py -m experiments.query_contrasts --evidence "$out/full_evidence"
& $py -m experiments.axiom_order @models --out "$out/full_evidence/order.json" --shuffles 5
& $py -m experiments.compare_binding --phase525 runs/phase525 --root $out
& $py -m pytest -q
~~~

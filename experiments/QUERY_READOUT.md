# PA-OAT 5.2.4 · Đọc lớp, cá thể hay cả hai?

**Kết quả.** Đọc từ cá thể hoặc dùng cross-attention tăng số bộ ba hoán đổi đúng từ 0 lên 5 trong 108 lượt deep-dev. Cả hai cũng đổi nhãn 6 lần khi HermiT giữ nguyên kết luận. Khi giữ nguyên số lần cá thể xuất hiện ở từng vị trí đối số, cả năm phương án đều đúng 0/48 cặp cần đổi nhãn. Chưa có cơ sở để chọn một phương án thay thế mặc định hoặc kết luận rằng mô hình đã học suy luận theo liên kết.

![So sánh năm cách đọc đầu ra trên 36 câu deep-dev với ba seed](../runs/phase524/readouts.png)

## 1. Cơ sở nghiên cứu

- [GraIL, Teru và cộng sự, ICML 2020](https://proceedings.mlr.press/v119/teru20a.html) kết hợp thông tin các nút đích và đồ thị con để dự đoán quan hệ. [Labeling Trick, Zhang và cộng sự, NeurIPS 2021](https://proceedings.neurips.cc/paper_files/paper/2021/file/4be49c79f233b4f4070794825c323733-Paper.pdf) phân tích giới hạn khi dự đoán cho một tập nút từ các biểu diễn riêng rẽ. PA-OAT hỏi về cặp lớp và cá thể trong ALC. Các kết quả về GNN chỉ gợi ý giả thuyết cho bài toán này.
- [Mou và cộng sự, ACL 2016](https://aclanthology.org/P16-2022/) nghiên cứu cách khớp hai biểu diễn, trong đó có tích từng phần tử. Ở đây kiểm tra tác dụng của tích giữa biểu diễn lớp và cá thể đã chuẩn hóa.
- [Set Transformer, Lee và cộng sự, ICML 2019](https://proceedings.mlr.press/v97/lee19d.html) dùng attention để tổng hợp phần tử của một tập. PA-OAT dùng hai token truy vấn có sẵn để đọc các tiên đề thay vì thêm vector truy vấn học được. Đây là biến thể được thiết kế để giữ cùng số tham số.

## 2. Thiết kế có kiểm soát

Gọi c và i là hai trạng thái sau encoder của token lớp và token cá thể. Đặt d = (c + i) / 2. LN dưới đây là LayerNorm không có tham số. Tất cả phương án dùng chung kiểu đầu phân loại LayerNorm có tham số và Linear 3 nhãn.

| Readout | Vector đi vào đầu phân loại |
|---|---|
| class | c |
| individual | i |
| dual | d |
| interaction | d + LN(c) ⊙ LN(i), với ⊙ là tích từng phần tử |
| cross | d cộng trung bình hai vector ngữ cảnh do LN(c) và LN(i) truy vấn |

Trong cross, mỗi tiên đề có một vector bằng LN của trung bình các token thuộc tiên đề đó. Mỗi truy vấn dùng tích vô hướng chia căn chiều ẩn rồi softmax trên các tiên đề. Bỏ padding và tiền tố truy vấn. Khi ontology rỗng, dùng d. Cách này không thêm phép chiếu học được. Tổng số tham số bằng nhau không có nghĩa chi phí tính toán bằng nhau.

[Mã mô hình](../paoat/model.py) · [Huấn luyện](train_rewiring.py) · [Kiểm thử](../tests/test_query_readout.py)

Giữ tập hoán đổi [5.2.3](REWIRING.md) gồm 220 bộ ba thuộc 38 ontology để học và 47 bộ ba thuộc 8 ontology để chọn checkpoint. Chỉ dùng nhánh swap. Không dùng dev, deep-dev hoặc pairs để chọn trọng số. Mọi phương án dùng V3 tiny, set, bound, 135.313 tham số, cùng khởi tạo theo seed, AdamW 0,0005, dropout 0,1, loss paired, 20 epoch, 160 bước và 342 đầu vào mỗi epoch. Các seed là 42, 43, 44.

**Thay đổi giao thức.** Ưu tiên số bộ ba đúng trên 47 bộ ba hoán đổi kiểm định. Nếu hòa, chọn cross-entropy thấp hơn trên các đầu vào đó rồi chọn epoch sớm nhất. Điểm thêm/xóa không tham gia. Lịch sử học của class trùng với cả ba lần chạy swap ở 5.2.3, nhưng checkpoint được chọn có thể khác. So sánh trong cùng bảng dưới đây.

## 3. Kết quả trên deep-dev

Mỗi lượt gồm bản gốc O, bản hoán đổi làm đổi kết luận F và bản đối chứng giữ nhãn C. Đúng bộ ba yêu cầu dự đoán đúng O, F và C. Cột đổi nhãn F đếm mọi lần đổi, kể cả sai. Với C, đổi dự đoán vi phạm yêu cầu ổn định. Có 36 câu × 3 seed, từ 12 ontology. Nhiều lượt dùng chung nguồn.

| Phương án | F1 dev | F1 deep-dev | Đổi nhãn F | Đổi nhãn C | Đúng bộ ba O,F,C | Đúng cặp đổi nhãn giai đoạn 5 |
|---|---:|---:|---:|---:|---:|---:|
| class | 20,11% | 20,97% | 0/108 | 0/108 | 0/108 | 0/300 |
| individual | 26,49% | 25,93% | 21/108 | 6/108 | 5/108 | 6/300 |
| dual | 23,76% | 27,47% | 7/108 | 2/108 | 3/108 | 3/300 |
| interaction | 22,17% | 28,47% | 11/108 | 3/108 | 2/108 | 3/300 |
| cross | 25,42% | 24,87% | 16/108 | 6/108 | 5/108 | 5/300 |

Cột cuối dùng các ca thêm, xóa và đổi toán tử của giai đoạn 5. Chạy lại đủ sáu phép thử, 2.357 biến đổi cho mỗi checkpoint. Từng phương án có 0/2.880 lượt đổi dự đoán khi đổi tên và 0/36 cặp tối thiểu đúng cả hai vế. Đảo thứ tự và xáo trộn năm lần trên 240 câu cho cả 15 checkpoint không làm đổi nhãn. Độ lệch xác suất tối đa khi đổi thứ tự là 1,49 × 10⁻⁷.

| Phương án | Epoch chọn | Đúng trên 220 bộ ba học | Đúng trên 47 bộ ba kiểm định | Đúng trên 36 bộ ba deep-dev |
|---|---|---|---|---|
| class | 1, 2, 1 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 |
| individual | 2, 6, 2 | 11, 7, 5 | 6, 2, 4 | 1, 4, 0 |
| dual | 7, 3, 11 | 4, 10, 2 | 4, 3, 2 | 0, 2, 1 |
| interaction | 14, 17, 18 | 7, 4, 6 | 2, 2, 3 | 1, 1, 0 |
| cross | 7, 3, 20 | 7, 6, 11 | 4, 2, 3 | 0, 2, 3 |

Các ô liệt kê theo seed 42, 43, 44. F1 ở trên là trung bình macro-F1 trên các câu gốc. Interaction có F1 cao nhất nhưng hai lượt đúng cả bộ ba cùng đến từ một ontology. Năm lượt đúng của individual và năm lượt đúng của cross trải trên năm ontology ở từng phương án. Ví dụ lỗi thực tế, cross-42 dự đoán entailed cho [Bird(Tom)](../examples/tom.json), còn HermiT trả contradicted.

[So sánh](../runs/phase524/evidence/comparison.json) · [Sáu phép thử](../runs/phase524/evidence/summary.json) · [Thử thách hoán đổi](../runs/phase524/evidence/shortcuts.json) · [Thứ tự tiên đề](../runs/phase524/evidence/order.json)

## 4. Mô hình đang phản ứng với tín hiệu nào?

Định nghĩa vai trò ở đây là bộ ba số lần xuất hiện của cá thể trong dữ kiện isa, đầu nguồn edge và đầu đích edge. Không đưa tên lớp hoặc quan hệ vào bộ đếm. Đây là phân tích bổ sung sau khi quan sát kết quả, cần kiểm tra thêm trên dữ liệu độc lập.

**Giữ truy vấn, đổi liên kết trong ontology.** Trong 36 ca cần đổi kết luận, 16 ca giữ nguyên cả ba số đếm và 20 ca thay đổi ít nhất một số đếm. Tất cả lượt đúng trên cả O và F đều thuộc nhóm sau. Ở nhóm giữ nguyên vai trò, cross chỉ đổi dự đoán một lần và không đúng cả hai vế. Bốn phương án khác không đổi lần nào. Trong 220 bộ ba học, 67 phản thực giữ nguyên ba số đếm, 50 bộ ba giữ nguyên cho cả phản thực lẫn đối chứng. Việc cùng tần suất token chưa loại hết tín hiệu từ vị trí đối số.

**Giữ ontology và cá thể, thay lớp truy vấn.** Mỗi ontology có ba câu hỏi mang ba nhãn khác nhau. Individual dự đoán cùng một nhãn cho cả ba câu hỏi trong 36/36 nhóm tính qua ba seed. Phương án này rất ít phản ứng khi chỉ thay lớp. Chỉ interaction có nhóm đúng đủ cả ba câu, đạt 2/36.

**Giữ ontology và lớp, thay cá thể truy vấn.** [Chương trình kiểm tra](query_contrasts.py) xét mọi cặp cá thể có cùng tần suất xuất hiện nhưng HermiT trả hai nhãn khác nhau. Có 98 cặp từ 28 câu nguồn. Mỗi cá thể trong các cặp này xuất hiện đúng một lần. 36 cặp từ 19 câu nguồn còn khớp cả vai trò.

| Phương án | Nhóm đoán một nhãn khi thay lớp | Đúng cả hai khi thay cá thể | Trong đó đúng khi khớp vai trò |
|---|---:|---:|---:|
| class | 20/36 | 0/294 | 0/108 |
| individual | 36/36 | 36/294 | 0/108 |
| dual | 15/36 | 16/294 | 0/108 |
| interaction | 16/36 | 6/294 | 0/108 |
| cross | 21/36 | 14/294 | 0/108 |

Không mô hình nào đổi nhãn trên 108 lượt khớp vai trò. Điều này phù hợp với giả thuyết mô hình dựa vào vị trí đối số. Chưa thể kết luận đó là tín hiệu duy nhất. [Kết quả từng cặp truy vấn](../runs/phase524/evidence/query_contrasts.json).

## 5. Khả năng ghi nhớ

Thực hiện riêng 15 lần học thuộc 16 bộ ba hoán đổi từ đúng 16 ontology như 5.2.3. CE, tắt dropout và weight decay, AdamW 0,001, giảm cosine sau bước 250, tối đa 500 bước. Dừng sau hai lần kiểm tra liên tiếp cách nhau 10 bước đạt 16/16. Bảng dùng lần đo cuối.

| Phương án | Seed 42 | Seed 43 | Seed 44 | Seed đạt tiêu chí dừng |
|---|---:|---:|---:|---:|
| class | 15 | 11 | 10 | 0/3 |
| individual | 15 | 14 | 15 | 0/3 |
| dual | 15 | 16 | 15 | 1/3 |
| interaction | 15 | 16 | 16 | 2/3 |
| cross | 16 | 15 | 16 | 2/3 |

Khả năng học thuộc đã tăng ở một số seed. Giao thức này khác thí nghiệm chính về số lần gặp mẫu, loss, regularization và cách chọn bước. Không dùng kết quả học thuộc để tuyên bố tổng quát hóa. [Lịch sử](../runs/phase524/capacity/summary.json).

## 6. Đề xuất và tái lập

Tiếp theo, ưu tiên tạo bộ ba có cả hai phép đổi giữ nguyên số lần cá thể ở từng vai trò. Đo độ phủ theo ontology và nhãn trước khi huấn luyện. Giữ class làm mốc, interaction và cross làm hai ứng viên. Để so sánh công bằng, dùng cùng những nguồn ghép được và cùng số bước cho mọi nhánh. Chưa cần tăng số tham số hoặc thêm RL.

Dùng môi trường và bộ dữ liệu cục bộ của [5.2.3](REWIRING.md). Từ thư mục dự án trong PowerShell, chạy các lệnh sau để tạo một lần thử mới.

~~~powershell
$py = ".\.venv\Scripts\python.exe"
$out = "runs/query-$(Get-Date -Format yyyyMMdd-HHmmss)"
& $py -m experiments.train_rewiring --query-study --out "$out/models"
$models = foreach ($mode in "class","individual","dual","interaction","cross") {
    foreach ($seed in 42,43,44) { "$out/models/$mode-$seed/best.pt" }
}
& $py -m experiments.evidence_dependency @models --out "$out/evidence"
& $py -m experiments.diagnose_shortcuts --evidence "$out/evidence"
& $py -m experiments.compare_rewiring --query-study --evidence "$out/evidence"
& $py -m experiments.query_contrasts --evidence "$out/evidence"
& $py -m experiments.axiom_order @models --out "$out/evidence/order.json" --shuffles 5
& $py -m experiments.rewiring_capacity --query-study --out "$out/capacity"
& $py -m pytest -q
~~~

Chạy `python -m paoat train --help` để xem các tùy chọn readout mới. Huấn luyện chính ở đây dùng mô-đun chuyên biệt vì lệnh train thông thường không tạo bộ ba. Chế độ cls và class cũ vẫn dùng được. Các sản phẩm trong runs chỉ có trên máy đã chạy thí nghiệm.

# PA-OAT 5.2.2 · Khả năng học và nguyên nhân sai

**Kết luận.** V3 tiny có thể khớp toàn bộ 32 bộ ba ở một bước huấn luyện. Kết quả này không ổn định qua các bước hoặc seed. Trong thí nghiệm chính, khi giữ nguyên tần suất token và đổi liên kết giữa các dữ kiện, cả 15 checkpoint đều thất bại ở mọi cặp deep-dev đòi hỏi đổi kết luận. Nên kiểm tra cách biểu diễn liên kết và cách chọn checkpoint trước khi tăng quy mô.

Nguồn dữ liệu là [giai đoạn 5.2.1](COUNTERFACTUAL.md). Dùng 138 câu gốc và 267 bộ ba đã kiểm toán, giữ nguyên danh sách cách ly. Không lấy mẫu từ các tập đánh giá để huấn luyện. Các phép can thiệp khi đánh giá chạy trong bộ nhớ. Không có test độc lập. Những kết quả sau mang tính chẩn đoán trên cùng tập tổng hợp.

## 1. Mô hình có thể học thuộc các ví dụ nhỏ không?

[Zhang và cộng sự](https://arxiv.org/abs/1611.03530) phân biệt khả năng khớp dữ liệu với khả năng tổng quát hóa. Ở đây chỉ kiểm tra việc khớp nhãn logic đã xác minh. Không xáo nhãn.

[Thí nghiệm học thuộc](capacity.py) chọn 32 ontology train khác nhau bằng seed 522. Mỗi ontology đóng góp một bộ ba gồm bản gốc, can thiệp đổi nhãn và đối chứng. Chọn luân phiên bốn nhóm xóa quy tắc, xóa dữ kiện, thêm để khẳng định và thêm để phủ định. Tập 16 là tiền tố của tập 32. Mỗi seed khởi tạo lại V3 tiny, set, class, bound. Học toàn bộ 48 hoặc 96 đầu vào cùng lúc bằng CE, AdamW, tốc độ học 0,001, clip gradient ở 1, tắt dropout và weight decay.

Đo mỗi 10 bước đến tối đa 500 bước. Dừng nếu đúng trọn vẹn hai lần đo liên tiếp. Sau khi thấy kết quả dao động, chạy đối chứng thăm dò với cùng thiết lập nhưng giảm tốc độ học từ bước 250 xuống 0,00001 theo [cosine không khởi động lại](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html).

| Bộ ba | Lịch học | Đúng ở bước 180 | Đúng cao nhất | Đúng ở lần đo cuối |
|---|---|---|---|---|
| 16 | Cố định | 5, 7, 5 | 14, 16, 13 | 13, 8, 13 |
| 16 | Cosine | 5, 7, 5 | 15, 16, 12 | 15, 16, 12 |
| 32 | Cố định | 15, 8, 8 | 28, 28, 27 | 25, 24, 25 |
| 32 | Cosine | 15, 8, 8 | 32, 31, 29 | 31, 30, 29 |

Mỗi ô liệt kê kết quả theo seed 42, 43, 44. Chỉ tính đúng khi cả ba dự đoán đều đúng. Chỉ seed 43 ở tập 16 với cosine đạt tiêu chí hai lần liên tiếp, tại bước 410 và 420. Với 32 bộ ba, seed 42 đạt 32/32 ở bước 470, kết thúc ở 31/32. Giá trị cao nhất trong bảng tính từ lịch sử theo bộ ba. Trọng số lưu theo số câu đơn đúng.

![Số bộ ba đúng trong quá trình học thuộc](../runs/phase522/capacity.png)

[Lịch sử tốc độ cố định](../runs/phase522/capacity/summary.json) · [Lịch sử cosine](../runs/phase522/cosine/summary.json)

## 2. Tác dụng của từng thành phần loss

[PairCFR](https://aclanthology.org/2024.acl-long.646/) đặt vấn đề mô hình tập trung quá mức vào phần văn bản bị sửa. PA-OAT dùng biên logits và phân kỳ Jensen–Shannon (JS). Đây là hai giả thuyết riêng. Thí nghiệm 2 × 2 bật hoặc tắt từng thành phần trên cùng dữ liệu augmented.

Giữ lại 9 checkpoint giai đoạn 5.2.1 và huấn luyện 6 checkpoint rank, js với cùng seed 42–44, 20 epoch, 180 bước mỗi lần. Mỗi batch có tối đa 16 câu gốc. Dev macro-F1 chọn checkpoint. Tính lại sáu phép thử cho cả 15 checkpoint bằng cùng chương trình HermiT, seed đánh giá 2026. Mỗi checkpoint có 2.357 lượt đối chiếu trên bốn tập.

| Nhánh | Loss ngoài CE cân bằng | F1 dev | F1 deep-dev | Đúng cặp đổi nhãn | Đúng bộ ba xóa | Đúng cặp tối thiểu |
|---|---|---:|---:|---:|---:|---:|
| original | Chỉ dữ liệu gốc | 25,91% | 27,26% | 0/300 | 0/138 | 0/36 |
| augmented | Không | 24,62% | 27,81% | 0/300 | 0/138 | 0/36 |
| rank | 0,25 × biên xếp hạng | 30,06% | 27,71% | 1/300 | 1/138 | 6/36 |
| js | 0,10 × JS | 24,92% | 24,97% | 1/300 | 1/138 | 0/36 |
| paired | Cả hai | 30,06% | 27,71% | 1/300 | 1/138 | 6/36 |

Thêm JS vào rank không cải thiện các chỉ số tổng hợp trong bảng. Các dự đoán riêng lẻ có thể khác. Xếp hạng có điểm dev cao hơn augmented nhưng thấp hơn khoảng 0,10 điểm phần trăm trên deep-dev. Cả năm nhánh có 0/2.880 lượt đổi dự đoán khi đổi tên.

Trên chính 267 bộ ba train, checkpoint paired do dev chọn chỉ đúng trọn vẹn 5, 17, 0 bộ ba theo seed. Kết quả thấp ngay trên dữ liệu học. So với mục 1, số bước, số lần gặp từng mẫu, regularization, loss và cách chọn checkpoint đều khác. Chưa thể quy nguyên nhân cho riêng yếu tố nào.

[Bảng theo seed](../runs/phase522/evidence/comparison.json) · [Từng quyết định](../runs/phase522/evidence/decisions.jsonl)

## 3. Attention có phân biệt được bằng chứng thiết yếu?

[Jain và Wallace](https://aclanthology.org/N19-1357/) cảnh báo rằng trọng số attention có thể khác với mức độ ảnh hưởng thực tế. [Wiegreffe và Pinter](https://aclanthology.org/D19-1002/) đề xuất đối chứng và so sánh qua nhiều seed. [Abnar và Zuidema](https://aclanthology.org/2020.acl-main.385/) phân tích sự trộn thông tin qua nhiều lớp.

[Phép đo](diagnose_attention.py) dựng lại hàng softmax từ token lớp truy vấn, gồm QK chia căn chiều head và toàn bộ bias. Cộng trọng số trên token của từng tiên đề rồi lấy trung bình qua hai khối và bốn head. So sánh trên bản gốc với cặp tiên đề cùng toán tử gốc và độ dài. Kiểm tra riêng tác động của xóa bằng xác suất nhãn gốc sau khi bỏ đối chứng trừ xác suất sau khi bỏ tiên đề thiết yếu.

| Mô hình | Attention ưu tiên quy tắc thiết yếu | Ưu tiên dữ kiện thiết yếu | Tổng | Chênh xác suất dương |
|---|---:|---:|---:|---:|
| Khởi tạo ngẫu nhiên | 36/66 | 35/72 | 71/138 | 68/138 |
| original | 36/66 | 32/72 | 68/138 | 64/138 |
| augmented | 36/66 | 35/72 | 71/138 | 61/138 |
| rank | 34/66 | 40/72 | 74/138 | 67/138 |
| js | 37/66 | 37/72 | 74/138 | 67/138 |
| paired | 34/66 | 40/72 | 74/138 | 67/138 |

Paired ưu tiên tiên đề thiết yếu 32, 24, 18 lần trên 46 lượt mỗi seed, trong khi mạng mới khởi tạo đạt 31, 22, 18. Cả attention và chênh xác suất cùng dương ở 37/138 lượt với paired. Không có bằng chứng mạnh về khả năng chọn tiên đề từ hàng attention này. Phép đo bỏ qua đường truyền qua binding, residual và các token trung gian. Các lượt dùng chung 12 ontology deep-dev, không độc lập.

[Chênh lệch cho từng lớp, head và cặp](../runs/phase522/evidence/attention.json)

## 4. Kiểm tra lối tắt

Theo ý tưởng kiểm tra dấu hiệu bề mặt của [Gururangan và cộng sự](https://arxiv.org/abs/1803.02324) và kiểm tra hành vi của [CheckList](https://aclanthology.org/2020.acl-main.442/), dùng hai phép kiểm tra bổ sung.

**Giới hạn của bộ phân loại chỉ đếm.** Gom các câu có cùng đặc trưng, cộng số lượng nhãn phổ biến nhất trong từng nhóm. Đây là trần chính xác khi biết trước nhãn trong tập đang xét, không phải điểm dự đoán của bộ phân loại đã học.

| Tập | Cấu trúc khác nhau sau đổi tên và hoán vị tiên đề | Trần theo độ dài | Trần theo tần suất toán tử |
|---|---:|---:|---:|
| Train gốc đã cách ly | 138 | 46/138 | 46/138 |
| Dev | 36 | 12/36 | 12/36 |
| Deep-dev | 36 | 12/36 | 12/36 |
| Pairs | 4 | 12/24 | 24/24 |

Trong 267 bộ ba train, bản phản thực và đối chứng luôn dài bằng nhau. Có 213 bộ ba mà cả tần suất toán tử cũng giống nhau. Tập pairs có 6 bản sao theo tên và thứ tự của mỗi cấu trúc. Việc giải đúng 6 cặp giao/hợp chỉ chứng minh thành công trên một dạng cặp.

**Đổi liên kết trong khi giữ nguyên mọi tần suất token.** Giữ truy vấn cố định. Trên deep-dev, hoán đổi hai vị trí cá thể giữa hai dữ kiện, bỏ trùng lặp và trường hợp mất nhất quán. Lấy can thiệp hợp lệ đầu tiên mỗi loại đổi nhãn và giữ nhãn cho mỗi câu. HermiT xác nhận 36 trường hợp mỗi loại. Cả năm nhánh đều đúng 0/108 cặp cần đổi nhãn qua ba seed. Paired giữ nguyên dự đoán trong 108/108 lượt đó.

Trên pairs, hoán đổi tên lớp trong dữ kiện isa với vế trái của một quy tắc nhiễu. HermiT trả unknown trên toàn bộ 24 bản sửa. Với sáu câu phép hợp, paired-44 giữ entailed sai cả sáu lần. Với sáu câu phép giao, paired-44 đổi từ unknown đúng sang entailed sai cả sáu lần. Rank-44 có cùng hành vi. Hai seed còn lại của paired vốn không giải đúng trọn vẹn cặp giao/hợp nào.

Kết quả cho thấy mô hình thiếu độ nhạy đúng hướng với liên kết logic. Thay đổi dự đoán khi tần suất giữ nguyên cũng cho thấy việc đếm token đơn thuần không giải thích hết hành vi.

[Dữ liệu đối chiếu, nhãn và dự đoán](../runs/phase522/evidence/shortcuts.json)

## 5. Tái lập

Dùng môi trường dự án và các tệp cục bộ của [5.2.1](COUNTERFACTUAL.md). Đổi thư mục đầu ra nếu đã có lần chạy trước. Hai nhánh rank và js dùng cùng điều kiện với ba nhánh cũ. Nếu thiếu trọng số cũ, chạy lại bước huấn luyện 5.2.1 trước.

~~~powershell
$py = ".\.venv\Scripts\python.exe"
$out = "runs/diagnosis-$(Get-Date -Format yyyyMMdd-HHmmss)"
& $py -m experiments.capacity --out "$out/capacity"
& $py -m experiments.capacity --cosine --out "$out/cosine"
& $py -m experiments.train_counterfactual --arms rank js --out "$out/models"
$ckpts = foreach ($arm in "original","augmented","rank","js","paired") {
    $root = if ($arm -in "rank","js") { $out } else { "runs/phase521" }
    foreach ($seed in 42,43,44) { "$root/models/$arm-$seed/best.pt" }
}
& $py -m experiments.evidence_dependency @ckpts --out "$out/evidence"
& $py -m experiments.compare_counterfactual --evidence "$out/evidence"
& $py -m experiments.diagnose_attention --evidence "$out/evidence"
& $py -m experiments.diagnose_shortcuts --evidence "$out/evidence"
& $py -m pytest -q
~~~

## 6. Thí nghiệm kế tiếp

Ưu tiên bổ sung các cặp train hoán đổi liên kết bảo toàn tần suất và so sánh với đối chứng có cùng ngân sách. Chọn trước chỉ số đúng trọn bộ ba, theo dõi cả train và một phần kiểm định tách theo ontology từ train. Giữ các ca đánh giá hiện có ngoài quá trình chọn siêu tham số. Dùng thêm các cấu trúc độc lập do người dùng lựa chọn trước khi tuyên bố tổng quát hóa. Chưa có cơ sở ưu tiên RL hoặc mở rộng mô hình từ các kết quả này.

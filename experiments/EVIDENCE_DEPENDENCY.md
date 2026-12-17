# Giai đoạn 5 • PA-OAT có dùng đúng bằng chứng?

**Kết luận.** Trên deep-dev, V3 tiny đọc từ lớp truy vấn và sắp tiên đề theo thứ tự chuẩn nhạy với tên lớp hơn với các thay đổi làm mất hoặc xuất hiện bằng chứng. Trong 119 lượt cần đổi kết luận mà mô hình trả lời đúng ban đầu, không lượt nào chuyển sang đúng nhãn mới. Ngược lại, khi chỉ đổi tên nhất quán lớp được hỏi, mô hình đổi dự đoán 79/108 lượt dù HermiT giữ nguyên đáp án. Đây là kết quả chẩn đoán của các checkpoint nhỏ sau hai epoch.

## Phạm vi

Đánh giá trên CPU bằng các trọng số có sẵn. Không huấn luyện lại, không tải hay ghi bộ dữ liệu mới. Các biến đổi chỉ thực hiện trong bộ nhớ. HermiT kiểm tra lại từng nhãn gốc và gán nhãn trên toàn bộ ontology sau chỉnh sửa. Loại đề xuất thêm dữ kiện hoặc đổi toán tử gây mất nhất quán. Lỗi suy luận khác sẽ dừng chương trình.

| Tập | Câu gốc | Biến đổi hợp lệ trên mỗi checkpoint |
|---|---:|---:|
| train | 144 | 1.448 |
| dev | 36 | 365 |
| deep-dev | 36 | 364 |
| pairs | 24 | 180 |
| Tổng | 240 | 2.357 |

Có 9 checkpoint V3 tiny, gồm 3 cấu hình × seed 42, 43, 44. Mỗi cấu hình có 7.071 lượt đối chiếu trên toàn bộ tệp. Các kết quả dưới đây tập trung vào **deep-dev, 36 câu thuộc 12 ontology**, chưa phải tập test độc lập. Mỗi lượt là một biến đổi cho một checkpoint. Nhiều lượt thuộc cùng câu và cùng nguồn. Không dùng số lượt làm cỡ mẫu độc lập.

## Sáu phép thử

Mô hình chính là V3 tiny canonical-class. Cố định seed chỉnh sửa 2026. Với mỗi loại con, chỉ lấy tối đa một biến đổi hợp lệ cho một câu, không chọn dựa trên kết quả của mạng.

| Can thiệp trên deep-dev | Nhãn HermiT | Lượt | Mạng đổi nhãn | Đúng bản gốc | Đúng cả hai |
|---|---|---:|---:|---:|---:|
| Bỏ quy tắc thiết yếu | Đổi sang Unknown | 72 | 0 | 33 | 0 |
| Bỏ dữ kiện thiết yếu | Đổi sang Unknown | 72 | 1 | 33 | 0 |
| Bỏ quy tắc đối chứng | Giữ | 72 | 0 | 33 | 33 |
| Bỏ dữ kiện đối chứng | Giữ | 72 | 0 | 33 | 33 |
| Bỏ một tiên đề khi vốn Unknown | Giữ | 36 | 0 | 8 | 8 |
| Bổ sung dữ kiện dẫn tới Entailed | Đổi từ Unknown | 36 | 0 | 8 | 0 |
| Bổ sung dữ kiện dẫn tới Contradicted | Đổi từ Unknown | 36 | 0 | 8 | 0 |
| Đổi toán tử làm thay nhãn | Đổi | 84 | 0 | 37 | 0 |
| Đổi toán tử nhưng vẫn cùng nhãn | Giữ | 108 | 0 | 41 | 41 |
| Đổi tên mọi ký hiệu | Giữ | 108 | 72 | 41 | 13 |
| Đổi tên trừ lớp và cá thể hỏi | Giữ | 108 | 3 | 41 | 38 |
| Chỉ đổi tên lớp được hỏi | Giữ | 108 | 79 | 41 | 7 |
| Chỉ đổi tên cá thể được hỏi | Giữ | 108 | 0 | 41 | 41 |
| Thay một bước chứng minh bằng hai bước | Giữ | 72 | 0 | 33 | 33 |

**Đọc bảng.** Trong 300 lượt HermiT đổi nhãn, mô hình đổi dự đoán đúng một lần và không lần nào đúng cả hai vế. Mẫu số 119 chỉ gồm những lượt có nhãn gốc được đoán đúng (33 + 33 + 8 + 8 + 37). Mỗi seed lần lượt có 42, 28, 49 lượt như vậy. Một dự đoán luôn giữ nguyên có thể đạt tỷ lệ ổn định cao nhưng vẫn sai ở cả hai vế. Trong 108 lượt đổi tên lớp, 41 lượt đúng ban đầu và chỉ 7 lượt giữ được đáp án đúng.

### Cách lựa chọn biến đổi và giới hạn

1. **Bỏ bằng chứng.** Thử từng tiên đề, ưu tiên chỉ số trong justifications. Chọn riêng một quy tắc sub và một dữ kiện isa hoặc edge nếu bỏ riêng nó làm kết luận dương hoặc âm chuyển thành Unknown. Nếu còn lời giải khác, thao tác bỏ đó không được tính là thiết yếu.
2. **Đối chứng.** Bỏ một tiên đề ngoài lời giải đã ghi và kiểm tra HermiT vẫn cho cùng nhãn. Điều này chỉ chứng minh tiên đề có thể bỏ đối với câu hỏi đang xét. Ưu tiên khớp toán tử gốc và số token với phép bỏ thiết yếu. Ở deep-dev có 22 cặp đối chứng khớp cho quy tắc và 24 cho dữ kiện. Trong 46 × 3 = 138 bộ ba (gốc, bỏ thiết yếu, bỏ đối chứng), không bộ nào đúng cả ba. Hai phép bỏ quy tắc còn lại vẫn nằm trong bảng tổng ở trên.
3. **Thêm bằng chứng.** Với Unknown, tạo một dữ kiện hỗ trợ bằng cách thay cá thể trong một sự kiện lớp hoặc quan hệ hiện có rồi thêm sự kiện mới. Không thêm trực tiếp câu trả lời hay phủ định của nó. Giữ riêng kết luận dương và âm. Trong 84 câu Unknown của tệp, 72 câu có cả hai hướng. 12 câu Unknown thuộc pairs không có phép bổ sung theo khuôn này.
4. **Đổi toán tử.** Thay đúng một and/or hoặc some/all trong cây, xét riêng trường hợp cần thay nhãn và không cần thay. Trên deep-dev có 28/36 câu tìm được phép đổi làm đổi nhãn và 36/36 có phép giữ nhãn. Hai tập có giao nhau.
5. **Đổi tên.** Dùng hoán vị theo không gian E, i, r, hoặc thay một tên bằng ID chưa sử dụng. Áp dụng cùng ánh xạ cho mọi lần xuất hiện trong ontology và truy vấn. Đổi tên có thể làm thay đổi cả vị trí sau sắp canonical, vì vậy có đối chứng set-class không sắp tiên đề.
6. **Thay đường chứng minh.** Tách quy tắc thiết yếu L ⊑ R thành L ⊑ F và F ⊑ R với lớp F hoàn toàn mới. HermiT kiểm tra nhãn giữ nguyên và việc bỏ từng cạnh mới đều dẫn đến Unknown. Đây là trường hợp hẹp của thay chứng minh, chưa bao phủ mọi lời giải tương đương.

Có 156 câu đã có kết luận dương hoặc âm, 84 câu Unknown. Phép bỏ thiết yếu và tách quy tắc chỉ áp dụng cho nhóm 156. 12 câu có kết luận của pairs thiếu dữ kiện đối chứng ngoài bằng chứng. Trong tệp kết quả, chỉ số row bắt đầu từ 0 trong mỗi split, index bắt đầu từ 0 trong danh sách axioms gốc. Phần skipped báo trường hợp không có biến đổi nào trong cả một phép thử, số lượng từng loại con nằm ở strata.

## Ví dụ có thể kiểm tra bằng tay

Nhóm 42-deep-dev-0, dòng 1 theo chỉ số bắt đầu từ 0 trong deep-dev. Truy vấn E21(i10), bằng chứng gồm [13, 18, 9, 21, 5].

- Hai dữ kiện E48(i10), E52(i10) cùng quy tắc E48 ⊓ E52 ⊑ E3 cho E3(i10).
- E3 ⊔ E59 ⊑ E16 và E16 ⊑ E21 cho E21(i10).

| Biến đổi | HermiT | Dự đoán seed 42 | Điểm Entailed |
|---|---|---|---:|
| Gốc | Entailed | Entailed | 38,99% |
| Bỏ E48(i10) | Unknown | Entailed | 38,79% |
| Bỏ E4(i4) đối chứng | Entailed | Entailed | 38,70% |
| Bỏ quy tắc giao tại chỉ số 9 | Unknown | Entailed | 38,47% |
| Đổi đồng nhất E21 thành E47 | Entailed | Unknown | 32,52% |

## Kiểm tra nguyên nhân

| Cấu hình | Macro-F1 gốc trung bình | Đổi nhãn khi đổi tên lớp | Đúng cả hai khi phải đổi kết luận |
|---|---:|---:|---:|
| canonical, đọc lớp | 36,86% | 79/108 | 0/300 |
| set, đọc lớp | 33,95% | 78/108 | 0/300 |
| canonical, đọc CLS | 21,86% | 5/108 | 3/300 |

Khi thay canonical bằng set, độ nhạy với tên lớp vẫn rất lớn. Điều này làm yếu cách giải thích chỉ dựa vào sắp thứ tự. Khi đổi sang CLS, số lần đổi giảm nhưng F1 cũng giảm và seed 43 chỉ dự đoán một lớp. Không thể kết luận CLS đã giải quyết vấn đề. Cần tách ảnh hưởng của vector định danh khỏi kênh trùng ký hiệu. Chưa đủ bằng chứng rằng đã học được logic hoặc đã tìm đúng nguyên nhân duy nhất.

**Ưu tiên thí nghiệm tiếp theo.** Giữ nguyên baseline. Thử chia sẻ vector đầu vào theo loại lớp/cá thể/quan hệ, đồng thời giữ ma trận “cùng ký hiệu” và hướng cạnh để phân biệt các thực thể. Đo lại trên cả hoán vị tên và phản thực đổi nhãn. Chỉ giảm số lần đổi nhãn do tên mà không tăng đúng cả cặp khi bằng chứng thay đổi thì chưa đạt mục tiêu. Để đánh giá cuối, cần các ontology và phép biến đổi giữ riêng sau khi chốt dữ liệu. Chưa huấn luyện phản thực hoặc tích hợp RL ở giai đoạn này.

## Chạy lại trong PowerShell

~~~powershell
$python = ".\.venv\Scripts\python.exe"
$out = "runs/phase5-$(Get-Date -Format yyyyMMdd-HHmmss)"
& $python -m experiments.evidence_dependency --out "$out/main"
$ckpts = foreach ($mode in "canonical","set-class") {
    foreach ($s in 42,43,44) { "runs/invariance/V3-tiny-$s-$mode/best.pt" }
}
& $python -m experiments.evidence_dependency @ckpts --out "$out/controls"
& $python -m pytest -q
~~~

- [Mã biến đổi](../paoat/evidence.py) và [chương trình đánh giá](evidence_dependency.py).
- [Tổng hợp chính](../runs/evidence_phase5/summary.json) và [nhật ký từng lượt](../runs/evidence_phase5/decisions.jsonl).
- [Tổng hợp đối chứng](../runs/evidence_controls/summary.json) và [nhật ký đối chứng](../runs/evidence_controls/decisions.jsonl).

Tệp tổng hợp lưu SHA-256 của nguồn và checkpoint. Trong results, mỗi checkpoint có mục train, dev, deep-dev, pairs và all. So sánh strata để tách các trường hợp cần thay đổi và cần giữ nguyên. Trường given_original_correct là xác suất thực nghiệm đúng cả hai trong các lượt đúng ban đầu. Nếu không có lượt đúng ban đầu, giá trị là null. mean_score_gap trong matched là trung bình điểm nhãn gốc sau bỏ đối chứng trừ sau bỏ thiết yếu. Không diễn giải xác suất softmax như mức chắc chắn logic.

# PA-OAT 5.1 • Đổi tên có làm thay đổi suy luận?

**Kết quả chính sau hai epoch.** Khi chỉ đổi tên lớp được hỏi, V3 cũ đổi dự đoán 79/108 lần trên deep-dev. Với embedding dùng chung theo loại và truyền thông tin giữa những lần xuất hiện của cùng ký hiệu (`bound`), con số này là 0/108. Tuy nhiên, macro-F1 giảm 8,06 điểm phần trăm và mô hình vẫn chưa giải đúng cả hai vế của bất kỳ cặp nào trong 300 lượt đòi hỏi đổi kết luận.

## 1. Khảo sát trước khi triển khai

| Nguồn | Điều rút ra cho PA-OAT |
|---|---|
| [Xu và cộng sự, Permutation Equivariance of Transformers and Its Applications, CVPR 2024](https://arxiv.org/abs/2304.07735) | Nếu đổi thứ tự token, các biểu diễn trung gian phải hoán vị tương ứng. Trong PA-OAT, giữ truy vấn cố định, đặt lại vị trí trong mỗi tiên đề và chuyển cả hai trục của ma trận quan hệ. Đổi tên ký hiệu là một phép biến đổi khác. |
| [Olšák, Kaliszyk và Urban, Property Invariant Embedding for Automated Reasoning, 2020](https://arxiv.org/abs/1911.12073) | Có thể dùng cấu trúc đồ thị để mô tả ký hiệu mà không đưa tên gốc vào mạng. Giữ đồ thị làm tín hiệu trong V3 và bỏ bảng vector riêng cho từng tên ở hai biến thể mới. |
| [Işık và cộng sự, Interchangeable Token Embeddings for Extendable Vocabulary and Alpha-Equivalence, bản 2025](https://arxiv.org/abs/2410.17161) | Tác giả dùng thành phần chung và thành phần ngẫu nhiên để phân biệt ký hiệu. Ở đây dùng ba vector chung theo loại và quan hệ bằng nhau xác định trực tiếp từ đầu vào, tránh phụ thuộc vào lần lấy mẫu ngẫu nhiên. |
| [Işık và Li, Names Don’t Matter, 2026](https://arxiv.org/abs/2601.23169) | Các luồng biểu diễn riêng cho từng ký hiệu kết hợp attention tổng hợp có thể bảo đảm bất biến. PA-OAT dùng một chuỗi và lấy trung bình trên các vị trí trùng ký hiệu. Đây là một thiết kế khác, chưa có đối chiếu trực tiếp với mô hình của bài báo. |
| [Wu, Geiger và Millière, How Do Transformers Learn Variable Binding in Symbolic Programs?, 2025](https://arxiv.org/abs/2505.20896) | Bài toán gắn biến với giá trị trong chương trình gợi ý kiểm tra mô hình có theo đúng liên kết hay dựa vào dấu hiệu bề mặt. Trong ontology này, các tên lớp, cá thể và quan hệ là ký hiệu của chữ ký logic. Ghép những vị trí cùng tên chỉ xử lý một phần của bài toán liên kết. |

**Phạm vi tính mới.** Bất biến khi đổi tên và embedding dùng chung đã có tiền lệ. Câu hỏi có thể kiểm chứng ở đây là liệu truyền thông tin cùng ký hiệu có giúp Transformer phân biệt thay đổi vô hại với thay đổi bằng chứng trong suy luận ALC ba nhãn. Chưa có cơ sở xác nhận tính mới toàn cầu hay ưu thế so với các mô hình trong bài báo.

## 2. Đầu vào, tiền xử lý và mô hình

Ví dụ, từ `isa(Cat, Tom)` và `sub(Cat, Animal)`, truy vấn `Animal(Tom)` có nhãn *entailed*. Đổi nhất quán Cat → A, Animal → B, Tom → u cho kết luận tương ứng `B(u)`. Nếu chỉ đổi Tom trong dữ kiện thành một tên mới và giữ nguyên truy vấn, nhãn chuyển thành *unknown* trong ví dụ này. Theo ngữ nghĩa thế giới mở, thiếu bằng chứng cho khẳng định chưa đủ để kết luận phủ định.

Yêu cầu là **f(πK, πq) = f(K, q)** với π song ánh riêng trong từng tập tên lớp, cá thể và quan hệ. Đổi cả ontology K lẫn câu hỏi q. Giữ nguyên toán tử, lớp rỗng, vai trò đối số và cấu trúc cây. Đổi cách diễn giải các tên tương ứng tạo một song ánh giữa các mô hình logic trước và sau, bảo toàn cả suy ra khẳng định lẫn suy ra phủ định. Không cần giả thiết các tên cá thể khác nhau chỉ các đối tượng khác nhau. Không gộp hai tên thành một.

1. [predict.py](../paoat/predict.py) chuẩn hóa tên theo loại. [features.py](../paoat/features.py) mã hóa tiền tố, giữ ID gốc để nhận ra hai vị trí có cùng tên. Bốn kênh V3 mô tả khoảng cách đồ thị, quan hệ có hướng, loại token và cấu trúc tiên đề. Hai kênh đầu vốn đã có mã cho cùng ký hiệu.
2. Trong [model.py](../paoat/model.py), `id` dùng bảng 108 vector. `shared` và `bound` dùng 15 vector gồm 12 token cố định và ba vector cho lớp, cá thể, quan hệ. Khởi tạo bằng các hàng tương ứng của bảng ban đầu để giữ cùng trạng thái sinh số ngẫu nhiên cho các lớp sau. Không dùng giá trị số ID làm đặc trưng liên tục.
3. Với `bound`, đặt Mᵢⱼ = 1 khi i ≠ j và hai vị trí mang cùng tên hợp lệ, kể cả trong truy vấn. Các vị trí khác nhận 0. Tính Wᵢⱼ = Mᵢⱼ / max(1, Σₖ Mᵢₖ). Trước mỗi khối ℓ, cập nhật **H ← H + gℓ W LayerNorm(H)** với gℓ là hệ số vô hướng học được, khởi tạo bằng 1. Vị trí đơn lẻ, toán tử, bottom và padding không nhận thông điệp. Khối đầu chia sẻ ngữ cảnh vị trí, các khối sau chia sẻ biểu diễn đã qua attention. Chi phí lưu W tăng theo bình phương chiều dài chuỗi.
4. Khi đổi tên, loại token, W và các kênh V3 không đổi. Chế độ `set` đặt lại vị trí tại mỗi tiên đề, tránh xếp thứ tự theo tên như `canonical`. Nếu hoán vị cả tiên đề, W và bias đổi tương ứng ở cả hai trục. Các khối attention chuyển các hàng theo cùng hoán vị, còn vị trí đọc lớp trong truy vấn được giữ cố định. Ở chế độ đánh giá, logits do đó bất biến trong số học chính xác. C1 xáo trộn theo mã băm tên nên bị loại khỏi hai chế độ mới.
5. Đọc token lớp được hỏi, tính ba logits, softmax rồi lấy nhãn có điểm cao nhất. Không dùng HermiT để sửa dự đoán. Giới hạn đầu vào vẫn là 64 lớp, 16 cá thể, 16 quan hệ và 512 token. Chưa kiểm chứng tổng quát hóa ra ngoài giới hạn này.

## 3. Giao thức so sánh

Giữ nguyên [smoke.jsonl](../data/generated/smoke.jsonl), SHA-256 `cce50c185d18394993ed7c1d54d154954e3063a6c712455707d6102d96139477`. Trong 240 câu, **144 dùng cập nhật trọng số**, 36 dev chọn epoch có macro-F1 cao nhất, 36 deep-dev và 24 câu thuộc 12 cặp tối thiểu dùng chẩn đoán. Không có test độc lập. Mỗi ontology gốc chỉ thuộc một tập.

V3 tiny có hai khối, chiều 64, bốn đầu attention, dropout 0,1. Dùng AdamW, learning rate 0,0005, cross-entropy, clip chuẩn gradient ở 1, batch 16, seed 42/43/44, GPU RTX 3060. So sánh chính dùng hai epoch tương ứng 18 bước cập nhật. Dùng lại các checkpoint cũ cho hai hàng đầu. Giữ `readout=class` ở cả bốn hàng. Đối chứng `set-id` tách thay đổi về thứ tự. So sánh `set-shared` với `set-bound` tách phần truyền thông tin mới.

[Chương trình Giai đoạn 5](evidence_dependency.py) chạy trên CPU với seed 2026. HermiT xác minh 1.448 biến đổi train, 365 dev, 364 deep-dev và 180 pairs, tổng 2.357 trên mỗi checkpoint. [Mã so sánh](compare_symbols.py) kiểm tra mã băm checkpoint, dữ liệu và đối chiếu chuỗi can thiệp cùng nhãn HermiT giữa các cấu hình. Các lượt dùng chung câu và ontology. Không coi chúng là quan sát độc lập.

## 4. Kết quả chính

| Cấu hình | Tham số | F1 dev | Deep 42 | Deep 43 | Deep 44 | F1 deep trung bình | Đổi dự đoán khi đổi tên, mọi tập |
|---|---:|---:|---:|---:|---:|---:|---:|
| canonical-id | 141.259 | 39,98% | 35,89% | 27,93% | 46,75% | 36,86% | 945/2.880 |
| set-id | 141.263 | 39,02% | 33,01% | 27,93% | 40,91% | 33,95% | 958/2.880 |
| set-shared | 135.311 | 16,67% | 16,67% | 16,67% | 16,67% | 16,67% | 0/2.880 |
| set-bound | 135.313 | 27,31% | 35,19% | 22,10% | 29,11% | 28,80% | 0/2.880 |

Mỗi cấu hình có 240 câu × 4 kiểu đổi tên × 3 seed. Độ lệch xác suất lớn nhất giữa hai vế của phép đổi tên ở cả hai biến thể mới là 8,94 × 10⁻⁸. Kiểm tra thêm đảo thứ tự và năm lần xáo trộn tiên đề cho mỗi câu không làm đổi nhãn ở bất kỳ checkpoint mới nào. Sai lệch xác suất tối đa là 1,49 × 10⁻⁷. Xem [kết quả thứ tự](../runs/evidence_phase51/order.json).

### Sáu phép kiểm tra trên deep-dev

Mỗi ô mô hình ghi **số lượt đổi dự đoán / số lượt đúng cả hai vế**. Cột N là tổng số lượt mỗi cấu hình qua ba seed. Đổi dự đoán chỉ có ích khi nhãn logic thay đổi và dự đoán mới đúng.

| Phép thử | N | HermiT đổi | canonical-id | set-id | set-shared | set-bound |
|---|---:|---:|---:|---:|---:|---:|
| Bỏ bằng chứng thiết yếu | 144 | 144 | 1 / 0 | 1 / 0 | 0 / 0 | 1 / 0 |
| Bỏ tiên đề đối chứng | 180 | 0 | 0 / 74 | 0 / 69 | 0 / 48 | 1 / 61 |
| Thêm bằng chứng | 72 | 72 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Đổi toán tử | 192 | 84 | 0 / 41 | 1 / 38 | 0 / 36 | 1 / 37 |
| Đổi tên | 432 | 0 | 154 / 99 | 154 / 93 | 0 / 144 | 0 / 148 |
| Tách một quy tắc thành hai qua lớp mới | 72 | 0 | 0 / 33 | 1 / 31 | 0 / 12 | 8 / 22 |

- **Đổi tên.** Trên 108 lượt mỗi kiểu, canonical-id đổi nhãn 79 lần khi đổi lớp hỏi, 0 khi đổi cá thể hỏi, 3 khi đổi ngữ cảnh và 72 khi đổi toàn bộ. Set-bound có 0 ở cả bốn kiểu. Riêng đổi lớp hỏi, số lượt đúng cả hai tăng từ 7 lên 37. Còn 71 lượt vẫn sai ở cả hai vế.
- **Suy luận.** Trên 300 lượt HermiT đổi nhãn, canonical-id trả lời đúng ban đầu 119 lượt, set-bound đúng ban đầu 99 lượt. Không lượt nào trong hai nhóm chuyển sang đúng kết luận mới. Trong 138 bộ ba ghép theo loại và độ dài tiên đề bị bỏ, set-bound đổi dự đoán một lần khi bỏ bằng chứng và một lần khi bỏ đối chứng. Không bộ ba nào đúng trọn vẹn. Tất cả cấu hình đều đúng 0/36 cặp tối thiểu tính qua ba seed.
- **Dự đoán một nhãn.** Trên deep-dev, shared luôn đoán unknown cho seed 42 và 44, contradicted cho seed 43. Bound dự đoán lần lượt 3, 2 và 2 nhãn khác nhau. Truyền thông tin giúp tăng 12,13 điểm macro-F1 so với shared nhưng vẫn thấp hơn set-id 5,15 điểm. Khi thay một quy tắc bằng hai bước tương đương trên chữ ký cũ, bound còn đổi dự đoán sai mục tiêu ổn định ở 8/72 lượt.

Xem [so sánh theo seed](../runs/evidence_phase51/comparison.json), [thống kê đầy đủ](../runs/evidence_phase51/summary.json), [từng quyết định](../runs/evidence_phase51/decisions.jsonl) và [định nghĩa phép thử](EVIDENCE_DEPENDENCY.md).

## 5. Kiểm tra bổ sung với tối đa 20 epoch

Sau khi thấy shared chỉ dự đoán một nhãn ở hai epoch, chạy lại cả bốn cấu hình từ đầu với cùng ba seed, tối đa 180 bước mỗi lần. Vẫn chọn checkpoint theo dev. Đây là phân tích thăm dò trên cùng tập chẩn đoán, không dùng để thay thế so sánh chính. Sáu phép thử dùng cùng danh sách chỉnh sửa như phần 4.

| Cấu hình | Epoch được chọn theo seed 42, 43, 44 | F1 dev | F1 deep | Đổi tên gây đổi nhãn, mọi tập | Đúng cả hai khi cần đổi kết luận | Đúng bộ ba |
|---|---|---:|---:|---:|---:|---:|
| canonical-id | 9, 4, 2 | 42,85% | 34,43% | 974/2.880 | 0/300 | 0/138 |
| set-id | 9, 17, 2 | 42,53% | 35,75% | 1.025/2.880 | 0/300 | 0/138 |
| set-shared | 12, 17, 7 | 22,07% | 21,81% | 0/2.880 | 4/300 | 1/138 |
| set-bound | 1, 6, 8 | 31,02% | 29,33% | 0/2.880 | 1/300 | 1/138 |

Với bound, lượt đúng cả hai đến từ bỏ quy tắc thiết yếu. Với shared, hai lượt đến từ bỏ quy tắc và hai từ đổi toán tử, đồng thời mô hình đổi dự đoán ở 11/180 lượt bỏ đối chứng. Tất cả cấu hình vẫn đạt 0/36 cặp tối thiểu. Các con số rất nhỏ và phụ thuộc lẫn nhau. Chưa đủ căn cứ để khẳng định mô hình phân biệt được bằng chứng thiết yếu. Xem [bảng tổng hợp 20 epoch](../runs/evidence_phase51_long/comparison.json) và [kết quả sáu phép thử](../runs/evidence_phase51_long/summary.json).

## 6. Hướng nghiên cứu tiếp theo

Giữ hai tiêu chí tách biệt. Mô hình cần ổn định trước đổi tên và phải thay đổi **đúng hướng** khi bằng chứng thay đổi. Chỉ tiêu đầu đã đạt trên smoke. Chỉ tiêu thứ hai vẫn là vấn đề chính.

Ở giai đoạn 5.2, nên kiểm tra giả thuyết huấn luyện phản thực kết hợp giám sát bằng chứng giúp phân biệt tiên đề cần thiết với đối chứng. Trước khi triển khai, khảo sát các công trình về hai mục tiêu này. Dùng thiết kế 2 × 2 trên cùng nền bound, lần lượt bật hoặc tắt từng mục tiêu. Chỉ tạo biến thể học từ train và xác minh bằng HermiT. Không coi mọi tiên đề trong một lời giải là thiết yếu khi còn lời giải khác. Khi đánh giá, báo cáo cả cặp đúng, bộ ba đúng, độ ổn định đổi tên và macro-F1. Cần tập kiểm tra độc lập do người dùng chọn trước khi kết luận về tổng quát hóa. Chưa áp dụng RL trong giai đoạn 5.1.

## 7. Chạy lại trong PowerShell

Tại thư mục dự án, có thể đối chiếu các kết quả đã lưu mà không huấn luyện.

~~~powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m pytest -q
& $python -m paoat predict examples/tom.json runs/phase51/V3-tiny-42-set-class-bound/best.pt
& $python -m experiments.compare_symbols runs/evidence_phase5 runs/evidence_controls runs/evidence_phase51 --out runs/evidence_phase51/comparison.json
& $python -m experiments.compare_symbols runs/evidence_phase51_long --out runs/evidence_phase51_long/comparison.json
~~~

Để huấn luyện lại cả bốn cấu hình trong thư mục mới, đặt `$epochs` bằng 2 cho so sánh chính hoặc 20 cho kiểm tra bổ sung. Các lệnh sau dùng lại tệp dữ liệu gốc. Phần kiểm tra thứ tự áp dụng cho hai biến thể mới.

~~~powershell
$python = ".\.venv\Scripts\python.exe"
$epochs = 2
$out = "runs/recheck-51-$epochs"
if (Test-Path $out) { throw "Choose a new output directory" }
foreach ($spec in "canonical-id", "set-id", "set-shared", "set-bound") {
    $order, $mode = $spec -split "-"
    foreach ($seed in 42,43,44) {
        & $python -m paoat train --versions V3 --preset tiny --order $order --symbols $mode --readout class --epochs $epochs --batch-size 16 --seed $seed --out $out
        if ($LASTEXITCODE -ne 0) { throw "Training failed" }
    }
}
$models = Get-ChildItem $out -Directory | ForEach-Object { "$out/$($_.Name)/best.pt" }
& $python -m experiments.evidence_dependency @models --out "$out/evidence"
if ($LASTEXITCODE -ne 0) { throw "Evaluation failed" }
& $python -m experiments.compare_symbols "$out/evidence" --out "$out/evidence/comparison.json"
$newModels = $models | Where-Object { $_ -match 'class-(bound|shared)/' }
& $python -m experiments.axiom_order @newModels --shuffles 5 --out "$out/evidence/order.json"
~~~

[Kiểm thử](../tests/test_symbols.py) bao gồm đổi tên đồng thời ở ba loại ký hiệu, đổi thứ tự, padding, ký hiệu chỉ xuất hiện một lần, gradient, khởi tạo theo seed và nạp lại checkpoint. Một kiểm thử cô lập cơ chế ghép ký hiệu bằng V0, bỏ toàn bộ kênh bias cấu trúc. Khi đổi tên ở riêng một vị trí làm đứt liên kết với truy vấn, bound có thể cho logits khác ngay cả khi shared không phân biệt hai đầu vào. Đây là kiểm tra khả năng biểu diễn, không khẳng định mô hình dự đoán đúng nhãn logic.

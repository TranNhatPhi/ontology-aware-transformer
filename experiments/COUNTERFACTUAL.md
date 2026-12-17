# Giai đoạn 5.2.1 · Dữ liệu phản thực và huấn luyện đối chứng

**Kết luận.** Từ 144 câu train, HermiT xác minh được 278 bộ ba. Sau khi cách ly hai ontology trùng cấu trúc với dev, còn 138 câu gốc và 267 bộ ba để học. Trong 300 lượt deep-dev có thay đổi nhãn, loss theo cặp chỉ giúp mô hình đúng cả hai vế một lần. Chưa có bằng chứng thuyết phục rằng mô hình đã biết dùng đúng tiên đề.

## Cơ sở nghiên cứu

| Tài liệu | Cách vận dụng và giới hạn |
|---|---|
| [Baader và Peñaloza, Axiom Pinpointing in General Tableaux](https://doi.org/10.1093/logcom/exn058) và [Chen và cộng sự, Union and Intersection of All Justifications](https://2022.eswc-conferences.org/wp-content/uploads/2022/05/paper_47_Chen_et_al.pdf) | Một tập giải thích tối tiểu có thể chỉ là một trong nhiều cách suy ra cùng kết luận. Dùng phép xóa đơn trên toàn ontology để kiểm tra tính thiết yếu. Không gán nhãn cho tiên đề chỉ dựa vào trường justifications. |
| [Kaushik và cộng sự, ICLR 2020](https://arxiv.org/abs/1909.12434) và [nghiên cứu tiếp theo tại ICLR 2021](https://arxiv.org/abs/2010.02114) | Giữ nguyên truy vấn, chỉ sửa một tiên đề, học cả mẫu gốc và mẫu chỉnh sửa. Hạn chế thay đổi phụ có thể tiết lộ nhãn. Ở đây HermiT thay con người kiểm tra kết luận. |
| [ProofWriter, Findings ACL 2021](https://aclanthology.org/2021.findings-acl.317/) | Giữ ba nhãn theo giả định thế giới mở. Các quy tắc trong ProofWriter và ngữ nghĩa ALC có phạm vi khác nhau. |
| [PairCFR, ACL 2024](https://aclanthology.org/2024.acl-long.646/) | Bài báo kết hợp cross-entropy với học tương phản trên biểu diễn. Thử nghiệm PA-OAT dùng biên chênh lệch logits giữa phản thực và đối chứng. Đây là giả thuyết riêng, chưa tái lập PairCFR. |
| [Contrast Sets, Findings EMNLP 2020](https://aclanthology.org/2020.findings-emnlp.117/) và [ERASER, ACL 2020](https://aclanthology.org/2020.acl-main.408/) | Đánh giá đồng thời bản gốc và can thiệp. Việc một lời giải có vẻ hợp lý chưa chứng minh dự đoán phụ thuộc vào lời giải đó. Bài này kiểm tra hành vi của bộ phân loại, chưa đánh giá một đầu mô hình sinh lời giải. |

## Điều kiện logic

Theo [ngữ nghĩa trực tiếp OWL 2](https://www.w3.org/TR/owl2-direct-semantics/), xét ontology nhất quán K và câu hỏi q. Nếu K cùng phủ định q mất nhất quán thì nhãn là entailed. Nếu K cùng q mất nhất quán thì nhãn là contradicted. Nếu cả hai nhất quán thì nhãn là unknown. [Bộ suy luận](../paoat/reasoner.py) kiểm tra tính nhất quán trước khi xét hai khả năng.

- **Xóa.** Vì ALC đơn điệu, xóa tiên đề chỉ có thể làm mất một kết luận đã có. Entailed hoặc contradicted có thể chuyển thành unknown, không đảo trực tiếp sang cực kia. Với unknown, xóa không tạo ra kết luận mới.
- **Thêm.** Với unknown, thử thêm một dữ kiện lớp hoặc quan hệ liên quan đến cá thể hỏi, không khẳng định trực tiếp câu hỏi hay phủ định của nó. Loại ứng viên mất nhất quán. Lỗi suy luận khác dừng quy trình.
- **Đối chứng.** Một bộ ba gồm bản gốc O, phản thực F có nhãn đổi và đối chứng C giữ nhãn cũ. F và C dùng cùng thao tác, cùng toán tử gốc và số token của tiên đề. Chỉ khác một tiên đề so với O. Một tiên đề bỏ được khi xét q vẫn có thể hữu ích trong một chứng minh khác.

[Trình sinh](build_counterfactual.py) dùng seed 521. Mỗi câu có tối đa hai bộ ba, phân theo quy tắc và dữ kiện nếu đã có kết luận, hoặc theo hai cực cần đạt nếu unknown. Mỗi đối chứng chỉ ghép một lần trong một câu. Ưu tiên entailed trước contradicted khi ghép phép thêm. Có 96 đề xuất thêm gây mất nhất quán và 10 trường hợp không ghép được nhánh contradicted. Kết quả phụ thuộc không gian ứng viên và thứ tự ghép.

## Dữ liệu và rò rỉ

| Loại chỉnh sửa | Trước cách ly | Đưa vào học |
|---|---:|---:|
| Xóa quy tắc thiết yếu | 96 | 92 |
| Xóa dữ kiện thiết yếu | 96 | 92 |
| Thêm dữ kiện để suy ra khẳng định | 48 | 46 |
| Thêm dữ kiện để suy ra phủ định | 38 | 37 |
| **Tổng bộ ba** | **278** | **267** |

SHA-256 của smoke.jsonl trước và sau trùng với giai đoạn 5.1, `cce50c185d18394993ed7c1d54d154954e3063a6c712455707d6102d96139477`. Không ghi vào tệp gốc. Dev có 36 câu, deep-dev 36 câu và pairs 24 câu như cũ.

Kiểm tra ID và nội dung sắp xếp bằng [data.load](../paoat/data.py) chưa bắt được các bản sao sau đổi tên. Do đó, mã dựng đồ thị có hướng cho từng ontology với nút riêng theo loại ký hiệu, toán tử và vị trí đối số. Các lần xuất hiện của cùng tên dùng chung nút. Sau khi lọc theo khung cú pháp, NetworkX kiểm tra đẳng cấu chính xác, bỏ qua tên trong mỗi loại và thứ tự các tiên đề cấp cao nhất.

| Nhóm train bị cách ly | Nhóm dev tương ứng | Chỉ số câu train từ 0 |
|---|---|---|
| 42-train-6 | 42-dev-2 | 18, 19, 20 |
| 42-train-18 | 42-dev-0 | 54, 55, 56 |

Cả sáu truy vấn cũng trùng khi đưa truy vấn vào đồ thị. Cách ly cả nhóm và 11 bộ ba liên quan trong mọi nhánh. Điều này cũng làm giảm độ tin cậy của điểm dev dùng chọn checkpoint cũ ở giai đoạn 5.1. Không so trực tiếp hai giai đoạn như cùng một tập huấn luyện.

[Kiểm toán](audit_counterfactual.py) gọi lại HermiT trên 144 bản gốc, 278 phản thực và 278 đối chứng. Không còn xung đột với ontology gốc của các tập giữ lại trong 672 đầu vào train sau cách ly. Phép kiểm tra không bao phủ mọi tương đương logic, chẳng hạn hoán đổi hai toán hạng của phép giao. Các tập vẫn dùng chung họ mẫu tổng hợp.

- [Manifest](../runs/phase521/dataset/manifest.json) ghi số lượng, mã băm và các trường hợp bị loại.
- [train.jsonl](../runs/phase521/dataset/train.jsonl) lưu chỉ số nguồn và phép sửa. [triplets.jsonl](../runs/phase521/dataset/triplets.jsonl) chứa cả ba ontology đã dựng, truy vấn và nhãn, mỗi dòng một bộ ba.
- [quarantine.jsonl](../runs/phase521/dataset/quarantine.jsonl) chỉ dùng kiểm toán. [audit.json](../runs/phase521/dataset/audit.json) ghi kết quả kiểm tra lại.

## Loss và đối chứng

Với g là nhãn ban đầu, h là nhãn mới, đặt s(X) = z_g(X) − z_h(X) trên logits. Dùng cùng bộ phân loại cho cả ba đầu vào. Loss của nhánh paired là

```text
L = CE_cân_bằng(O, F, C)
  + 0,25 × max(0, 0,5 − [s(C) − s(F)])
  + 0,10 × JS(p(O), p(C))
```

Thành phần biên khuyến khích đối chứng thiên về nhãn g hơn phản thực. JS là phân kỳ Jensen–Shannon để giữ phân phối dự đoán của đối chứng gần bản gốc. Cross-entropy có trọng số N/(3 nᵧ), tính từ số lần xuất hiện từng nhãn trong epoch. Nhãn, vị trí sửa và metadata không phải đầu vào Transformer.

- **original** dùng ba bản sao của câu gốc để khớp số lượt xử lý và số bước cập nhật. Dropout hoạt động khi học.
- **augmented** dùng O, F, C với cross-entropy cân bằng. Tác động so với original gồm cả thay đổi dữ liệu và trọng số lớp do phân bố nhãn.
- **paired** dùng cùng bộ ba và trọng số với augmented, thêm hai thành phần loss. Chưa tách riêng đóng góp của từng thành phần.

[Chương trình huấn luyện](train_counterfactual.py) dùng V3 tiny, set, class, bound trên CUDA. Seed 42, 43, 44. Mỗi epoch lấy một bộ ba cho mỗi câu gốc và luân phiên hai biến thể nếu có. Mỗi nhánh có 414 lượt xử lý mỗi epoch, batch 16 câu gốc, 20 epoch, 180 bước AdamW với learning rate 0,0005. Chọn checkpoint theo macro-F1 dev, giữ epoch sớm nhất khi hòa. Không dùng deep-dev hoặc pairs để chọn.

## Kết quả

| Nhánh | Epoch chọn theo seed | F1 dev | Deep 42 | Deep 43 | Deep 44 | F1 deep trung bình | Đúng cặp đổi nhãn | Đúng bộ ba xóa |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| original | 4, 10, 5 | 25,91% | 29,00% | 24,90% | 27,88% | 27,26% | 0/300 | 0/138 |
| augmented | 1, 20, 15 | 24,62% | 24,90% | 27,98% | 30,54% | 27,81% | 0/300 | 0/138 |
| paired | 4, 10, 6 | 30,06% | 34,75% | 16,67% | 31,72% | 27,71% | 1/300 | 1/138 |

Có 36 câu thuộc 12 ontology deep-dev. 300 lượt đổi nhãn gồm 144 phép xóa, 72 phép thêm và 84 phép đổi toán tử qua ba seed. Các lượt phụ thuộc lẫn nhau. 138 bộ ba đánh giá là 46 đối chứng xóa ghép được mỗi seed, khác với 138 câu gốc dùng học.

### Sáu phép thử trên deep-dev

Mỗi ô mô hình ghi số lần đổi dự đoán / số lần đúng cả hai vế. Đổi dự đoán chỉ có ích khi nhãn chuẩn thay đổi và dự đoán mới đúng.

| Can thiệp | Lượt | original | augmented | paired |
|---|---:|---:|---:|---:|
| Xóa thiết yếu | 144 | 6 / 0 | 2 / 0 | 6 / 1 |
| Xóa đối chứng | 180 | 3 / 60 | 3 / 58 | 4 / 69 |
| Thêm dữ kiện | 72 | 0 / 0 | 0 / 0 | 0 / 0 |
| Thay toán tử | 192 | 2 / 36 | 0 / 34 | 2 / 38 |
| Đổi tên | 432 | 0 / 144 | 0 / 136 | 0 / 152 |
| Tách quy tắc | 72 | 7 / 24 | 8 / 25 | 5 / 31 |

Trên cả bốn tập, không nhánh nào đổi dự đoán trong 2.880 lượt đổi tên mỗi nhánh. Ở bộ pairs, original và augmented đạt 0/36 cặp đúng, paired đạt 6/36. Cả sáu thành công đều đến từ seed 44 ở nhóm giao/hợp. Không seed nào giải đúng cả hai vế nhóm lượng từ.

**Kiểm tra trường hợp duy nhất đúng khi đổi kết luận.** Seed 43 của paired dự đoán entailed cho cả 36 câu deep-dev gốc. Ở câu chỉ số 19 thuộc 42-deep-dev-6, bỏ quy tắc chỉ số 14 khiến truy vấn E44(i15) chuyển từ entailed sang unknown. Xác suất unknown tăng từ 0,368 lên 0,450. Đây cũng là bộ ba đúng duy nhất. Không có sự lặp lại giữa các seed.

Ưu tiên tiếp theo là kiểm tra khả năng khớp một nhóm nhỏ bộ ba train, đo riêng từng thành phần loss và đối chứng chỉ dùng thống kê token trước khi tăng quy mô hoặc thêm đầu giám sát tiên đề. Không suy diễn ưu thế từ chênh lệch dưới một điểm macro-F1 trên tập nhỏ này.

[So sánh](../runs/phase521/evidence/comparison.json) · [Kết quả gốc](../runs/phase521/evidence/summary.json) · [Quyết định từng lượt](../runs/phase521/evidence/decisions.jsonl) · [Checkpoint](../runs/phase521/models/)

## Tái lập trên cùng smoke.jsonl

Chạy trong PowerShell ở thư mục dự án sau khi cài requirements.txt. Dùng thư mục mới để giữ nguyên kết quả. Khi chạy lại mô-đun so sánh, dùng cùng thư mục làm việc với bước đánh giá.

~~~powershell
$python = ".\.venv\Scripts\python.exe"
$root = "runs/cf-$(Get-Date -Format yyyyMMdd-HHmmss)"
& $python -m experiments.build_counterfactual --out "$root/dataset"
& $python -m experiments.audit_counterfactual --dataset "$root/dataset"
& $python -m experiments.train_counterfactual --dataset "$root/dataset" --out "$root/models" --epochs 20 --seeds 42 43 44
$models = foreach ($arm in "original","augmented","paired") {
    foreach ($seed in 42,43,44) { "$root/models/$arm-$seed/best.pt" }
}
& $python -m experiments.evidence_dependency @models --out "$root/evidence"
& $python -m experiments.compare_counterfactual --dataset "$root/dataset" --evidence "$root/evidence"
& $python -m pytest -q
~~~

Đánh giá giai đoạn 5 đọc cả 144 bản gốc của tập train để tái lập báo cáo. Không sử dụng phần train đó để đo khả năng tổng quát hóa. Các tệp runs là sản phẩm chạy cục bộ và được Git bỏ qua.

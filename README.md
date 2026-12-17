![PA-OAT · Ontology-Aware Transformer. Tom là mèo, mèo thuộc lớp thú và lớp thú không giao với lớp chim.](assets/readme/cover.svg)

<p align="center">
  <a href="#bai-toan">Bài toán</a> ·
  <a href="#chay-nhanh">Chạy nhanh</a> ·
  <a href="#kien-truc">Kiến trúc</a> ·
  <a href="#ket-qua">Kết quả</a> ·
  <a href="#tai-lap">Tái lập</a> ·
  <a href="#tai-lieu">Tài liệu</a>
</p>

**PA-OAT** nghiên cứu cách đưa cấu trúc tiên đề của logic mô tả ALC vào cơ chế attention của Transformer. Mục tiêu là kiểm tra xem mô hình có dựa vào đúng bằng chứng khi trả lời câu hỏi về một cá thể hay không.

> **Kết quả chính** · Mô hình `bound` giữ nguyên dự đoán trong cả **2.880 lượt đổi tên**. Tuy nhiên, khi thay đổi bằng chứng buộc kết luận phải đổi, mô hình trả lời đúng cả hai vế ở **0/300 lượt** trên deep-dev sau hai epoch.

<a id="bai-toan"></a>
## Bài toán

[Ví dụ Tom](examples/tom.json) có bốn tiên đề. Tom là mèo. Mọi con mèo đều là thú. Mọi loài thú đều là động vật. Không cá thể nào vừa là chim vừa là thú.

| Truy vấn | Nhãn HermiT | Giải thích |
|---|---|---|
| `Animal(Tom)` | `entailed` | Từ mèo suy ra thú, rồi suy ra động vật. |
| `Bird(Tom)` | `contradicted` | Tom là thú nên không thể là chim. |
| `Grey(Tom)` | `unknown` | Không đủ dữ kiện để khẳng định hay phủ định Tom có màu xám. |

Theo giả định thế giới mở, thiếu dữ kiện không đồng nghĩa với phủ định. Nếu đổi tên `Cat` thành `C1` ở mọi vị trí, ba đáp án trên phải giữ nguyên. Nếu xóa dữ kiện Tom là mèo, cả hai câu hỏi đầu đều chuyển sang `unknown`. Hai thao tác này kiểm tra hai năng lực khác nhau của mô hình.

<details>
<summary><strong>Xem đầu vào JSON và cú pháp tiên đề</strong></summary>

```json
{
  "axioms": [
    ["sub", "Cat", "Mammal"],
    ["sub", "Mammal", "Animal"],
    ["sub", ["and", "Bird", "Mammal"], "bottom"],
    ["isa", "Cat", "Tom"]
  ],
  "query": ["Bird", "Tom"]
}
```

Các biểu thức dùng cú pháp tiền tố. `sub` biểu thị bao hàm lớp, `isa` gán cá thể vào lớp và `edge` nối hai cá thể qua một quan hệ. Biểu thức lớp hỗ trợ `and`, `or`, `not`, `some`, `all` và `bottom`. Truy vấn có dạng `["lớp", "cá thể"]`.

</details>

<a id="chay-nhanh"></a>
## Chạy nhanh

Các lệnh dưới đây dùng **PowerShell, Windows x64 và Python 3.11**. [requirements.txt](requirements.txt) cài PyTorch, Java 21 qua `jdk4py` và HermiT đi kèm Owlready2. Có thể chạy trên CPU.

```powershell
git clone https://github.com/TranNhatPhi/ontology-aware-transformer.git
Set-Location ontology-aware-transformer
py -3.11 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
```

Kiểm tra bộ suy luận và gán nhãn ví dụ Tom. Hai lệnh này chạy được trước khi huấn luyện.

```powershell
& $python -m paoat check
& $python -m paoat label examples/tom.json
```

Kết quả mong đợi lần lượt là `10/10 HermiT checks passed` và `contradicted`. Dùng `& $python -m pytest -q` để chạy [bộ kiểm thử](tests/).

<a id="kien-truc"></a>
## Kiến trúc

![Sơ đồ V3 tiny với bound. Tiên đề và truy vấn đi qua bộ mã hóa, hai khối Transformer và bộ phân loại. HermiT tạo nhãn độc lập để đánh giá.](assets/readme/architecture.svg)

[HermiT](paoat/reasoner.py) xác minh nhãn cho dữ liệu và các phép can thiệp. [Transformer](paoat/model.py) chỉ nhận tiên đề và truy vấn. Khi chạy `predict`, mạng trả về ba điểm softmax mà không gọi HermiT.

| Biến thể | Tín hiệu trong attention |
|---|---|
| **V0** | Transformer cơ sở |
| **V1** | V0 và khoảng cách trên đồ thị đồng xuất hiện |
| **V2** | V1 cùng quan hệ có hướng và loại token |
| **V3** | V2 cùng vai trò đối số và toán tử chung gần nhất trong cây tiên đề |
| **C1** | Đối chứng của V3 với các mã cấu trúc tiên đề được xáo trộn |

Ở V3, chế độ `id` học một vector riêng cho mỗi tên. Chế độ `shared` dùng chung vector theo ba loại ký hiệu gồm lớp, cá thể và quan hệ. Chế độ `bound` còn truyền thông tin giữa những vị trí cùng ký hiệu, kể cả trong truy vấn. Cả hai chế độ mới dùng vị trí cục bộ trong từng tiên đề (`--order set`).

<details>
<summary><strong>Cấu hình huấn luyện và checkpoint cũ</strong></summary>

| Tham số | Lựa chọn |
|---|---|
| `--preset` | `tiny` có 2 khối, chiều ẩn 64. `full` có 6 khối, chiều ẩn 256. Cả hai dùng 4 đầu attention. |
| `--order` | `sequence` giữ thứ tự đầu vào, `canonical` sắp xếp các tiên đề cấp cao nhất, `set` đặt lại vị trí trong mỗi tiên đề. |
| `--readout` | `cls` đọc token CLS theo mặc định. `class` đọc token lớp trong truy vấn. |
| `--symbols` | `id` là mặc định. `shared` và `bound` yêu cầu `set` và không hỗ trợ C1. |
| `--device` | Tự chọn CUDA nếu có, hoặc chỉ định `cpu` hay `cuda`. |

[Quy trình huấn luyện](paoat/train.py) dùng AdamW với tốc độ học 0,0005 và dropout 0,1. Checkpoint cũ thiếu thông tin về ký hiệu được đọc ở chế độ `id`. Dùng `predict --canonical` để sắp xếp tiên đề khi đánh giá checkpoint `sequence`.

</details>

<a id="ket-qua"></a>
## Kết quả thực nghiệm

Thí nghiệm dùng **240 câu hỏi tổng hợp** và ba seed **42, 43, 44**. Mỗi ontology gốc chỉ thuộc một tập. Mô hình học trên 144 câu, chọn checkpoint theo macro-F1 trên 36 câu dev, rồi đánh giá trên 36 câu deep-dev và 12 cặp tối thiểu.

![Macro-F1 trên deep-dev lần lượt là 36,86%, 33,95%, 16,67% và 28,80% cho canonical-id, set-id, set-shared và set-bound. Khi đổi tên lớp, số lần đổi dự đoán tương ứng là 79, 78, 0 và 0 trên 108 lượt.](assets/readme/results.svg)

Biểu đồ dùng V3 tiny, đọc từ lớp truy vấn. Cột bên phải chỉ tính thao tác đổi tên lớp được hỏi trên deep-dev. Con số 2.880 ở đầu trang bao gồm cả bốn kiểu đổi tên trên tất cả các tập và ba seed.

- **Độ ổn định** tăng ở cả `shared` và `bound`. Mỗi seed của `shared` chỉ dự đoán một nhãn trên deep-dev, cho thấy vì sao cần đo cả độ chính xác lẫn độ ổn định.
- **Macro-F1** của `bound` đạt 28,80%, cao hơn `shared` 12,13 điểm phần trăm và thấp hơn `canonical-id` 8,06 điểm.
- **Khả năng dùng bằng chứng** vẫn là câu hỏi mở. Cả bốn cấu hình đều đạt 0/300 lượt đúng cả hai vế khi nhãn logic thay đổi sau hai epoch.

Đây là kết quả chẩn đoán trên dữ liệu sinh theo khuôn. Nhiều lượt cùng xuất phát từ một ontology. Dự án chưa có tập kiểm tra độc lập trên ontology thực. Xem [báo cáo theo seed](experiments/ENTITY_RENAMING.md) và [sáu phép kiểm tra bằng chứng](experiments/EVIDENCE_DEPENDENCY.md).

<a id="tai-lap"></a>
## Tái lập thí nghiệm

Dữ liệu sinh và trọng số không đi kèm bản clone. Các lệnh sau chạy trong cùng phiên PowerShell với phần [Chạy nhanh](#chay-nhanh) và ghi vào thư mục mới để giữ nguyên kết quả trước đó.

### 1. Sinh dữ liệu và huấn luyện một mô hình

```powershell
$out = "runs/demo-$(Get-Date -Format yyyyMMdd-HHmmss)"
$data = "$out/smoke.jsonl"
& $python -m paoat generate --path $data --groups 48 --seed 42
& $python -m paoat train --data $data --out $out --versions V3 --preset tiny --order set --symbols bound --readout class --epochs 2 --batch-size 16 --seed 42
```

### 2. Dự đoán và kiểm tra bằng chứng

```powershell
$ckpt = "$out/V3-tiny-42-set-class-bound/best.pt"
& $python -m paoat predict examples/tom.json $ckpt
& $python -m experiments.axiom_order $ckpt --data $data --out "$out/order.json"
& $python -m experiments.evidence_dependency $ckpt --data $data --out "$out/evidence"
```

| Tệp đầu ra | Nội dung |
|---|---|
| `best.pt` | Trọng số có macro-F1 dev cao nhất, ưu tiên epoch sớm hơn khi hòa |
| `metrics.json` và `predictions.jsonl` | Loss, F1, ma trận nhầm lẫn và dự đoán từng câu |
| `order.json` | Thay đổi dự đoán khi đảo và xáo trộn thứ tự tiên đề |
| `evidence/summary.json` và `evidence/decisions.jsonl` | Thống kê và quyết định trước, sau từng can thiệp |

<details>
<summary><strong>3. Tái lập toàn bộ biểu đồ với bốn cấu hình và ba seed</strong></summary>

Dùng lại `$data` ở bước 1. Đoạn lệnh này huấn luyện 12 checkpoint trong thư mục riêng. HermiT kiểm tra các can thiệp trước khi tổng hợp kết quả.

```powershell
$study = "$out/study"
foreach ($spec in "canonical-id", "set-id", "set-shared", "set-bound") {
    $order, $mode = $spec -split "-"
    foreach ($seed in 42,43,44) {
        & $python -m paoat train --data $data --out $study --versions V3 --preset tiny --order $order --symbols $mode --readout class --epochs 2 --batch-size 16 --seed $seed
        if ($LASTEXITCODE -ne 0) { throw "Training failed" }
    }
}
$models = Get-ChildItem $study -Directory | ForEach-Object { "$study/$($_.Name)/best.pt" }
& $python -m experiments.evidence_dependency @models --data $data --out "$study/evidence"
& $python -m experiments.compare_symbols "$study/evidence" --out "$study/comparison.json"
```

[Chương trình so sánh](experiments/compare_symbols.py) kiểm tra dấu vân tay SHA-256 của dữ liệu, checkpoint và danh sách can thiệp giữa các cấu hình. Các chỉ số trong biểu đồ lấy từ `means.deep` và `deep_strata.rename_class.prediction_changes` của mỗi cấu hình trong `comparison.json`.

</details>

<a id="tai-lieu"></a>
## Tài liệu nghiên cứu

| Tài liệu | Nội dung |
|---|---|
| [PA-OAT từ A đến Z · PDF](PA-OAT-TU-A-DEN-Z.pdf) | Cơ sở lý thuyết và quy trình từ dữ liệu đến đánh giá |
| [Bất biến với thứ tự tiên đề](experiments/BAT_BIEN_TIEN_DE.md) | Ảnh hưởng của vị trí và thứ tự đầu vào |
| [Phụ thuộc vào bằng chứng](experiments/EVIDENCE_DEPENDENCY.md) | Cách chọn can thiệp thiết yếu và đối chứng |
| [Bất biến khi đổi tên](experiments/ENTITY_RENAMING.md) | Khảo sát bài báo, thiết kế embedding và phân tích kết quả |
| [Kế hoạch nghiên cứu ban đầu](PLAN.md) | Giả thuyết và tiêu chí đánh giá đề xuất |

**Phạm vi hỗ trợ** · Bộ mã hóa hiện nhận tối đa 64 tên lớp, 16 cá thể, 16 quan hệ và 512 token. Đầu vào dùng JSON theo cú pháp của dự án. Chưa hỗ trợ nhập tệp OWL tùy ý.

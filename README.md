# PA-OAT

## Giai đoạn 5.1 • Bất biến khi đổi tên ký hiệu

[Khảo sát 5 bài báo, thiết kế, sáu phép thử và kết quả theo seed](experiments/ENTITY_RENAMING.md). Hai chế độ mới `shared` và `bound` dùng vị trí cục bộ trong tiên đề. Chế độ mặc định `id` tiếp tục đọc được các checkpoint cũ.

~~~powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m paoat predict examples/tom.json runs/phase51/V3-tiny-42-set-class-bound/best.pt
~~~

## Giai đoạn 5 • Mô hình có dùng bằng chứng không?

[Báo cáo và hướng dẫn đọc chỉ số](experiments/EVIDENCE_DEPENDENCY.md) so sánh câu trả lời trước và sau khi chỉnh sửa tiên đề. HermiT xác nhận nhãn của bản gốc và từng biến thể trong bộ nhớ. Không huấn luyện lại. Mặc định dùng ba checkpoint V3 tiny canonical-class tại runs/invariance với seed 42, 43, 44 và tệp smoke.jsonl hiện có.

~~~powershell
$python = ".\.venv\Scripts\python.exe"
$out = "runs/evidence-$(Get-Date -Format yyyyMMdd-HHmmss)"
& $python -m experiments.evidence_dependency --out $out
Get-Content "$out/summary.json" -Raw | ConvertFrom-Json | Select-Object -ExpandProperty splits
~~~

Để chấm trọng số khác, thêm đường dẫn tới một hoặc nhiều best.pt sau tên module. Mỗi lần chạy ghi summary.json và decisions.jsonl vào --out. Dùng thư mục mới để giữ số đo cũ.

## Cập nhật về thứ tự tiên đề

Xem [phân tích paper, số liệu và giới hạn](experiments/BAT_BIEN_TIEN_DE.md).
Lệnh train mới mặc định dùng **canonical** để sắp thứ tự các tiên đề cấp cao nhất. Đối số bên trong từng tiên đề được giữ nguyên. Chọn **set** để dùng vị trí cục bộ, hoặc **sequence** để tái lập cách huấn luyện trước. Checkpoint mới lưu cấu hình. Với checkpoint cũ, predict giữ cách đọc trước đây trừ khi chỉ định --canonical.

~~~powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m paoat predict examples/tom.json runs/V3-tiny-42/best.pt --canonical
$out = "runs/replay-$(Get-Date -Format yyyyMMdd-HHmmss)"
& $python -m paoat train --out $out --versions V3 --order canonical --readout class
$ckpt = "$out/V3-tiny-42-canonical-class/best.pt"
& $python -m paoat predict examples/tom.json $ckpt
& $python -m experiments.axiom_order $ckpt --out "$out/audit.json"
~~~

Mặc định readout là cls. Chọn class để phân loại từ token lớp được hỏi ở vị trí 2. Tên thư mục thêm hậu tố -canonical hoặc -set theo chế độ, sau đó thêm -class nếu đọc từ token lớp. Ví dụ cũ dùng đường dẫn không hậu tố cho checkpoint sequence với CLS.

Bản khởi đầu của dự án trong [PLAN.md](PLAN.md). Dùng HermiT để kiểm tra câu hỏi về cá thể, sinh dữ liệu ALC tổng hợp, huấn luyện Transformer và so sánh V0, V1, V2, V3, C1. Kết quả chạy thử chỉ dùng để kiểm tra phần mềm.

## Chạy ngay trên máy này

Mở PowerShell ở `C:\OAT-ontology`. Môi trường `.venv` đã có Java 21 cục bộ và dùng PyTorch CUDA có sẵn của máy.

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m paoat check
& $python -m paoat label examples/tom.json
& $python -m pytest -q
```

Lệnh đầu phải báo `10/10 HermiT checks passed`. Lệnh thứ hai hỏi Tom có phải chim không. HermiT trả lời `contradicted` vì Tom là mèo, mèo là thú và chim loại trừ thú. Đổi `Bird` trong trường `query` thành `Animal` để nhận `entailed`, hoặc `Grey` để nhận `unknown`.

Để so sánh với **dự đoán của mô hình** đã lưu, chạy lệnh sau. Điểm softmax chỉ phản ánh dự đoán của checkpoint, không chứng minh kết luận.

```powershell
& $python -m paoat predict examples/tom.json runs/V3-tiny-42/best.pt
```

## Tạo dữ liệu và huấn luyện lại

Hai lệnh sau tạo lại dữ liệu mặc định và ghi lại kết quả tương ứng trong `runs/`. Chọn `--path`, `--data` và `--out` riêng khi cần giữ các lần chạy cũ.

```powershell
& $python -m paoat generate --groups 48 --seed 42
& $python -m paoat train --epochs 2 --batch-size 16 --seed 42
```

Mặc định dùng CUDA khi có GPU tương thích, có thể chọn `--device cpu`. Cấu hình `tiny` có 2 lớp, 4 head, chiều ẩn 64. Cấu hình `full` có 6 lớp, 4 head, chiều ẩn 256 và FFN 1024.

```powershell
& $python -m paoat train --versions V3 --preset full --epochs 1 --device cuda
```

Mỗi thư mục `runs/<phiên bản>-<cấu hình>-<seed>/` có ba tệp.

- `best.pt` lưu checkpoint có macro-F1 cao nhất trên dev. Khi hòa điểm, giữ epoch sớm nhất.
- `metrics.json` ghi số tham số, SHA-256 của dữ liệu, loss, F1 và ma trận nhầm lẫn. Hàng là nhãn thật, cột là nhãn dự đoán.
- `predictions.jsonl` chứa từng dự đoán trên dev, deep-dev và pairs.

## Thiết lập ở máy khác

Dùng Python 3.11 trên Windows x64. Tạo môi trường riêng rồi cài các thư viện. Muốn tái sử dụng bản PyTorch CUDA đã cài ở Python gốc như trên máy hiện tại, thêm `--system-site-packages` vào lệnh tạo môi trường.

```powershell
python -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python -m paoat check
```

## Dữ liệu và định nghĩa

Xem [ví dụ Tom](examples/tom.json). Mỗi tiên đề là một danh sách theo thứ tự tiền tố. `sub` biểu thị bao hàm, `isa` là dữ kiện lớp và `edge` là quan hệ giữa hai cá thể. Biểu thức lớp hỗ trợ `and`, `or`, `not`, `some`, `all` và `bottom` (lớp rỗng). Câu hỏi có dạng `["tên lớp", "cá thể"]`.

- [reasoner.py](paoat/reasoner.py) khởi động một JVM trong mỗi tiến trình gán nhãn. JPype gọi OWL API và HermiT từ JAR kèm Owlready2. Ontology gốc phải nhất quán. Nếu thêm phủ định làm mất nhất quán, nhãn là Entailed. Nếu thêm khẳng định làm mất nhất quán, nhãn là Contradicted. Nếu cả hai vẫn nhất quán, nhãn là Unknown. Lỗi suy luận dừng quá trình.
- [data.py](paoat/data.py) sinh ba câu hỏi trên mỗi ontology, mỗi nhãn một câu. Mỗi lớp đích có một nhánh khẳng định và một nhánh phủ định. Thay dữ kiện về cá thể đang hỏi bằng dữ kiện về cá thể khác sẽ vô hiệu hóa một nhánh. HermiT kiểm tra lại từng đáp án. Độ sâu và lời giải lấy từ cấu trúc đã sinh, chỉ áp dụng cho họ mẫu này. Unknown lưu độ sâu tham chiếu riêng.
- [features.py](paoat/features.py) mã hóa chuỗi tiền tố cùng bốn ma trận cho từng cặp token. Đồ thị nối các tên cùng xuất hiện trong một tiên đề. Quan hệ có hướng phân biệt bao hàm, dữ kiện lớp và cạnh. Loại token phân biệt lớp, cá thể, quan hệ và ký hiệu. Axiom bias dùng vai trò của hai token và toán tử chung gần nhất. Cặp khác tiên đề nhận mã 0. Mô hình chỉ nhận tiên đề và câu hỏi.
- [model.py](paoat/model.py) triển khai V0 cơ sở, V1 thêm đồ thị, V2 thêm quan hệ và loại token, V3 thêm axiom bias. C1 giữ số tham số của V3 và xáo toàn bộ mã axiom bias, kể cả mã 0, cố định theo ontology.
- [train.py](paoat/train.py) dùng AdamW, learning rate 0,0005 và dropout 0,1. Mỗi cặp tối thiểu chỉ được tính đúng nếu trả lời đúng cả hai vế.

## Phạm vi lần chạy thử

Tệp `data/generated/smoke.jsonl` có 144 câu train và 36 câu dev ở độ sâu 3–4, 36 câu deep-dev ở độ sâu 5–7 và 12 cặp tối thiểu riêng. Mỗi ontology gốc chỉ thuộc một tập. Hai loại cặp kiểm tra phép giao với hợp và lượng từ tồn tại với phổ quát. Không dùng deep-dev để chọn checkpoint.

Đây là dữ liệu theo khuôn. Cặp tối thiểu dùng ít tiên đề hơn tập huấn luyện. Chưa kiểm tra đầy đủ các lối tắt bằng mô hình chỉ đọc câu hỏi hoặc đếm token. Đầu vào mạng giới hạn 64 tên lớp, 16 cá thể, 16 quan hệ và 512 token. HermiT có thể nhận tên tự do qua JSON. Chưa có trình nhập tệp OWL tùy ý.

Trước khi xét Cổng 1, cần mở rộng D1, kiểm tra rò rỉ, chạy pilot với 3 seed và tính khoảng tin cậy theo seed và ontology. Tập deep-test độc lập, dữ liệu DELTA_D, ontology thật, V4–V6 và phần xếp hạng tiên đề thuộc các giai đoạn sau.

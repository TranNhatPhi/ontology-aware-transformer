# PA-OAT 5.2.5 · Phản thực giữ nguyên vai trò của cá thể

**Kết quả chính** — Khi đổi liên kết nhưng giữ số lần mỗi cá thể xuất hiện ở từng vị trí đối số, cả sáu cấu hình đều đúng **0/96 bộ ba**. Trên 32 truy vấn từ 12 ontology deep-dev, không checkpoint nào đổi nhãn dự đoán sau can thiệp cần đổi kết luận. Hiện chưa có bằng chứng rằng cách tạo phản thực này đủ để PA-OAT V3 tiny học phụ thuộc logic với ngân sách đã thử.

[Thiết kế trước đó](QUERY_READOUT.md) · [Dữ liệu và độ phủ](../runs/phase525/dataset/manifest.json) · [Kiểm toán HermiT](../runs/phase525/dataset/audit.json) · [Kết quả theo seed](../runs/phase525/evidence/comparison.json)

## 1. Cơ sở và câu hỏi nghiên cứu

- [Carstens và Kleer, APPROX/RANDOM 2018](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.APPROX-RANDOM.2018.36) mô tả phép đổi hai cạnh duy trì dãy bậc. Ở đây, ta hoán đổi hai tên cá thể trong cùng loại vị trí. Mục tiêu là kiểm soát một dấu hiệu thống kê. Không có giả định lấy mẫu đều các ontology hay bảo toàn ngữ nghĩa.
- [Min và cộng sự, ACL 2020](https://aclanthology.org/2020.acl-main.212/) nghiên cứu tăng cường dữ liệu bằng đảo chủ ngữ và tân ngữ trong NLI. PA-OAT kiểm tra khả năng phân biệt liên kết ngay cả khi số lần làm chủ thể và đối tượng đều được giữ nguyên.
- [Gardner và cộng sự, Findings EMNLP 2020](https://aclanthology.org/2020.findings-emnlp.117/) dùng các ví dụ gần nhau để khảo sát quyết định của mô hình. Ở đây, mỗi câu gốc O có một phản thực F đổi nhãn và một đối chứng C giữ nhãn. Tiêu chí chính yêu cầu đúng đồng thời O, F và C.
- Theo [OWL 2 Direct Semantics](https://www.w3.org/TR/owl2-direct-semantics/), với ontology K nhất quán, kiểm tra liệu K có kéo theo Q hoặc phủ định của Q. HermiT gán *entailed* khi thêm phủ định gây bất nhất, *contradicted* khi thêm Q gây bất nhất và *unknown* khi cả hai cách thêm đều nhất quán. Loại ontology bất nhất. Không giả định tên khác nhau buộc phải chỉ các cá thể khác nhau.

**Giả thuyết** — Khi không thể dựa vào số lần xuất hiện theo vị trí đối số, việc học trên các phép đổi cùng vị trí sẽ tăng tỷ lệ đúng bộ ba mới so với học trên phép đổi khác vị trí. Đây là giả thuyết thực nghiệm về bộ sinh và mô hình đang dùng. Khảo sát trên chưa xác lập tính mới so với toàn bộ tài liệu nghiên cứu.

## 2. Một ví dụ thực tế

Dòng đầu trong [bộ chẩn đoán](../runs/phase525/dataset/challenge_triplets.jsonl) hỏi E39(i10). Bằng chứng ở câu gốc gồm r10(i10,i15), E24(i15) và các tiên đề ∃r10.E24 ⊑ E53, E53 ⊑ E6, E6 ⊔ E9 ⊑ ¬E39. Từ đó suy ra ¬E39(i10).

| Trường hợp | Hai khẳng định liên quan | Nhãn HermiT |
|---|---|---|
| Gốc | E48(i10), E24(i15) | contradicted |
| F | Đổi thành E48(i15), E24(i10) | unknown |
| C | Giữ hai khẳng định gốc, đổi E57(i14), E52(i10) thành E57(i10), E52(i14) | contradicted |

F làm mất điều kiện E24 tại đích của cạnh r10. Việc mất đường chứng minh này tự nó chưa đủ để kết luận unknown. HermiT kiểm tra lại toàn bộ ontology để loại khả năng có đường suy luận khác. C giữ nguyên đường chứng minh. Mỗi phép đổi xuất phát độc lập từ câu gốc.

## 3. Thiết kế và dữ liệu

Với mỗi cá thể a, đếm bộ ba h(a) gồm số lần là đối số cá thể của isa, chủ thể của edge và đối tượng của edge. Chỉ đổi hai tên khác nhau trong hai sự kiện khác nhau. Câu hỏi, luật, vị trí tên lớp và tên quan hệ, số lượng tiên đề và tần suất mọi token đều giữ nguyên.

| Điều kiện | Ràng buộc cho cả F lẫn C |
|---|---|
| across | Đổi giữa hai vị trí thuộc hai loại khác nhau. Hồ sơ h của hai cá thể thay đổi. |
| within | Đổi giữa hai vị trí cùng loại. Hồ sơ h của mọi cá thể giữ nguyên. |

“Vai trò” ở đây chỉ vị trí cú pháp. Không bảo toàn số cạnh ứng với từng thuộc tính r cụ thể. Đây cũng không phải đổi tên toàn cục. Loại phép đổi rỗng, tiên đề trùng và đối chứng đẳng cấu với bản gốc kèm truy vấn. Ưu tiên ghép F và C cùng loại vị trí. Trong nhánh within, có 171/186 bộ ba học, 39/43 kiểm định và 30/32 chẩn đoán khớp thêm tiêu chí này. Ở nhánh across có 186/186 và 43/43. Phân bố phép đổi giữa các nhánh có thể khác ngoài điều kiện h.

Dùng lại 240 câu tổng hợp. Trong 144 câu train, 6 câu đã được cách ly ở [5.2.1](COUNTERFACTUAL.md). Dùng nguyên phân hoạch ontology của [5.2.3](REWIRING.md). Giữ cùng nguồn, nhãn đích và số biến thể cho hai nhánh. Mỗi biến thể phải khớp một chuyển nhãn đã có trong phân hoạch cha. Chọn bằng seed 525, không dùng chỉ số bằng chứng. Mỗi nguồn deep-dev đủ điều kiện đóng góp một bộ ba trong tệp chẩn đoán riêng.

| Tập | Nguồn | Có cả F và C within | Được dùng | Ontology | Bộ ba mỗi nhánh | Nhãn gốc E / C / U |
|---|---:|---:|---:|---:|---:|---:|
| Học | 114 | 106 | 103 | 38 | 186 | 38 / 38 / 27 |
| Kiểm định nội bộ | 24 | 23 | 23 | 8 | 43 | 8 / 8 / 7 |
| Chẩn đoán deep-dev, chỉ within | 36 | 32 | 32 | 12 | 32 | 11 / 12 / 9 |

Trong 11 nguồn học bị loại, cả 11 có nhãn unknown. Vì vậy, kết quả chỉ đại diện cho phần ghép được. Trên 32 phản thực chẩn đoán, 16 đổi hai vị trí isa, 8 đổi hai chủ thể và 8 đổi hai đối tượng. Trong 36 câu deep-dev có 33 câu tạo được F, một câu trong số đó thiếu C.

Kiểm tra đồ thị cú pháp có hướng giữ thứ tự đối số, cho phép đổi tên ký hiệu và hoán vị tiên đề. Không thấy đẳng cấu giữa đầu vào học với kiểm định hoặc các tập giữ lại, cũng như giữa kiểm định và tập giữ lại, kể cả các biến thể chẩn đoán đã kiểm tra. Phép kiểm tra này không loại trừ mọi tương đương logic hoặc việc dùng chung mẫu sinh. HermiT chạy lại 847 + 195 + 96 = **1.138** lượt trên các bản ghi đã lưu, không sai nhãn. Không sửa tệp nguồn, SHA-256 giữ nguyên `cce50c185d18394993ed7c1d54d154954e3063a6c712455707d6102d96139477`.

## 4. Huấn luyện và đánh giá

V3 tiny, set, bound, 2 lớp, 4 head, chiều 64, 135.313 tham số. Hai điều kiện × ba cách đọc đầu ra × ba seed 42, 43, 44. Cùng khởi tạo theo seed, AdamW 0,0005, dropout 0,1, batch 16 bộ ba, 20 epoch, 140 bước. Mỗi epoch chọn luân phiên một biến thể trên mỗi nguồn, tương ứng 309 đầu vào. Loss gồm CE có trọng số theo nhãn, 0,25 lần hinge loss biên 0,5 cho chênh lệch logit giữa C và F, cùng 0,1 lần phân kỳ Jensen–Shannon giữa O và C.

Chọn checkpoint có nhiều bộ ba đúng nhất trên 43 bộ ba within kiểm định nội bộ cho cả hai nhánh. Khi hòa, ưu tiên CE thấp hơn rồi epoch sớm hơn. Không dùng dev, deep-dev hoặc pairs để chọn checkpoint. Trong mã dùng chung, khóa old trỏ tới across và swap trỏ tới within khi chạy 5.2.5. Chạy lại 5.2.3 và 5.2.4 vẫn dùng hành vi mặc định.

Macro-F1 tính trên toàn bộ 36 câu gốc từng tập, trung bình ba seed. Bốn cột cuối chỉ xét 32 câu chẩn đoán × 3 seed. Đổi F là đổi dự đoán khi nhãn phải đổi, đổi C là đổi dự đoán khi nhãn phải giữ nguyên.

| Nhánh | Đầu ra | F1 dev | F1 deep-dev | Đúng O /96 | Đổi F | Đổi C | Đúng bộ ba /96 |
|---|---|---:|---:|---:|---:|---:|---:|
| across | class | 18,97% | 24,59% | 30 | 0 | 0 | 0 |
| within | class | 19,46% | 24,59% | 30 | 0 | 0 | 0 |
| across | interaction | 18,31% | 20,60% | 32 | 0 | 0 | 0 |
| within | interaction | 19,88% | 19,84% | 27 | 0 | 0 | 0 |
| across | cross | 21,24% | 26,21% | 32 | 0 | 2 | 0 |
| within | cross | 21,10% | 22,69% | 33 | 0 | 0 | 0 |

Cộng trên 18 checkpoint, cả 184 lượt đã đúng O đều sai F. Xác suất vẫn thay đổi nhẹ. Trung bình độ lệch tuyệt đối lớn nhất trên ba xác suất sau F nằm trong khoảng 0,000010 đến 0,000307 tùy cấu hình. Các lần lặp trên cùng nguồn có tương quan. 576 lượt dự đoán tương ứng 32 câu từ 12 ontology, không dùng như 576 mẫu độc lập. Deep-dev đã được khảo sát nhiều lần và chỉ dùng để chẩn đoán.

### Sáu phép thử giai đoạn 5

Số cặp đúng cả trước và sau trên deep-dev, cộng ba seed. Tên cột ghi tổng lượt. Operator gồm 84 lượt đổi nhãn và 108 lượt giữ nhãn. Rename và replace giữ nhãn trong tập này.

| Điều kiện | Remove /144 | Control /180 | Add /72 | Operator /192 | Rename /432 | Replace /72 |
|---|---:|---:|---:|---:|---:|---:|
| across class | 0 | 49 | 0 | 36 | 144 | 12 |
| within class | 0 | 49 | 0 | 36 | 144 | 12 |
| across interaction | 0 | 63 | 1 | 33 | 132 | 31 |
| within interaction | 0 | 48 | 0 | 31 | 124 | 18 |
| across cross | 0 | 48 | 0 | 36 | 144 | 19 |
| within cross | 1 | 67 | 0 | 35 | 140 | 32 |

- [Đổi tên](../runs/phase525/evidence/summary.json) không làm đổi dự đoán trong 17.280 lượt trên cả bốn tập. [Đảo và xáo thứ tự tiên đề](../runs/phase525/evidence/order.json) cũng không làm đổi nhãn. Bất biến vẫn có thể đi kèm trả lời sai.
- [Đổi cá thể trong truy vấn](../runs/phase525/evidence/query_contrasts.json) cho 0/108 cặp đúng ở mỗi cấu hình khi hai cá thể khớp tần suất và hồ sơ vị trí. Tập pairs gốc có 0/12 cặp đúng ở từng checkpoint.
- [Hoán đổi theo giao thức trước](../runs/phase525/evidence/shortcuts.json) có 1/108 bộ ba đúng ở across interaction và 0/108 ở các cấu hình khác. Số nguồn học, bước tối ưu và kiểm định đã thay đổi so với 5.2.4. Chỉ so sánh trực tiếp các nhánh trong lần chạy này.

## 5. Vì sao cần kiểm tra khả năng học thuộc?

Cả 18 checkpoint đã chọn đều đúng 0/186 bộ ba within trên chính các nguồn học. Với nhánh within, đây là các bộ ba đã dùng để tối ưu. Thất bại đã xuất hiện trước khi cần tổng quát hóa sang ontology mới.

Trong [mô hình](../paoat/model.py), lần truyền đầu tiên tới token cá thể truy vấn lấy trung bình các vector đã chuẩn hóa của những lần xuất hiện khác mang cùng tên. Trước attention, mỗi vector cá thể gồm embedding chung theo loại và embedding vị trí cục bộ. Trên dữ liệu này, vị trí cá thể trong isa và chủ thể edge cùng có chỉ số 6, đối tượng edge có chỉ số 7. Giữ h(a) khiến tập vị trí có tính số lần lặp của cá thể truy vấn không đổi. Kiểm toán xác nhận điều này ở cả 186 F học và 32 F chẩn đoán within. Ngay cả across cũng có 117/186 F học đạt điều kiện yếu hơn này. Kết luận chỉ áp dụng cho tín hiệu ban đầu tại token cá thể. Attention, khoảng cách đồ thị và các lớp sau vẫn có khả năng phân biệt.

[Thử học thuộc](../runs/phase525/capacity/summary.json) dùng 16 bộ ba within từ 16 ontology học, bốn bộ cho mỗi hướng E→U, C→U, U→E, U→C. Dùng CE, AdamW 0,001, tắt dropout và weight decay, giảm cosine sau bước 250, tối đa 500 bước. Bảng ghi số bộ ba đúng ở bước 500.

| Đầu ra | Seed 42 | Seed 43 | Seed 44 |
|---|---:|---:|---:|
| class | 9/16 | 9/16 | 9/16 |
| interaction | 12/16 | 11/16 | 14/16 |
| cross | 15/16 | 10/16 | 13/16 |

Cả 9 lần đều đúng 16/16 câu O và 16/16 câu C. Mọi lỗi còn lại ở F. Học thuộc có cải thiện khi đồng thời thay đổi nhiều yếu tố, nên chưa thể quy nguyên nhân cho riêng loss, ngân sách hoặc kiến trúc.

## 6. Quyết định tiếp theo

Giữ cấu hình mặc định. Ưu tiên một đối chứng trên đúng 16 bộ ba, cùng khởi tạo và ngân sách, thay đổi từng yếu tố giữa CE và loss ghép cặp, sau đó kiểm tra tác dụng của dropout. Đánh giá theo từng loại chuyển nhãn. Song song về mặt thiết kế, có thể thử cho cá thể nhận ngữ cảnh của tiên đề trước khi tổng hợp các lần xuất hiện chung ký hiệu. Dùng nhãn bằng chứng để kiểm tra mô hình định vị đúng tiên đề bị đổi. Chưa có cơ sở chuyển sang RL hay tuyên bố mô hình đã học suy luận logic.

## 7. Tái lập trong PowerShell

Cần môi trường dự án và các bộ dữ liệu cục bộ 5.2.1, 5.2.3. Các lệnh tạo thư mục mới để giữ nguyên kết quả cũ. Tệp kết quả trong runs chỉ có trên máy chạy thí nghiệm.

~~~powershell
$py = ".\.venv\Scripts\python.exe"
$out = "runs/roles-$(Get-Date -Format yyyyMMdd-HHmmss)"
& $py -m experiments.role_swaps --out "$out/dataset"
& $py -m experiments.audit_roles --dataset "$out/dataset"
& $py -m experiments.train_roles --root $out
$models = foreach ($arm in "across","within") {
    foreach ($mode in "class","interaction","cross") {
        foreach ($seed in 42,43,44) { "$out/models/$arm/$mode-$seed/best.pt" }
    }
}
& $py -m experiments.evidence_dependency @models --out "$out/evidence"
& $py -m experiments.diagnose_shortcuts --evidence "$out/evidence"
& $py -m experiments.query_contrasts --evidence "$out/evidence"
& $py -m experiments.axiom_order @models --out "$out/evidence/order.json" --shuffles 5
& $py -m experiments.compare_roles --root $out
& $py -m experiments.role_capacity --root $out
& $py -m pytest -q
~~~

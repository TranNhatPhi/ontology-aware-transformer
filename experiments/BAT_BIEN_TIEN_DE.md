# PA-OAT và thứ tự tiên đề

**Kết luận thực hành ngày 17/12/2026.** Dùng `--order canonical` khi huấn luyện mới để loại phụ thuộc vào thứ tự liệt kê tiên đề. Với checkpoint sequence có sẵn, thêm `--canonical` khi dự đoán nếu cần kết quả ổn định. Việc đổi cách biểu diễn đầu vào có thể làm thay đổi dự đoán cũ. Cấu hình `--order set` dành cho nghiên cứu kiến trúc.

## 1. Vấn đề cần giải quyết

Xét truy vấn q và một danh sách tiên đề O. Đổi thứ tự các tiên đề giữ nguyên tập mô hình thỏa O theo [OWL 2 Direct Semantics của W3C](https://www.w3.org/TR/owl2-direct-semantics/). Mục tiêu là phân bố dự đoán f(O, q) bằng f(πO, q) với mọi hoán vị π của các tiên đề. Không đảo nguồn và đích của r(x,y), không đảo vế của A ⊑ B và không thay ∃ bằng ∀ trong phép thử này.

Cần đo cả thay đổi nhãn lẫn độ lệch lớn nhất của xác suất từng lớp. Một mạng chỉ dự đoán một lớp có thể vượt kiểm tra nhãn một cách vô nghĩa. Do đó phải đọc thêm macro-F1, phân bố nhãn, kết quả cặp tối thiểu và phản ứng khi bỏ ontology.

## 2. Paper liên quan và quyết định thiết kế

| Nguồn | Điều áp dụng vào PA-OAT |
|---|---|
| [Chen và cộng sự, Premise Order Matters in Reasoning with Large Language Models, 2024](https://arxiv.org/abs/2402.08939) | Thứ tự các tiền đề có thể ảnh hưởng đến khả năng suy luận. Kiểm tra trên cùng truy vấn với các thứ tự khác nhau. Đây là động cơ thí nghiệm, không suy rộng số liệu LLM sang PA-OAT. |
| [Lee và cộng sự, Set Transformer, ICML 2019](https://proceedings.mlr.press/v97/lee19d.html) | Dùng biểu diễn biến đổi tương ứng khi hoán vị phần tử và cách tổng hợp cho đầu ra bất biến. PA-OAT đọc từ một vị trí cố định ngoài các khối được hoán vị. |
| [McIlroy-Young và cộng sự, Order-Independence Without Fine Tuning, NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/file/85529bc995777a74072ef63c05bedd30-Paper-Conference.pdf) | Tách vị trí giữa các đoạn với vị trí nội bộ. PA-OAT bắt đầu lại chỉ số từ 4 trong mỗi tiên đề. Phương án sắp thứ tự chuẩn là đối chứng kỹ thuật riêng, không phải triển khai nguyên bản bài báo. |
| [Set-LLM, NeurIPS 2025, mục SetPE và SetMask](https://proceedings.neurips.cc/paper_files/paper/2025/file/5abdb0ae08d5a00fbdcdc187178276ac-Paper-Conference.pdf) | Chỉ đặt lại vị trí có thể làm mất thông tin các token thuộc cùng phần tử nào. PA-OAT thêm bias mềm cho token chung tiên đề. Khác với mặt nạ chặn kết nối giữa các phần tử trong Set-LLM, cách này cho phép liên hệ nhiều tiên đề ngay từ lớp đầu. |
| [He và cộng sự, Order Doesn’t Matter, But Reasoning Does, EMNLP 2025](https://aclanthology.org/2025.emnlp-main.1382/) | Tăng cường dữ liệu theo thứ tự là đối chứng đáng thử. Lần này chỉ hoán vị trong bộ nhớ khi đánh giá. Chưa dùng tăng cường để huấn luyện hoặc chọn dữ liệu nghiên cứu. |

Các bài trên đã có kỹ thuật xử lý thứ tự. Không nên tuyên bố việc đặt lại vị trí là đóng góp mới. Câu hỏi còn mở là cách giữ được tác động của lượng từ và hướng quan hệ khi mô hình không còn dựa vào thứ tự tiên đề.

## 3. Bốn nguồn nhạy cảm và cách sửa

1. **Vị trí tuyệt đối.** Chế độ canonical sắp cả tiên đề theo khóa JSON nhất quán, giữ cấu trúc con. Chế độ set giữ chuỗi chưa sắp, cố định CLS, query, lớp và cá thể ở 0..3. Mọi sub, isa, edge gốc bắt đầu lại từ vị trí 4. Bias cùng tiên đề học một số cho mỗi head, dùng chung qua các lớp và mọi phiên bản. Phương pháp này dựa trên ngữ pháp hiện tại, nơi ba toán tử gốc không xuất hiện lồng bên trong biểu thức lớp.
2. **Quan hệ ngược chiều.** Nếu E0 ⊑ E1 và E1 ⊑ E0 cùng xuất hiện, mã cũ giữ hướng đến trước. Nay mã 8, 9, 10 dành cho hai hướng tương ứng sub, isa, edge. Mạng lấy trung bình hai trọng số hướng sẵn có để nạp được checkpoint cũ. Đây là phép tổng hợp có thể mất thông tin. Nó không phân biệt mọi loại cạnh cùng cặp tên.
3. **Tên tự do.** Với canonical và set, predict dành chỗ cho ID chuẩn rồi cấp ID còn trống theo tên đã sắp trong từng không gian lớp, cá thể, quan hệ. Không hoán đổi đối số trong biểu thức. Train vẫn yêu cầu JSONL có ID chuẩn. Chế độ sequence giữ cách gán theo lần gặp đầu để đối chiếu.
4. **Đối chứng C1.** Nếu xáo ma trận bằng seed lấy từ chuỗi chưa chuẩn hóa, cùng một tập tiên đề có thể nhận nhiễu khác nhau. Ở chế độ set, C1 xáo trong hệ tọa độ chuẩn rồi đưa cả hai trục về thứ tự ban đầu. Kênh nội dung bị xáo gồm cả các số 0. Bias mềm chung nhóm được giữ ở mọi bản set, kể cả V2 và C1. Vì vậy V3 so với C1 trong set đo phần cú pháp tăng thêm sau khi đã biết nhóm.

Chế độ sequence giữ vị trí toàn chuỗi và hỗ trợ checkpoint cũ. Việc gộp hai hướng được áp dụng chung, nên các trường hợp xung đột không tái tạo lỗi cũ. Trên bộ chạy thử, kết quả V3 seed 42 ban đầu được tái hiện.

### Vì sao set bảo toàn thứ tự bên trong nhưng bất biến giữa các tiên đề?

Gọi P là ma trận hoán vị **các khối token** giữ cố định bốn vị trí đầu và padding. Với các tiên đề khác nhau, embedding vị trí nội bộ được chuyển theo token. Mỗi ma trận cặp, kể cả ma trận cùng nhóm, chuyển từ B thành PBPᵀ. Vì vậy với đầu vào X′ = PX, điểm attention S′ = PSPᵀ. Softmax theo hàng thỏa softmax(S′) = P softmax(S) Pᵀ. Nhân với PV cho đầu ra PZ. LayerNorm theo token, MLP và cộng tắt duy trì tính chất này qua từng lớp. Hai vị trí đọc CLS và lớp truy vấn đều đứng yên.

Khi có bản sao y hệt, có thể chọn phép ghép các bản sao theo thứ tự xuất hiện trong tọa độ chuẩn của C1. Lập luận áp dụng ở eval, dropout tắt, số học chính xác. Sai số dấu phẩy động có thể làm khác xác suất rất nhỏ và ảnh hưởng argmax nếu hai điểm gần hòa. Canonical cho đầu vào giống hệt khi chỉ hoán vị, với cùng môi trường thực thi tất định.

Phạm vi bảo đảm không bao gồm đổi tên tùy ý, thêm bản sao, các cách viết tương đương logic hoặc đảo toán hạng giao/hợp. Bất biến không bảo đảm đúng logic.

## 4. Thực nghiệm có kiểm soát

- Tệp gốc gồm 144 train, 36 dev, 36 deep-dev và 24 câu trong 12 cặp. Không thay đổi dữ liệu. SHA-256 lưu trong các báo cáo JSON.
- Huấn luyện V3 tiny trên RTX 3060, 2 epoch, 16 mẫu mỗi batch, AdamW 0,0005, seed 42, 43, 44. Chọn checkpoint bằng dev. So ba cách xử lý thứ tự và hai vị trí đọc. Kiểm tra thêm V0, V1, V2, C1 set với CLS, seed 42.
- Đánh giá CPU trên thứ tự gốc và 6 biến thể cho mỗi dòng (đảo ngược và 5 hoán vị giả ngẫu nhiên dùng seed 2026 cùng mã nhóm). Đếm một câu một lần nếu có ít nhất một nhãn đổi. Tổng 240 câu dùng đo độ ổn định, bao gồm cả train. Chỉ 36 câu deep-dev dùng cho cột macro-F1 dưới đây.

| V3 tiny | Số câu đổi ít nhất một lần trên 240, từng seed 42 / 43 / 44 | F1 sâu 42 | F1 sâu 43 | F1 sâu 44 | Trung bình |
|---|---|---:|---:|---:|---:|
| sequence, CLS | 65 / 0 / 67 | 28,57% | 16,67% | 16,67% | 20,63% |
| canonical, CLS | 0 / 0 / 0 | 26,70% | 16,67% | 22,22% | 21,86% |
| set, CLS | 0 / 0 / 0 | 16,67% | 16,67% | 16,67% | 16,67% |
| sequence, lớp truy vấn | 5 / 4 / 5 | 35,89% | 27,93% | 46,75% | 36,86% |
| canonical, lớp truy vấn | 0 / 0 / 0 | 35,89% | 27,93% | 46,75% | 36,86% |
| set, lớp truy vấn | 0 / 0 / 0 | 33,01% | 27,93% | 40,91% | 33,95% |

**Kết quả thực dụng.** Trên cùng checkpoint V3-tiny-42 gốc, chỉ thêm chuẩn hóa lúc dự đoán đưa số câu đổi khi đảo ngược từ 25 xuống 0, số câu đổi bất kỳ từ 65 xuống 0. F1 sâu ở thứ tự gốc giảm từ 28,57% còn 26,49%. Khác với 26,70% khi huấn luyện lại ở chế độ canonical. Không đánh đồng hai thí nghiệm.

**Giới hạn.** Ở set + CLS, mỗi seed dự đoán một nhãn duy nhất cho 36 câu sâu. Với cách đọc lớp, cả ba seed canonical đều dự đoán đủ ba nhãn, nhưng đúng 0/12 cặp ở mỗi seed. Độ lệch xác suất lớn nhất trên các lượt set dưới 0,0000002. Canonical có độ lệch đo được bằng 0. Không kết luận tăng độ chính xác từ tính ổn định.

**Kiểm tra che ontology.** Giữ nguyên checkpoint canonical đọc từ lớp, thay axioms bằng danh sách rỗng lúc đánh giá. F1 sâu xấp xỉ 33,95%, 33,12%, 39,90%, trung bình 35,66%. Có 29, 32 và 26 trên 36 dự đoán giữ nguyên theo ba seed. Đây là đầu vào ngoài phân phối, khác một mô hình chỉ đọc câu hỏi được huấn luyện riêng. Khoảng cách trung bình khoảng 1,20 điểm phần trăm trên 12 ontology sâu chưa chứng minh mạng học được quy tắc.

## 5. Tái lập

Chạy PowerShell ở thư mục gốc. Chọn thư mục mới để giữ nguyên các lần chạy trước.

~~~powershell
$python = ".\.venv\Scripts\python.exe"
$out = "runs/order-$(Get-Date -Format yyyyMMdd-HHmmss)"
foreach ($seed in 42,43,44) {
    foreach ($order in "sequence","canonical","set") {
        foreach ($readout in "cls","class") {
            $opts = @("--out",$out,"--versions","V3","--order",$order,
                      "--seed",$seed,"--readout",$readout,"--epochs","2","--device","cuda")
            & $python -m paoat train @opts
        }
    }
}
$ckpts = @(Get-ChildItem $out -Filter best.pt -Recurse | Select-Object -ExpandProperty FullName)
& $python -m experiments.axiom_order @ckpts --out "$out/audit.json"
& $python -m pytest -q
~~~

Tệp [order_audit.json](order_audit.json) lưu kết quả CLS, [order_query_audit.json](order_query_audit.json) lưu kết quả đọc lớp. Khóa +sorted dùng cùng trọng số sequence và chỉ đổi cách chuẩn bị đầu vào. Trong mỗi split, flips[0] là lượt đảo ngược, any_flip là số câu đổi ít nhất một lần và max_delta là chênh lệch tuyệt đối lớn nhất của điểm softmax. Trường without_axioms nằm trong deep-dev.

## 6. Việc còn mở

So sánh với mô hình huấn luyện chỉ từ truy vấn. Thử hoán vị nhất quán tên lớp và cá thể. Kiểm soát độ dài và vị trí lượng từ trong các nhóm độc lập khi có dữ liệu nghiên cứu do người dùng chọn. Không điều chỉnh Cổng 1 dựa trên các số thăm dò này. Học tăng cường cho bước chọn tiên đề cần thí nghiệm riêng.

# Định nghĩa logic, các bẫy và quy tắc dữ liệu

Đọc file này trước khi gán nhãn, sinh mẫu, chia tập, hoặc khi đánh giá một tuyên bố về suy luận.

## Mục lục

1. Định nghĩa nhãn
2. Các bẫy về logic
3. Cặp tối thiểu
4. Quy trình sinh một mẫu
5. Kiểm tra rò rỉ và lối tắt
6. Định dạng mẫu
7. Ghi chú cài đặt axiom bias và gate

## 1. Định nghĩa nhãn

Cho ontology O **nhất quán** và câu hỏi "cá thể a thuộc lớp C?":

| Nhãn | Điều kiện | Cách kiểm tra bằng reasoner |
|---|---|---|
| Entailed | O suy ra C(a) | O cộng ¬C(a) không nhất quán |
| Contradicted | O suy ra ¬C(a) | O cộng C(a) không nhất quán |
| Unknown | Cả hai đều không | Cả hai phép thử trên đều nhất quán |

O ở đây là **toàn bộ** ontology, gồm cả dữ kiện về cá thể. Phải chạy đủ hai phép thử: chỉ thấy không suy ra được C(a) thì câu đó vẫn có thể là Contradicted. Nếu reasoner hết giờ hoặc báo lỗi, loại mẫu, không gán Unknown.

Ontology không nhất quán suy ra được mọi thứ, nên phải loại khỏi bài toán ba nhãn.

**Độ sâu** của câu hỏi là số tiên đề trong justification nhỏ nhất. Một câu hỏi có thể có nhiều justification. Unknown không có độ sâu. DELTA cũng định nghĩa độ sâu theo kích thước justification nhưng đánh số từ 0, nên cần đối chiếu cách đếm trước khi so sánh.

## 2. Các bẫy về logic

**Contradicted với câu hỏi bao hàm.** Xét Bird và Mammal loại trừ nhau, Cat ⊑ Mammal, hỏi "Cat ⊑ Bird?". Thêm "Cat ⊑ Bird" vào ontology không gây mâu thuẫn, chỉ khiến lớp Cat rỗng. Chỉ khi có một con mèo cụ thể thì mới mâu thuẫn. Vì vậy ba nhãn chỉ dùng cho câu hỏi về cá thể. Với câu hỏi bao hàm, dùng hai nhãn: suy ra được, không suy ra được.

**Unknown không kiểm chứng được từ tập con.** OWL có tính đơn điệu: nếu tập con S của O suy ra φ thì O cũng suy ra φ. Chiều ngược lại sai. Không chứng minh được từ S chưa cho biết gì về O. Muốn kết luận Unknown phải xét toàn bộ O, hoặc một module có bảo đảm bảo toàn suy luận về các ký hiệu trong câu hỏi.

**Chọn tiên đề để giảm chi phí.** Vì điểm trên, mọi câu Unknown đều rơi vào bước dự phòng. Báo cáo tỷ lệ này kèm chi phí toàn bộ quy trình. Khi so với module theo locality, so số tiên đề cần giữ, không so tỷ lệ chứng minh được: module này về lý thuyết đã giữ đủ mọi kết luận về các ký hiệu trong câu hỏi. Với ontology họ EL, reasoner chuyên dụng như ELK đã rất nhanh, nên đừng tuyên bố tăng tốc nếu chưa đo.

**Thế giới mở.** Thiếu thông tin là Unknown, không phải Contradicted. Nếu ontology không có tiên đề loại trừ hay phủ định thì sẽ không có mẫu Contradicted nào; hãy đếm trước khi dùng một ontology thật.

**Attention không phải chứng minh.** Trọng số attention cao không cho thấy tiên đề đó được dùng để suy luận. Chỉ kết quả của reasoner trên tập tiên đề đã chọn mới là kiểm chứng.

**Reasoner phải hợp với logic.** ELK dành cho họ EL, không xử lý đầy đủ ⊔, ¬, ∀. Dữ liệu ALC phải gán nhãn bằng HermiT hoặc reasoner tương đương.

## 3. Cặp tối thiểu

Cặp tối thiểu gồm hai ontology giống hệt nhau, chỉ khác một ký hiệu logic, và có nhãn khác nhau.

| Bản 1 | Bản 2 | Dữ kiện | Câu hỏi | Nhãn bản 1 / bản 2 |
|---|---|---|---|---|
| A ⊓ B ⊑ C | A ⊔ B ⊑ C | A(x) | C(x)? | Unknown / Entailed |
| A ⊑ ∃r.B | A ⊑ ∀r.B | A(x), r(x,y) | B(y)? | Unknown / Entailed |

Chấm đúng khi trả lời đúng **cả hai** bản. Chấm từng bản riêng sẽ thưởng cho mô hình luôn đoán một nhãn.

Các cặp này nên được nhúng vào ontology lớn hơn có tiên đề nhiễu, nếu không mô hình chỉ học thuộc mẫu ngắn.

## 4. Quy trình sinh một mẫu

1. Sinh ontology ngẫu nhiên trong ALC, kiểm tra nhất quán.
2. Sinh câu hỏi về cá thể, gán nhãn bằng hai phép thử ở mục 1.
3. Với Entailed và Contradicted, tìm justification nhỏ nhất để có độ sâu. Với ontology dưới 40 tiên đề, cách đơn giản là bỏ dần từng tiên đề và giữ lại những tiên đề không bỏ được; cách này cho một justification tối tiểu, chưa chắc là nhỏ nhất, nên cần liệt kê thêm nếu muốn độ sâu chính xác.
4. Với Unknown, tạo mẫu khó: lấy một mẫu Entailed, bỏ một tiên đề, gán nhãn lại, lặp đến khi thành Unknown.
5. Đổi tên mọi khái niệm, quan hệ, cá thể thành ký hiệu trung tính và xáo thứ tự tiên đề.
6. Cân bằng nhãn trong từng mức độ sâu. Unknown không có độ sâu riêng, nên ghép theo độ sâu của mẫu Entailed gốc.

## 5. Kiểm tra rò rỉ và lối tắt

Chạy trước mỗi lần huấn luyện chính thức:

- [ ] Không có `ontology_id` nào nằm ở hai tập. Các biến thể của cùng một ontology gốc, kể cả bản đã bỏ tiên đề và cặp tối thiểu, phải cùng một tập.
- [ ] Câu hỏi không trùng nguyên văn một tiên đề, trừ nhóm độ sâu 1.
- [ ] Không có đầu ra nào của reasoner (bao đóng, phân lớp, justification) trong đầu vào hoặc bias.
- [ ] Mô hình chỉ đọc câu hỏi đạt xấp xỉ mức ngẫu nhiên.
- [ ] Mô hình đếm từ (bag of tokens) không đạt điểm cao bất thường.
- [ ] Phân bố nhãn, độ dài và số tiên đề giống nhau giữa các nhãn.

Nếu một mục không đạt, sửa dữ liệu trước. Kết quả huấn luyện trên dữ liệu đó không có ý nghĩa.

## 6. Định dạng mẫu

```json
{
  "ontology_id": "syn_000123",
  "base_ontology_id": "syn_000123",
  "source": "synthetic",
  "tbox": ["SubClassOf(And(E1 E2) E3)"],
  "abox": ["E1(i1)", "E2(i1)"],
  "query": "E3(i1)",
  "label": "entailed",
  "justifications": [[0, 1, 2]],
  "depth": 3,
  "pair_id": null,
  "split": "train"
}
```

`justifications` đánh số theo danh sách nối `tbox` rồi `abox`. Đây là một danh sách vì có thể có nhiều lời giải thích. Khi tính loss xếp hạng, tiên đề nằm trong bất kỳ justification nào cũng là mẫu dương; chỉ coi là mẫu âm khi đã liệt kê đủ justification, nếu không thì che đi.

`justifications`, `depth` và `label` chỉ dùng làm mục tiêu huấn luyện và đánh giá, không đưa vào đầu vào.

## 7. Ghi chú cài đặt axiom bias và gate

**Axiom bias.** Tra một số học được theo (cùng tiên đề hay không, vai trò của i, vai trò của j, ký hiệu tại nút chung gần nhất). Các đặc điểm này chỉ lấy từ cú pháp của tiên đề, nên không làm lộ đáp án. Với cặp token khác tiên đề, dùng một giá trị riêng hoặc để graph bias xử lý.

**Gate.** Công thức σ(w·[h_i; h_j; u_q; f_ij] + b) có phần trong tuyến tính, nên tách được thành w1·h_i + w2·h_j + w3·u_q + w4·f_ij + b rồi cộng theo broadcasting. Không cần tạo tensor n × n × 3d. Với n = 512 và d = 256, tensor đó tốn khoảng 0,8 GB mỗi mẫu mỗi lớp ở FP32. Cũng vì tuyến tính, gate này không mô hình hóa được tương tác giữa h_i và h_j trước sigmoid; nếu cần, dùng tích hai hình chiếu nhỏ.

**Đối chứng C1.** Giữ nguyên số tham số của V3 nhưng xáo ngẫu nhiên cả ba đặc điểm tra cứu (cùng tiên đề hay không, vai trò, ký hiệu ở nút chung), cố định theo từng ontology. Nếu chừa lại cờ "cùng tiên đề", C1 vẫn mang thông tin thật và không còn là đối chứng sạch. Nếu C1 ngang V3 thì lợi ích không đến từ ngữ nghĩa của tiên đề.

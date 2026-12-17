# Prior art của dự án OAT

Cập nhật 17/12/2026. Dùng khi đánh giá tính mới, chọn baseline hoặc viết Related Work.

**Mức kiểm chứng:**
- **A**: đã đọc một phần nguyên văn bài hoặc repo.
- **B**: đã xác nhận bài tồn tại và đọc tóm tắt hoặc kết quả tìm kiếm.
- **C**: lấy từ báo cáo ban đầu hoặc trí nhớ, chưa kiểm tra.

Chưa bài nào được đọc trọn vẹn. Trước khi đưa vào bản thảo, mỗi bài phải được đọc trực tiếp.

## Mục lục

1. Đối thủ gần nhất
2. Suy luận ontology bằng mạng nơ-ron
3. Bias cấu trúc trong attention
4. Dữ liệu và benchmark
5. Chọn tiên đề và kiểm chứng
6. Vùng chưa khảo sát
7. Cách phát biểu khác biệt

## 1. Đối thủ gần nhất

### HyKGA (Technologies 2026, 14(11):734), mức A
Link: https://www.mdpi.com/2227-7080/14/11/734
Mã: https://github.com/GUEDDES/HyKGA-Neuro-Symbolic-Graph-Transformers-withOntology-Guided-Attention (README ghi giấy phép MIT; chưa chạy thử)

- Biên dịch tiên đề thành ma trận tương thích giữa các khái niệm, rồi cộng log của ma trận vào điểm attention trước softmax (công thức 23).
- Trộn attention ngữ nghĩa và attention cấu trúc bằng hệ số β (công thức 24). β tính từ trạng thái [CLS] của lớp trước, tức là **đã phụ thuộc ngữ cảnh**.
- Mask tĩnh theo cặp token, dùng chung cho mọi head và lớp.
- Loại tiên đề: các lớp loại trừ nhau, domain và range của quan hệ; một số ràng buộc cardinality và irreflexive ở phần kiểm tra thế giới đóng.
- Ontology: 7 khái niệm, 7 quan hệ.
- Không tìm thấy trong phần đã đọc: lượng từ ∃, chọn tiên đề, sinh chứng minh, gọi reasoner lúc suy luận, đánh giá trên ontology lạ. Họ có thử bỏ bớt 10 đến 50% tiên đề.
- Cần làm: đọc trực tiếp phần phương pháp. Các công thức 22 đến 26 mới biết qua tóm tắt tự động.

Hệ quả cho OAT: không thể nói "đầu tiên đưa OWL vào attention", và không nên coi gate theo ngữ cảnh là đóng góp riêng.

### TEGA (ACL 2025), mức B
Link: https://aclanthology.org/2025.acl-long.274 · Mã: https://github.com/HKUST-KnowComp/TEGA

- Đưa thông tin logic vào self-attention qua embedding vị trí tương đối, tra theo loại token và khoảng cách.
- Bài toán: suy diễn logic bậc nhất, gắn với trả lời truy vấn trên knowledge graph.
- Có đánh giá tổng quát hóa sang loại truy vấn chưa gặp.
- Khác OAT: không phải tiên đề OWL. Bias của họ tra theo loại token và khoảng cách, còn OAT tra theo vai trò trong tiên đề và nút chung gần nhất trên cây cú pháp. Đây là khác biệt nhỏ về kỹ thuật, nên cần thí nghiệm để bảo vệ.

### NeurOWL (arXiv 2607.15776, 2026), mức B
Link: https://arxiv.org/abs/2607.15776

- LLM kết hợp ontology embedding. Với một quan hệ bao hàm *chưa* suy ra được, hệ thống đánh giá nó có hợp lý không và đề xuất tiên đề còn thiếu.
- Khác OAT: họ tìm tiên đề còn thiếu, OAT chọn tiên đề đã có.

## 2. Suy luận ontology bằng mạng nơ-ron

Nhóm này **không có trong báo cáo ban đầu** nhưng phản biện viên KR và ISWC gần như chắc chắn sẽ hỏi.

| Bài | Nội dung | Vì sao quan trọng | Mức |
|---|---|---|---|
| Ebrahimi và cộng sự 2018, arXiv 1811.04132 | Memory network suy luận trên RDF, chuẩn hóa tên để chuyển sang KB lạ | Tiền lệ trực tiếp của việc đổi tên khái niệm thành ký hiệu trung tính và của RQ-B | B |
| Ebrahimi, Eberhart và cộng sự, arXiv 2106.09225 | Pointer network cho RDF và EL+ | Gần với việc chọn tiên đề | B |
| Hohenecker và Lukasiewicz, JAIR 68, 2020, arXiv 1808.07980 | Recursive Reasoning Network cho suy luận ontology | Công trình tạp chí mạnh nhất của nhóm | B |
| FALCON, arXiv 2208.07628 | Suy diễn nơ-ron cho ALC bằng cách sinh nhiều mô hình | Cùng logic ALC với OAT; tên bài đổi qua các phiên bản, trích bản v5 | B |
| Khảo sát neuro-symbolic RDF và DL reasoner, arXiv 2308.04814 | Tổng quan | Dùng để tìm bài còn sót | B |
| OWL2Vec*, TransBox (2410.14571), OnT (2507.14334) | Ontology embedding | Related Work, không phải đối thủ chính | OWL2Vec* C, còn lại B |
| NeuRAN, Semantic Web Journal 2024 | Dùng tiên đề về quan hệ của OWL 2 cho KG embedding | Related Work | B |

## 3. Bias cấu trúc trong attention

Tất cả ở mức C, thông tin từ báo cáo ban đầu.

| Bài | Cơ chế | Trùng với |
|---|---|---|
| Shaw 2018, arXiv 1803.02155 | Vector quan hệ cộng vào Key và Value | B_rel |
| K-BERT 2020, arXiv 1909.07606 | Visible matrix dùng làm mask | Knowledge mask |
| HGT 2020, arXiv 2003.01332 | Tham số theo loại node và cạnh | B_rel, B_type |
| RAT-SQL 2020 | Relation-aware attention trên schema | B_rel |
| Graphormer 2021, arXiv 2106.05234 | Bias khoảng cách và cạnh cộng vào điểm attention | B_graph; cùng dạng toán với OAT ban đầu |
| Relphormer, arXiv 2205.10852 | Bias từ lũy thừa ma trận kề | B_graph nhiều bước |
| KnowFormer 2024, arXiv 2409.12865 | Cấu trúc KG trong Q, K, V | Suy luận trên KG |

## 4. Dữ liệu và benchmark

| Bộ | Điều đã biết | Điều chưa biết | Mức |
|---|---|---|---|
| DELTA_D, arXiv 2311.08941 | 384.000 mẫu, ALCQ, nhãn true/false/unknown, nhãn do HermiT, độ sâu tới 5. Chú thích trong bài nói có kèm justification. DeBERTa tinh chỉnh đã làm tốt | Giấy phép dữ liệu, cách chia tập, có tiên đề dạng hình thức trong từng mẫu không | A |
| OntoURL, arXiv 2505.11031 | Bộ dữ liệu trên Hugging Face (XiaoZhang98/OntoURL): 36.159 mẫu, 43 nguồn ontology, 8 lĩnh vực, 15 nhiệm vụ, CC BY 4.0. Bản arXiv v3 ghi 57.303 câu hỏi, 40 ontology. Thiết kế cho LLM | Bản tạp chí dùng bộ số nào; khi trích phải ghi rõ phiên bản | A |
| DL-ReasonSuite, DOI 10.3390/app16041821 | 4.740 nhiệm vụ, thiết kế cho LLM | Độ phù hợp với mô hình nhỏ | B |
| ProofWriter 2021 | Suy luận bằng ngôn ngữ tự nhiên có chứng minh | Không phải OWL | C |

Lưu ý trích dẫn: arXiv 2410.09613 là bản workshop (NeLaMKRR tại KR 2024) của cùng nhóm tác giả DELTA. Bài gốc giới thiệu bộ dữ liệu là 2311.08941.

## 5. Chọn tiên đề và kiểm chứng

- **Module theo locality** (Cuenca Grau, Horrocks, Kazakov, Sattler, JAIR 2008), mức B: trích phần ontology giữ được các suy luận về một nhóm ký hiệu. Nhược điểm được ghi nhận là module có thể khá lớn. Đây là đối thủ mạnh nhất của RQ-C vì có bảo đảm lý thuyết.
- **Magnushammer** (ICLR 2024), mức C: chọn tiền đề bằng Transformer cho chứng minh định lý.
- **SInE**: chọn tiên đề theo quy tắc cho bộ chứng minh bậc nhất. Mức B, qua arXiv 1108.0155.
- **Evee** (KR 2024), mức C: giải thích suy luận OWL.

## 6. Vùng chưa khảo sát

- Transformer trên cây cú pháp và mã nguồn (AST). Axiom bias tra theo nút chung gần nhất trên cây có thể gần với nhóm này. **Rủi ro trùng ý tưởng cao nhất, cần tìm trước khi tuyên bố tính mới.**
- Chọn tiên đề có học cho OWL. Một lượt tìm kiếm chưa thấy bài trùng, nhưng chưa đủ để kết luận.
- Các bài trích dẫn HyKGA và TEGA từ tháng 11/2026 trở đi.

## 7. Cách phát biểu khác biệt

Nên viết: "Chúng tôi so sánh trong cùng điều kiện đầu vào giữa bias mã hóa kết nối đồ thị và bias mã hóa vai trò logic trong tiên đề, trên suy luận sâu hơn và ontology chưa gặp."

Không nên viết: "Chúng tôi là người đầu tiên tích hợp ontology vào Transformer."

# Kế hoạch nghiên cứu PA-OAT

Cập nhật: 17/12/2026. Trạng thái: chưa có thí nghiệm nào. Mọi ngưỡng và con số mục tiêu trong file này là đề xuất, chưa phải kết quả.

## 1. Tóm tắt

**Làm gì.** Dạy một Transformer nhỏ suy luận trên ontology bằng cách đưa *cấu trúc logic của tiên đề* vào attention, thay vì chỉ đưa *đồ thị nối các khái niệm*.

**Vì sao đáng làm.** Nhiều mô hình đã đưa đồ thị vào attention. HyKGA (11/2026) đã đưa tiên đề OWL vào attention, nhưng ontology của họ chỉ có 7 khái niệm và 7 quan hệ. Theo phần chúng tôi đọc được, họ không xử lý lượng từ ∃ và không thử trên ontology lạ. Đó là chỗ còn trống.

**Làm thế nào.** Chạy một thí nghiệm nhỏ trong 5 tuần đầu để xem ý tưởng có hiệu quả không. Có thì mới làm tiếp phần lớn.

**Khi nào xong.** 20 tuần, từ 21/12/2026 đến 09/05/2027. Nơi nộp ưu tiên là KR 2027.

## 2. Bài toán qua một ví dụ

Cho mô hình một ontology nhỏ:

```
Cat   ⊑ Mammal            mọi mèo là động vật có vú
Mammal ⊑ Animal           mọi động vật có vú là động vật
Bird ⊓ Mammal ⊑ ⊥         không con gì vừa là chim vừa là thú
Cat(Tom)                  Tom là mèo
```

Mô hình phải trả lời một trong ba nhãn:

| Câu hỏi | Nhãn đúng | Lý do |
|---|---|---|
| Tom là Animal? | Entailed (suy ra được) | Đi qua Cat, Mammal, Animal |
| Tom là Bird? | Contradicted (mâu thuẫn) | Tom là Mammal, mà Bird và Mammal loại trừ nhau |
| Tom có màu xám? | Unknown (chưa biết) | Không có thông tin; thiếu bằng chứng không có nghĩa là sai |

### Vì sao đồ thị là chưa đủ

Hai cặp dưới đây nối cùng các khái niệm với nhau, chỉ khác một ký hiệu logic, nhưng đáp án khác nhau:

| Tiên đề | Dữ kiện | Câu hỏi | Nhãn |
|---|---|---|---|
| A **⊓** B ⊑ C (vừa A vừa B thì là C) | A(x) | C(x)? | Unknown |
| A **⊔** B ⊑ C (A hoặc B thì là C) | A(x) | C(x)? | Entailed |
| A ⊑ **∃**r.B (có ít nhất một r là B) | A(x), r(x,y) | B(y)? | Unknown |
| A ⊑ **∀**r.B (mọi r đều là B) | A(x), r(x,y) | B(y)? | Entailed |

Một bias chỉ biết "A nối với C" không phân biệt được hai dòng trong mỗi cặp. Chúng tôi gọi đây là **cặp tối thiểu** và dùng chúng làm bài kiểm tra trực tiếp cho ý tưởng.

## 3. Câu hỏi nghiên cứu

| | Câu hỏi | Bị bác bỏ khi |
|---|---|---|
| **RQ-A** (chính) | Đưa cấu trúc tiên đề vào attention có giúp suy luận tốt hơn chỉ đưa cấu trúc đồ thị không, nhất là với chuỗi suy luận dài hơn lúc huấn luyện? | Bản có axiom bias (V3) không hơn bản chỉ có relation, type và graph bias (V2) trên tập suy luận sâu |
| **RQ-B** (chính) | Lợi ích đó có giữ được trên ontology chưa từng gặp không? | Chỉ hơn trên dữ liệu tổng hợp, mất hết trên ontology thật |
| **RQ-C** (phụ) | Dùng điểm của mô hình để chọn vài tiên đề rồi cho reasoner kiểm tra, có giữ được nhiều kết luận đúng hơn các cách chọn sẵn có không? | Không hơn BM25 ở cùng số tiên đề, hoặc phải giữ gần bằng cả module theo locality mới đủ chứng minh |

**Giả thuyết chính:** với cùng thông tin đầu vào, mô hình biết vai trò logic của từng thành phần trong tiên đề sẽ suy luận tốt hơn mô hình chỉ biết đồ thị, khi chuỗi suy luận dài hơn hoặc ontology lạ.

"Cùng thông tin đầu vào" là điều kiện bắt buộc: mọi mô hình đều được đọc đầy đủ các tiên đề, kể cả ký hiệu ⊓, ⊔, ∃, ∀. Nếu không, ta chỉ chứng minh được rằng có nhiều thông tin hơn thì tốt hơn.

## 4. Những gì đã có người làm

| Ý tưởng | Đã có ở | Phần còn lại cho ta |
|---|---|---|
| Cộng bias đồ thị vào attention | Graphormer, Relphormer | Không còn gì mới |
| Bias theo quan hệ hoặc loại | Shaw 2018, RAT-SQL, HGT | Không còn gì mới |
| Tiên đề OWL làm mask trong attention | HyKGA | Cấu trúc bên trong tiên đề: ⊓, ⊔, ∃, ∀, vai trái hay vai phải |
| Gate điều chỉnh theo ngữ cảnh | HyKGA (gate phụ thuộc trạng thái [CLS]) | Chỉ nên là ablation, không nên là đóng góp riêng |
| Thông tin logic trong attention | TEGA (logic bậc nhất, truy vấn trên KG) | Description Logic, tiên đề OWL |
| Mạng nơ-ron suy luận trên KB lạ | Ebrahimi 2018 (RDF) | Logic giàu hơn RDF |
| Mạng nơ-ron suy luận ontology | Hohenecker và Lukasiewicz 2020; FALCON (ALC) | So sánh attention theo đồ thị với theo tiên đề |

Ba công trình ở hai dòng cuối **không có trong báo cáo ban đầu**. Phản biện viên của KR hoặc ISWC gần như chắc chắn sẽ hỏi tới, nên phải đọc trong hai tuần đầu.

Công thức OAT ban đầu (ba bias cộng lại) được giữ làm mốc so sánh, không phải đóng góp.

### Đóng góp dự kiến

| | Đóng góp | Chỉ được tuyên bố khi |
|---|---|---|
| **1 (chính)** | Axiom bias: cách cho attention biết vai trò logic của từng thành phần trong tiên đề | V3 hơn V2 và hơn C1 trên suy luận sâu và ontology lạ |
| **2 (hỗ trợ)** | Bộ kiểm tra cặp tối thiểu, chia theo ontology và độ sâu, để biết mô hình hiểu logic hay chỉ nhìn kết nối | Nhãn được reasoner xác nhận và bộ kiểm tra phân biệt được V2 với V3 |
| **3 (hỗ trợ)** | Quy trình chọn tiên đề bằng mô hình rồi kiểm chứng bằng reasoner | Ở K = 10, chứng minh được nhiều câu hơn BM25 ít nhất 5 điểm phần trăm; và giữ được 95% kết luận với không quá một nửa số tiên đề của module theo locality |

Không tuyên bố: là người đầu tiên đưa ontology hoặc OWL vào attention; gate theo ngữ cảnh là ý tưởng mới; nhanh hơn reasoner.

## 5. Những điểm thay đổi so với báo cáo

1. **Từ bốn đóng góp ngang nhau xuống một đóng góp chính và hai đóng góp hỗ trợ.** Bốn đóng góp, 12 mô hình và 100.000 mẫu tự tạo là quá nhiều cho 20 tuần với một GPU.
2. **Định nghĩa lại "Contradicted".** Với câu hỏi dạng "C là con của D", từ "mâu thuẫn" không rõ nghĩa: nếu Cat và Bird loại trừ nhau, thêm "Cat ⊑ Bird" không gây mâu thuẫn, nó chỉ khiến lớp Cat rỗng. Vì vậy ba nhãn **chỉ dùng cho câu hỏi về cá thể** ("Tom là Bird?").
3. **"Unknown" không kiểm chứng được bằng một tập con tiên đề.** Nếu vài tiên đề đủ để suy ra kết luận thì kết luận đúng. Nhưng không suy ra được từ vài tiên đề thì chưa nói lên gì, vẫn phải xét toàn bộ ontology hoặc một module bảo toàn suy luận. Phần tiết kiệm ở RQ-C vì thế chỉ áp dụng cho Entailed và Contradicted.
4. **Không hứa "nhanh hơn reasoner".** Với ontology dạng đơn giản (họ EL), reasoner như ELK vốn đã rất nhanh. RQ-C đo việc chọn đúng tiên đề trước, tốc độ chỉ báo cáo kèm.
5. **Dùng DELTA_D trước khi tự xây benchmark lớn.** Bộ này đã có 384.000 mẫu, đủ ba nhãn, do HermiT gán nhãn, và theo bài báo có kèm lời giải thích cho đáp án.
6. **Thí nghiệm nhỏ đi trước.** Báo cáo xếp huấn luyện vào tuần 12. Plan này có kết quả đầu tiên ở tuần 5.
7. **Python làm chính, Rust chỉ dùng khi cần tốc độ.** Rust dành cho phần sinh và gán nhãn dữ liệu, và chỉ viết nếu HermiT chậm (điều kiện ở mục 6). Backend và giao diện tạm bỏ, vì không giúp trả lời câu hỏi nào ở mục 3.

## 6. Phạm vi và mô hình

**Logic:** ALC, gồm ⊓, ⊔, ¬, ∃, ∀ và quan hệ bao hàm, cộng với các dữ kiện về cá thể. Đây là mức nhỏ nhất chứa đủ hai cặp tối thiểu ở mục 2.

**Định nghĩa nhãn** cho câu hỏi "a thuộc lớp C?" trên ontology nhất quán O:

- Entailed: O suy ra C(a).
- Contradicted: O suy ra ¬C(a).
- Unknown: cả hai đều không.

**Công thức attention:**

OAT ban đầu (bản V2, mốc so sánh):

$$
\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + \alpha B_{rel} + \beta B_{type} + \gamma B_{graph} + M\right)V
$$

PA-OAT (bản V3, mô hình chính) thêm đúng một số hạng:

$$
\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + \alpha B_{rel} + \beta B_{type} + \gamma B_{graph} + \delta B_{axiom} + M\right)V
$$

- $QK^\top/\sqrt{d_k}$ là điểm attention thường, $M$ là mask.
- $\alpha, \beta, \gamma, \delta$ là hệ số của từng loại bias, giống nhau cho mọi câu hỏi. Ở V4, gate thay chúng bằng hệ số đổi theo câu hỏi.
- Báo cáo literature review gọi công thức đầu là "OAT v1". Trong plan này nó là **V2**, còn V1 là bản chỉ có graph bias.

Phần mới là $B_{axiom}[i,j]$, một số học được, tra theo ba đặc điểm của cặp token:

- hai token có nằm trong cùng một tiên đề không;
- vai trò của mỗi token (vế trái, vế phải, quan hệ, lớp đích của quan hệ);
- ký hiệu logic là nút chung gần nhất của hai token trong cây cú pháp. Ví dụ trong `A ⊓ B ⊑ C`, nút chung của A và B là ⊓, của A và C là ⊑.

**Các phiên bản cần huấn luyện:**

| Mã | Mô hình | Để trả lời |
|---|---|---|
| V0 | Transformer thường, đọc tiên đề dạng chuỗi | Mốc thấp nhất |
| V1 | V0 + graph bias (kiểu Graphormer) | Riêng đồ thị giúp được bao nhiêu |
| **V2** | **OAT ban đầu: relation + type + graph** | **Đối thủ trực tiếp của RQ-A** |
| **V3** | **V2 + axiom bias** | **Mô hình chính** |
| V4 | V3 + gate theo câu hỏi | Ablation |
| V5 | Kiểu HyKGA (mask + gate từ [CLS]) | Đối thủ gần nhất |
| V6 | Kiểu TEGA | Đối thủ gần thứ hai |
| C1 | V3 nhưng axiom bias gán ngẫu nhiên: xáo cả ba đặc điểm tra cứu (cùng tiên đề, vai trò, nút chung), cùng số tham số | Loại trừ khả năng hơn nhờ thêm tham số |

**So sánh quyết định là V3 với V2**, vì hai bản này chỉ khác nhau đúng phần axiom bias. Nếu so V3 với V1, phần hơn có thể đến từ relation hoặc type bias.

V5 và V6 là bản phỏng theo, phải ghi rõ như vậy trong bài. Relphormer và RAT-SQL để sau, chỉ làm khi còn thời gian.

**Cấu hình:** 6 lớp, 4 head, chiều ẩn 256, FFN 1024. Tên khái niệm được đổi thành ký hiệu trung tính (E1, E2...) nên từ vựng chỉ vài trăm token. Mô hình còn khoảng 5 triệu tham số thay vì 8,8 triệu như báo cáo tính với từ vựng 16.000, đủ nhỏ để huấn luyện trên RTX 3060 12GB sẵn có.

**Công cụ và ngôn ngữ:**

| Phần việc | Dùng | Ghi chú |
|---|---|---|
| Mô hình, huấn luyện, chấm điểm | Python, PyTorch | Không viết lại bằng Rust |
| Đọc file OWL | Python: Owlready2, DeepOnto hoặc py-horned-owl | Chọn một ở tuần 1 |
| Gán nhãn, kiểm chứng | HermiT, cần cài Java | Nguồn đáp án chuẩn của dự án |
| Sinh câu hỏi, đổi tên, tạo cặp tối thiểu | Python trước, Rust nếu chậm | Gọi Rust từ Python qua PyO3 và maturin |

**Khi nào viết phần Rust.** Đo tốc độ HermiT ở tuần 3, sau khi đã giữ một máy ảo Java chạy sẵn (không khởi động lại cho từng câu) và chạy song song. Nếu vẫn dưới 1 câu mỗi giây, tức hơn 8 giờ cho 30.000 câu của pilot, thì viết bằng Rust một reasoner ALC nhỏ cho ontology dưới 40 tiên đề. Nếu nhanh hơn mức đó thì không viết.

**Điều kiện để dùng nhãn do Rust gán:**

- Khớp hoàn toàn với HermiT trên ít nhất 5.000 câu, đủ ba nhãn và có cả cặp tối thiểu. Lệch một câu cũng phải tìm ra nguyên nhân.
- Chỉ dùng cho tập huấn luyện. Validation và test luôn do HermiT gán nhãn.

Không thay HermiT bằng các reasoner Rust có sẵn như `whelk-el` (OWL 2 EL) hay `reasonable` (OWL 2 RL), vì chúng không bao phủ hết ALC.

## 7. Dữ liệu

| Tập | Nội dung | Vai trò |
|---|---|---|
| **D1** | Ontology ALC tổng hợp, 10 đến 40 tiên đề, nhãn do HermiT gán (phần huấn luyện có thể dùng Rust, xem mục 6). Pilot khoảng 30.000 câu hỏi | Huấn luyện và kiểm tra có kiểm soát |
| **D2** | DELTA_D, 384.000 mẫu | Kiểm tra trên dữ liệu của người khác |
| **D3** | Module trích từ ontology thật (Gene Ontology, FoodOn, HPO), gắn thêm cá thể giả | Kiểm tra RQ-B |

**Nơi lấy dữ liệu** (kiểm tra ngày 17/12/2026):

| Nguồn | Tải ở đâu | Giấy phép | Dùng để |
|---|---|---|---|
| Pizza ontology | [pizza.owl](https://protege.stanford.edu/ontologies/pizza/pizza.owl) | CC BY 3.0 | Làm quen: nhỏ, có sẵn loại trừ, ∃ và ∀ |
| DELTA_D | [datasets.zip trong repo](https://github.com/angelosps/DELTA) | Không thấy ghi, cần hỏi tác giả | D2 |
| Gene Ontology | [trang tải](https://geneontology.org/docs/download-ontology/); lấy `go-plus.owl`, bản đầy đủ tiên đề nhất | CC BY 4.0 | D3 |
| FoodOn | [foodon.owl](https://purl.obolibrary.org/obo/foodon.owl) | CC BY 4.0 | D3 |
| Human Phenotype Ontology | [hp.owl](https://purl.obolibrary.org/obo/hp.owl) | [Giấy phép riêng](https://hpo.jax.org/app/license), cần đọc | D3 |
| ORE 2015 | [Zenodo, 725 MB](https://zenodo.org/records/18578) | CC BY-NC-ND 4.0 | Tùy chọn. Chỉ thử nội bộ, không phát hành lại bản đã sửa |

**Độ sâu** của một câu hỏi là số tiên đề trong lời giải thích nhỏ nhất. Huấn luyện với độ sâu tối đa 4, kiểm tra với độ sâu 5 đến 7. Câu Unknown không có lời giải thích, nên lấy độ sâu của câu Entailed gốc mà nó được tạo ra từ đó.

**Năm quy tắc chống kết quả ảo:**

1. Chia train, validation, test **theo ontology**, không chia theo câu hỏi.
2. Không đưa kết quả của reasoner vào đầu vào hay vào bias. Reasoner chỉ dùng để gán nhãn.
3. Câu hỏi không được trùng nguyên văn một tiên đề có sẵn, trừ nhóm độ sâu 1.
4. Mẫu Unknown phải "suýt đúng": lấy một mẫu Entailed rồi bỏ bớt tiên đề cho đến khi không còn suy ra được. Nếu không, mô hình chỉ cần đoán Unknown khi thấy hai khái niệm không nối nhau.
5. Một mô hình chỉ đọc câu hỏi, không đọc ontology, phải đạt xấp xỉ mức đoán ngẫu nhiên. Nếu cao hơn thì dữ liệu đang lộ đáp án.

## 8. Cách đánh giá

**Chỉ số chính:** macro-F1 trên ba nhãn, ở hai tập khó là *suy luận sâu* và *ontology lạ*.

**Chỉ số phụ:**

- Tỷ lệ cặp tối thiểu trả lời đúng **cả hai** vế.
- F1 riêng của nhãn Unknown.
- Cho RQ-C: tỷ lệ câu hỏi vẫn chứng minh được khi chỉ giữ K tiên đề điểm cao nhất. So với BM25 ở cùng K. So với module theo locality bằng *số tiên đề cần giữ*, vì module này về lý thuyết đã giữ đủ mọi kết luận về các ký hiệu trong câu hỏi, không thể hơn nó về tỷ lệ.

**Độ tin cậy:** 3 seed ở pilot, 5 seed ở thí nghiệm chính, báo cáo khoảng tin cậy 95% của mức chênh lệch. Khi bootstrap, lấy mẫu lại theo ontology chứ không theo câu hỏi, vì các câu hỏi cùng một ontology không độc lập. Mỗi lần bootstrap lấy lại cả seed lẫn ontology.

**Hai tập suy luận sâu riêng biệt**, sinh từ các ontology khác nhau: *sâu-dev* dùng để chọn siêu tham số và xét Cổng 1; *sâu-test* chỉ mở một lần ở giai đoạn 4, khi cấu hình đã chốt.

## 9. Lịch trình và các cổng quyết định

Giữ khung 20 tuần của báo cáo, sắp lại thứ tự công việc.

| Giai đoạn | Tuần | Ngày | Việc chính | Sản phẩm |
|---|---|---|---|---|
| 1. Đọc và chốt định nghĩa | 1–2 | 21/12–03/01 | Đọc 6 bài ở mục 11; cài reasoner; kiểm tra 10 ví dụ làm tay | Bảng prior art, bản định nghĩa, reasoner chạy được |
| 2. Pilot | 3–5 | 04/01–24/01 | Bộ sinh D1; đo tốc độ HermiT ở tuần 3 và quyết định có viết phần Rust không; huấn luyện V0, V1, V2, V3, C1 | Bảng kết quả pilot |
| **Cổng 1** | | **24/01** | **Ý tưởng có tín hiệu không?** | |
| 3. Đủ mô hình | 6–8 | 25/01–14/02 | V4, V5, V6; chuẩn bị D2 và D3. Có nghỉ Tết (mùng 1 là 06/02) | Toàn bộ mô hình qua test |
| 4. Thí nghiệm chính | 9–12 | 15/02–14/03 | 5 seed trên D1, D2, D3; ablation | Bảng kết quả chính |
| **Cổng 2** | | **14/03** | **Lợi ích có giữ trên ontology lạ không?** | |
| 5. Chọn tiên đề và kiểm chứng | 13–15 | 15/03–04/04 | RQ-C: xếp hạng tiên đề, gọi reasoner, so với BM25 và module | Đường cong theo K |
| **Cổng 3** | | **04/04** | **Nộp ở đâu?** | |
| 6. Viết bài | 16–18 | 05/04–25/04 | Bản thảo, hình, phần hạn chế | Bản nộp |
| 7. Dự phòng | 19–20 | 26/04–09/05 | Sửa, đóng gói mã nguồn và dữ liệu | Gói tái lập |

**Cổng 1, đi tiếp khi đạt cả ba:**

- V3 hơn V2 ít nhất 3 điểm macro-F1 trên tập sâu-dev, và khoảng tin cậy 95% của mức chênh không chứa 0.
- V3 hơn C1, khoảng tin cậy 95% cũng không chứa 0, tức là lợi ích không đến từ số tham số.
- V0 chưa vượt 95%, tức là bài toán còn chỗ để cải thiện.

**Chưa kết luận được** (khoảng tin cậy chứa cả 0 lẫn 3): chấm cặp tối thiểu cho V2, V3, C1, rồi chạy lại đúng một lần với 5 seed trên tập sâu-dev mới, giữ nguyên ngưỡng. Không chạy thêm seed cho đến khi số đẹp.

**Không đạt:** dành một tuần tìm nguyên nhân. Nếu vẫn không có tín hiệu, chuyển trọng tâm sang RQ-C, dùng điểm từ mô hình tốt nhất đang có (kể cả V2) và ngưỡng ở mục 4; hoặc viết bài phân tích vì sao axiom bias không giúp. Không tăng kích thước mô hình để "cứu" kết quả.

**Cổng 2:** nếu V3 chỉ hơn trên D1, thu hẹp tuyên bố về dữ liệu tổng hợp và nhắm workshop.

**Cổng 3, nơi nộp:**

| Nơi | Hạn | Ghi chú |
|---|---|---|
| KR 2027 | Tóm tắt 23/04, bài 28/04/2027 | Ngày từ KRportal; trang chính thức chưa đăng hạn, phải kiểm tra lại |
| ISWC 2027 | Chưa tìm thấy thông báo | Kiểm tra lại vào tháng 2 |
| ESWC 2027 | 17/12/2026 | Không kịp |

## 10. Rủi ro chính

| Rủi ro | Dấu hiệu sớm | Cách xử lý |
|---|---|---|
| Bài toán quá dễ, mô hình nào cũng đạt điểm cao. Bài DELTA cho thấy DeBERTa đã làm tốt trên DELTA_D | V0 trên 95% | Tăng độ sâu, thêm cặp tối thiểu, giảm dữ liệu huấn luyện |
| Đã có người làm axiom bias tương tự, nhất là nhóm Transformer trên cây cú pháp (mã nguồn, AST) | Tìm thấy khi đọc tài liệu tuần 1–2 | Trích dẫn và định vị lại vào phần suy luận DL |
| Ontology thật ít tiên đề loại trừ, nên gần như không có mẫu Contradicted | Đếm ngay khi tải D3 | Chọn ontology khác, hoặc báo cáo D3 với hai nhãn |
| HermiT quá chậm khi sinh dữ liệu | Dưới 1 câu mỗi giây ở tuần 3 | Giữ máy ảo Java chạy sẵn, chạy song song; vẫn chậm thì viết reasoner ALC nhỏ bằng Rust theo điều kiện ở mục 6 |
| Phần Rust kéo dài, làm trễ pilot | Chưa khớp HermiT sau một tuần | Dừng phần Rust, giảm pilot xuống khoảng 10.000 câu và dùng HermiT |
| Gate tốn bộ nhớ: ghép vector cho mọi cặp ở 512 token cần khoảng 0,8GB mỗi mẫu mỗi lớp | Hết VRAM | Tách thành tổng từng phần trước sigmoid; kết quả tương đương vì lớp trong là tuyến tính |

## 11. Việc của tuần đầu (21/12–27/12)

1. Cài Java. Máy đã có RTX 3060 12GB, Python 3.11, PyTorch 2.6 dùng được CUDA và Rust 1.100, nhưng **chưa có Java**, mà HermiT cần Java.
2. Chạy được ví dụ Tom ở mục 2 qua HermiT (thư viện DeepOnto hoặc Owlready2) và nhận đúng ba nhãn.
3. Viết tay 10 ví dụ, gồm cả hai cặp tối thiểu, và cho reasoner xác nhận.
4. Đọc theo thứ tự: HyKGA, TEGA, DELTA, Ebrahimi 2018, Hohenecker 2020, FALCON. Mỗi bài ghi nửa trang: họ làm gì, khác ta ở đâu, có mã nguồn không.
5. Tìm thêm nhóm "Transformer trên cây cú pháp" để đánh giá rủi ro trùng ý tưởng.
6. Mở thử `datasets.zip` của DELTA: có tiên đề dạng hình thức không, có lời giải thích không, chia tập thế nào, giấy phép gì.

**Xong tuần 1 khi:** 10 ví dụ khớp với reasoner và có ghi chú cho ít nhất HyKGA và TEGA.

## 12. Những điều còn chưa chắc

- **OntoURL:** con số 36.159 mẫu và 43 ontology trong báo cáo khớp với bộ dữ liệu trên Hugging Face. Bản arXiv v3 ghi 57.303 câu hỏi và 40 ontology, nhiều khả năng do khác phiên bản. Khi trích phải ghi rõ phiên bản. Bộ này thiết kế cho LLM nên chưa dùng trong plan.
- **DELTA_D:** nguồn gốc là arXiv 2311.08941; bài 2410.09613 mà báo cáo trích là bản workshop sau đó. Chưa thấy giấy phép dữ liệu.
- **HyKGA:** phần phương pháp mới đọc qua bản tóm tắt tự động, chưa đối chiếu nguyên văn công thức 23 và 24. Cần đọc trực tiếp trước khi viết Related Work.
- **Tính mới của axiom bias:** chưa tìm thấy bài trùng, nhưng đó là kết quả của vài lượt tìm kiếm, không phải khảo sát hệ thống.

## 13. Thuật ngữ

| Từ | Nghĩa |
|---|---|
| Ontology | Bộ khái niệm và quy tắc logic về một lĩnh vực |
| Tiên đề (axiom) | Một quy tắc trong ontology, ví dụ "mọi mèo là động vật có vú" |
| Cá thể (individual) | Một đối tượng cụ thể, ví dụ Tom |
| Reasoner | Phần mềm suy luận logic chính xác, ví dụ HermiT, ELK |
| Attention bias | Số cộng thêm vào điểm attention để mô hình chú ý nhiều hoặc ít hơn tới một cặp token |
| Lời giải thích (justification) | Tập tiên đề nhỏ nhất đủ để suy ra kết luận |
| Module theo locality | Phần ontology trích ra mà vẫn giữ các suy luận về một nhóm khái niệm |
| Ablation | Bỏ từng thành phần để xem nó đóng góp bao nhiêu |
| Seed | Số khởi tạo ngẫu nhiên; chạy nhiều seed để biết kết quả có ổn định không |

## 14. Nguồn đã kiểm tra

- [HyKGA, Technologies 14(11):734](https://www.mdpi.com/2227-7080/14/11/734) và [mã nguồn](https://github.com/GUEDDES/HyKGA-Neuro-Symbolic-Graph-Transformers-withOntology-Guided-Attention) (giấy phép MIT theo repo)
- [TEGA, ACL 2025](https://aclanthology.org/2025.acl-long.274) và [mã nguồn](https://github.com/HKUST-KnowComp/TEGA)
- [DELTA, arXiv 2311.08941](https://arxiv.org/abs/2311.08941) và [dữ liệu](https://github.com/angelosps/DELTA)
- [NeurOWL, arXiv 2607.15776](https://arxiv.org/abs/2607.15776)
- [Ebrahimi và cộng sự 2018, arXiv 1811.04132](https://arxiv.org/abs/1811.04132)
- [Hohenecker và Lukasiewicz, JAIR 2020](https://jair.org/index.php/jair/article/view/11661)
- [FALCON, arXiv 2208.07628](https://arxiv.org/abs/2208.07628)
- [OntoURL, arXiv 2505.11031](https://arxiv.org/abs/2505.11031) và [dữ liệu](https://huggingface.co/datasets/XiaoZhang98/OntoURL)
- [DeepOnto, arXiv 2307.03067](https://arxiv.org/abs/2307.03067)
- [KR 2027](https://kr.org/KR2027/), [KRportal](https://www.krportal.org/), [ESWC 2027](https://2027.eswc-conferences.org/important-dates/)

Các công trình khác ở mục 4 (Graphormer, Relphormer, Shaw, RAT-SQL, HGT) lấy từ báo cáo ban đầu, chưa kiểm tra lại.

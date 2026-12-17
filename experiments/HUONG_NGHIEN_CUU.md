# PA-OAT có học được vai trò của lượng từ không?

Đây là đề xuất thí nghiệm và ghi chép kiểm tra ban đầu. Giữ nguyên các tiêu chí trong [PLAN.md](../PLAN.md). Người dùng sẽ chọn bộ dữ liệu nghiên cứu.

## 1. Kết quả kiểm tra cách đọc đầu ra

Dùng [readout.py](readout.py) trên bộ 240 câu có sẵn, SHA-256 `cce50c185d18394993ed7c1d54d154954e3063a6c712455707d6102d96139477`. Chạy từ thư mục gốc bằng PowerShell trên máy có CUDA.

```powershell
& .\.venv\Scripts\python.exe -m experiments.readout
```

Mỗi lần khởi tạo lại V3 tiny, chỉ đổi vị trí lấy vector đầu ra. Vị trí 0 là CLS, vị trí 2 là tên lớp trong câu hỏi. Cùng seed, thứ tự mẫu, AdamW, learning rate 0,0005, batch 16. Ghi nhận epoch 2 và 30 cố định. Script chỉ đọc dữ liệu, giữ các trọng số trong RAM và VRAM, không thay đổi checkpoint.

Bảng dưới ghi macro-F1 ở epoch 30, làm tròn từng lần chạy. Cột cuối chấm đúng cả hai vế của cặp. Các cột có hậu tố `-varied` trong đầu ra chương trình đếm số ontology nhận ít nhất hai dự đoán khác nhau trong ba câu hỏi. Chỉ số này đo phản ứng với truy vấn, không đo độ đúng.

| Seed | Vector | Train (144) | Dev (36) | Deep-dev (36) | Cặp đúng |
|---|---|---:|---:|---:|---:|
| 42 | CLS | 0,179 | 0,207 | 0,167 | 0/12 |
| 43 | CLS | 0,167 | 0,156 | 0,167 | 0/12 |
| 44 | CLS | 0,167 | 0,167 | 0,167 | 0/12 |
| 42 | Lớp | 1,000 | 0,218 | 0,277 | 0/12 |
| 43 | Lớp | 1,000 | 0,283 | 0,243 | 0/12 |
| 44 | Lớp | 1,000 | 0,370 | 0,237 | 0/12 |

Cả ba lần dùng vector lớp đều khớp tập train. Điểm deep-dev thấp và 0/12 cặp cho thấy chưa có bằng chứng mô hình nắm quy tắc. Trên tập train mỗi ontology có ba truy vấn cùng cá thể và khác lớp, nên cách đọc này có thể giúp nhớ tên lớp. Đây là so sánh nội bộ V3. Không dùng nó để quyết định Cổng 1.

## 2. Đâu là phần đáng nghiên cứu?

[DELTA](https://arxiv.org/abs/2311.08941) đã nghiên cứu suy luận Description Logic bằng Transformer. [TEGA](https://aclanthology.org/2025.acl-long.274/) khai thác cấu trúc truy vấn logic. [HyKGA](https://www.mdpi.com/2227-7080/14/11/734) dùng mask từ ontology cho phân tích quan hệ. [AST-Transformer](https://arxiv.org/abs/2112.01184) khai thác cấu trúc cây trong biểu diễn mã. Đây là khảo sát có mục tiêu, chưa đủ để tuyên bố ưu tiên phát minh.

Câu hỏi đề xuất là liệu liên kết trực tiếp lượng từ trong tiên đề với vị trí nguồn và đích của dữ kiện quan hệ có giúp Transformer dự đoán đúng cho cá thể được hỏi, kể cả khi đổi tên ký hiệu và tăng độ sâu.

Với A(x), r(x,y), hỏi B(y). Từ A ⊑ ∀r.B suy ra B(y). Với A ⊑ ∃r.B, đối tượng thỏa B có thể là một cá thể khác. Khi chỉ có các tiên đề này, B(y) là Unknown. Nếu thay bằng r(y,x), cả hai phiên bản đều cho Unknown. Trường hợp đổi chiều buộc mô hình xét vai trò từng cá thể. Nếu thêm B(y) độc lập, cả hai phiên bản đều Entailed. Nhờ đó có thể kiểm tra lối tắt luôn đổi nhãn khi gặp ký hiệu mới.

### Thí nghiệm tiếp theo

1. Chốt cùng cách đọc truy vấn cho mọi biến thể. Thử kết hợp vector của lớp và cá thể. Kiểm tra lại sau khi đổi tên nhất quán và đảo thứ tự tiên đề. Luôn đo độ đúng cùng tỷ lệ giữ nguyên dự đoán.
2. Giữ V2, V3, C1. Thêm đối chứng chỉ có thông tin khoảng cách và vị trí trên cây cú pháp. Chạy lại so sánh V3 với V2 và C1 theo mục 9 của PLAN.md. Cố định ngân sách huấn luyện và tiêu chí chọn checkpoint.
3. Thử thêm một bias giữa hai tiên đề khi ký hiệu quan hệ trùng nhau. Mã hóa loại lượng từ, vị trí bên trái hoặc phải của phép bao hàm, hướng cạnh, và việc cá thể được hỏi trùng đầu nào. Chỉ dùng cú pháp. Không dùng nhãn, lời giải hoặc bao đóng từ HermiT. Không cấm cứng attention vì các tiên đề khác có thể cung cấp bằng chứng.
4. So phiên bản này với V3, với một bản chỉ biết trùng tên quan hệ, và một bản xáo đặc trưng mới cùng số tham số. Lần lượt bỏ thông tin hướng và lượng từ. Nếu chỉ trùng tên đã đạt tương đương, chưa thể quy lợi ích cho ngữ nghĩa lượng từ.
5. Chỉ số chính là macro-F1 trên suy luận sâu. Báo cáo thêm tỷ lệ đúng cả hai vế theo loại cặp, F1 Unknown và độ ổn định khi đổi tên. Bootstrap theo ontology và seed. Tách tập phát triển và tập kiểm tra độc lập. Phân biệt độ sâu chuỗi chứng minh với độ lồng biểu thức lớp.

## 3. Khi nào dùng học tăng cường?

[Learning to Reason in Large Theories without Imitation](https://arxiv.org/abs/1905.10501) đã dùng học tăng cường cho chứng minh định lý. [Magnushammer](https://proceedings.iclr.cc/paper_files/paper/2024/hash/ab5f5f22e3e09f4424592ffb06840ab0-Abstract-Conference.html) đã dùng Transformer chọn tiền đề. Giá trị cần kiểm tra ở PA-OAT là chọn tuần tự các tiên đề bổ sung cho nhau với ngân sách hữu hạn trong logic thế giới mở.

Huấn luyện bộ xếp hạng có giám sát trước nếu có lời giải. Với ontology nhất quán, chính sách quan sát truy vấn, tập đã chọn và ngân sách còn lại. Mỗi bước chọn thêm một tiên đề, yêu cầu kiểm chứng hoặc chuyển sang kiểm tra đầy đủ. Thử REINFORCE với baseline trừ thưởng trung bình. Chỉ thưởng thành công khi tập con tự chứng minh được kết luận dương hoặc âm trước bước dự phòng. Trừ chi phí theo số tiên đề và số lần gọi HermiT. Dùng kết quả kiểm chứng làm phản hồi cho chính sách, giữ riêng thí nghiệm dự đoán ba nhãn.

Nếu tập con chưa chứng minh được, phải xét toàn bộ ontology hoặc module bảo toàn suy luận trước khi xác nhận Unknown. Không thưởng cho kết quả do bước dự phòng tìm ra. So với BM25, xếp hạng có giám sát và chọn tham lam ở cùng K và số lần kiểm chứng. Báo cáo tỷ lệ chứng minh được trước dự phòng trên các câu có kết luận dương hoặc âm, tỷ lệ dự phòng trên mọi câu và thời gian toàn quy trình. Nếu học tăng cường không hơn xếp hạng có giám sát với cùng ngân sách, giữ giải pháp đơn giản hơn.

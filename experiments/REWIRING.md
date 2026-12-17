# PA-OAT 5.2.3 · Huấn luyện phản thực bằng hoán đổi cá thể

**Kết quả chính.** Dùng các phản thực giữ nguyên tần suất token chưa cải thiện độ nhạy với liên kết. Cả ba nhánh đều đúng 0/108 bộ ba deep-dev. Các checkpoint được chọn cũng đúng 0/220 bộ ba hoán đổi trên tập học ở từng seed. Khi chỉ học thuộc 16 bộ ba và tăng ngân sách tối ưu, kết quả của nhánh hoán đổi đạt 10–15 bộ ba. Hai thí nghiệm có điều kiện học khác nhau.

## Cơ sở nghiên cứu và giả thuyết

- [PAWS, Zhang và cộng sự, NAACL 2019](https://aclanthology.org/N19-1131/) dùng các cặp có độ trùng từ vựng cao. [Min và cộng sự, ACL 2020](https://aclanthology.org/2020.acl-main.212/) khảo sát tăng cường dữ liệu bằng đảo chủ ngữ và tân ngữ. Với PA-OAT, hoán đổi cá thể giữa hai dữ kiện có thể thay đổi kết luận hoặc giữ nguyên. Phải kiểm tra cả hai tình huống.
- [Winoground, Thrush và cộng sự, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Thrush_Winoground_Probing_Vision_and_Language_Models_for_Visio-Linguistic_Compositionality_CVPR_2022_paper.pdf) dùng các chú thích có cùng từ để kiểm tra khả năng kết hợp. [Same Text, Different Bindings, Yoon và Lim, bản thảo 2026](https://arxiv.org/abs/2612.12618) kiểm tra bộ nhớ quan hệ bằng cách đổi liên kết giữa các thực thể và giá trị. Đây là các bài toán khác, cùng gợi ý kiểm soát chặt thông tin bề mặt.
- [PairCFR, Qiu và cộng sự, ACL 2024](https://aclanthology.org/2024.acl-long.646/) nêu rủi ro tập trung quá mức vào phần đã sửa. Ở đây dùng lại loss paired của [5.2.1](COUNTERFACTUAL.md) để khảo sát tác động của dữ liệu. Không tái lập loss tương phản của PairCFR và chưa tuyên bố tính mới.

**Giả thuyết kiểm tra.** Nếu tín hiệu thêm hoặc mất token cản trở mô hình học liên kết, huấn luyện bằng các bộ ba có tần suất token giống hệt nhau có thể giúp mô hình đổi phán đoán đúng lúc khi đổi liên kết. Chỉ số chính là số bộ ba trả lời đúng toàn bộ. Phép kiểm tra dùng lại [giai đoạn 5.2.2](FAILURE_DIAGNOSIS.md), nên đây là chẩn đoán đã được quan sát trước, chưa phải test độc lập.

## Phép biến đổi và kiểm toán

Ví dụ xét truy vấn Mammal(Tom) với quy tắc Cat ⊑ Mammal.

| Phiên bản | Dữ kiện | Nhãn |
|---|---|---|
| Gốc | Cat(Tom), Dog(Bob), Grey(Liz) | entailed |
| Phản thực | Cat(Bob), Dog(Tom), Grey(Liz) | unknown |
| Đối chứng | Cat(Tom), Dog(Liz), Grey(Bob) | entailed |

[Trình sinh](build_rewiring.py) chỉ hoán đổi hai vị trí cá thể khác nhau trong hai dữ kiện isa hoặc edge. Giữ truy vấn, mọi quy tắc, thứ tự tiên đề và kiểu của từng vị trí. Toàn bộ dãy token chỉ thay đổi đúng hai vị trí. Loại kết quả có tiên đề trùng, ontology mất nhất quán hoặc đối chứng đẳng cấu với đầu vào khi tính cả truy vấn. Ưu tiên các hoán đổi có cá thể hỏi. Dừng tìm khi đủ bốn ứng viên đối chứng và đủ phản thực, hoặc hết ứng viên.

Một hoán đổi vừa bỏ dữ kiện cũ vừa thêm dữ kiện mới. Tính đơn điệu không buộc kết luận cũ phải đi qua unknown. Trên deep-dev có một ca entailed chuyển thẳng sang contradicted. Các bộ ba dùng học chỉ chứa chuyển đổi qua unknown để khớp nhãn đích của giai đoạn 5.2.1. Ngay cả khi bỏ ca chuyển cực này, số cặp đúng vẫn là 0/105 cho từng nhánh.

| Phần | Ontology | Câu gốc | Bộ ba mỗi phương pháp | Cùng kiểu và vị trí đối số giữa phản thực và đối chứng hoán đổi |
|---|---:|---:|---:|---:|
| Học | 38 | 114 | 220 | 156 |
| Kiểm định nội bộ | 8 | 24 | 47 | 27 |
| Tổng | 46 | 138 | 267 | 183 |

Dùng seed 523 tách theo ontology từ 138 câu sạch. Không đưa lại sáu câu đã cách ly. Kiểm tra đẳng cấu theo tên có kiểu và thứ tự đối số giữa các phần, với dev, deep-dev, pairs gốc và các thử thách hoán đổi. Không phát hiện xung đột. Phép kiểm tra này không bao phủ mọi cách viết tương đương logic. Không thay đổi tệp smoke.jsonl, SHA-256 `cce50c185d18394993ed7c1d54d154954e3063a6c712455707d6102d96139477`.

[Kiểm toán độc lập](audit_rewiring.py) phát lại các phép sửa, kiểm tra mã token sau encode và gọi HermiT 1.206 lần gồm 138 bản gốc và 4 biến thể cho từng bộ trong 267 bộ ba ghép cặp. Trong quá trình tìm ứng viên, đã bỏ 172 đề xuất mất nhất quán và hai đối chứng đẳng cấu. Không phải mọi cặp hoán đổi đều khớp kiểu vị trí đối số. Đây là một hạn chế dù tất cả giữ nguyên tần suất từng ký hiệu.

[Dữ liệu học](../runs/phase523/dataset/fit_triplets.jsonl) · [Kiểm định nội bộ](../runs/phase523/dataset/validation_triplets.jsonl) · [Manifest](../runs/phase523/dataset/manifest.json) · [Nhật ký kiểm toán](../runs/phase523/dataset/audit.json)

## Đối chứng và kết quả

[Huấn luyện](train_rewiring.py) dùng V3 tiny, set, bound, readout class, AdamW 0,0005, dropout 0,1. Cả ba nhánh khởi tạo từ đầu với seed 42, 43, 44. Mỗi epoch có 114 bộ ba, batch tối đa 16 bộ ba, 20 epoch tương ứng 160 bước. Các nhánh dùng cùng thứ tự nguồn, nhãn đích, số lần gặp từng nhãn, padding và loss CE cân bằng + 0,25 × biên xếp hạng + 0,10 × JS. Nhánh mixed luân phiên mỗi dạng can thiệp trên từng biến thể nên mỗi biến thể có số lượt thêm/xóa và hoán đổi bằng nhau qua 20 epoch.

Chọn checkpoint theo tổng số bộ ba đúng trên 47 bộ ba thêm/xóa và 47 bộ ba hoán đổi kiểm định, khi hòa ưu tiên tổng CE thấp hơn rồi epoch sớm hơn. Không chọn theo dev, deep-dev hay pairs. Khác biệt về phân chia train và chọn checkpoint khiến số liệu 5.2.2 không phải đối chứng trực tiếp.

| Nhánh | Epoch chọn theo seed 42, 43, 44 | Macro-F1 dev | Macro-F1 deep-dev | Đúng cặp hoán đổi đổi nhãn | Đúng bộ ba hoán đổi | Đúng cặp đổi nhãn của giai đoạn 5 |
|---|---|---:|---:|---:|---:|---:|
| old · thêm/xóa | 10, 5, 9 | 22,63% | 25,92% | 0/108 | 0/108 | 2/300 |
| swap · hoán đổi | 2, 8, 1 | 17,47% | 18,87% | 0/108 | 0/108 | 4/300 |
| mixed · luân phiên | 19, 13, 9 | 19,00% | 25,92% | 0/108 | 0/108 | 5/300 |

- Mỗi nhánh có 36 câu deep-dev × 3 seed. Với 108 ca bắt buộc đổi kết luận và 108 đối chứng giữ nhãn, cả ba nhánh đều không đổi dự đoán lần nào. Trong số các ca phải đổi, số câu đúng ban đầu là 36, 36 và 33 theo thứ tự bảng.
- Độ lệch tuyệt đối lớn nhất giữa ba xác suất trước và sau hoán đổi làm đổi nhãn, lấy trung bình qua 108 lượt, lần lượt là 0,0000977, 0,0000249 và 0,0000847. Có thay đổi rất nhỏ trong điểm số nhưng không đổi nhãn.
- Cả chín checkpoint được chọn đều đúng 0/47 bộ ba hoán đổi kiểm định và 0/220 bộ ba hoán đổi train. Kiểm định đã bị chi phối bởi khả năng giải bộ ba thêm/xóa. Nhánh swap dự đoán cùng một nhãn cho cả 36 câu deep-dev ở seed 42 và 44.
- Chạy lại sáu phép kiểm tra giai đoạn 5 cho 2.357 can thiệp mỗi checkpoint. Mỗi nhánh giữ nguyên dự đoán ở 2.880 lượt đổi tên, đúng 0/36 cặp tối thiểu và đúng lần lượt 1, 0, 2 trong 138 bộ ba xóa. 300 lượt cần đổi kết luận là phép thử thêm, xóa hoặc thay toán tử, tách khỏi 108 lượt hoán đổi. Những lượt cùng ontology và cùng câu có tương quan.

[Bảng kết quả](../runs/phase523/evidence/comparison.json) · [Hoán đổi trên deep-dev và pairs](../runs/phase523/evidence/shortcuts.json) · [Sáu phép thử](../runs/phase523/evidence/summary.json)

## Học thuộc trên cùng 16 ontology

Vì cả chín checkpoint đều thất bại trên bộ ba hoán đổi train, chạy thêm [thử nghiệm học thuộc](rewiring_capacity.py). Cố định 16 câu từ 16 ontology phần học, mỗi nhóm can thiệp cũ có bốn câu. Mỗi nhánh có đúng cùng nguồn, nhãn và seed. Học toàn bộ 48 đầu vào bằng CE, AdamW, tắt dropout và weight decay, tốc độ học 0,001 rồi giảm cosine từ bước 250. Đo mỗi 10 bước, dừng khi đúng hết ở hai lần đo liên tiếp hoặc khi đạt 500 bước.

![Học thuộc 16 bộ ba theo seed](../runs/phase523/capacity.png)

| Kiểu | Đúng trọn bộ ở bước 160 | Đúng trọn bộ ở lần đo cuối | Bước dừng |
|---|---|---|---|
| Thêm/xóa | 5, 3, 7 | 16, 13, 16 | 360, 500, 410 |
| Hoán đổi | 2, 1, 0 | 15, 11, 10 | 500, 500, 500 |

[Nhật ký học thuộc](../runs/phase523/capacity/summary.json). Các seed đều học được một phần liên kết. Không seed nào khớp toàn bộ 16 bộ ba hoán đổi. Đây là khả năng ghi nhớ trên train, chưa nói lên độ chính xác trên ontology mới.

## Quyết định nghiên cứu

Ưu tiên kiểm tra đường truyền thông tin giữa **cặp lớp và cá thể truy vấn** với các dữ kiện trước khi thêm RL. Mô hình hiện đọc từ vị trí lớp. Thí nghiệm kế tiếp nên so sánh đọc lớp, đọc cá thể và kết hợp cả hai trên cùng dữ liệu, cùng số bước, có đối chứng số tham số. Theo dõi tỷ lệ đúng trọn bộ ba hoán đổi qua từng epoch, tách khỏi bộ ba thêm/xóa. Chưa có bằng chứng đủ để kết luận readout là nguyên nhân.

## Tái lập

Dùng môi trường dự án cùng smoke.jsonl và thư mục runs/phase521/dataset đã tạo ở [5.2.1](COUNTERFACTUAL.md). Tệp trong runs là sản phẩm chạy cục bộ.

~~~powershell
$py = ".\.venv\Scripts\python.exe"
$out = "runs/rewire-$(Get-Date -Format yyyyMMdd-HHmmss)"
& $py -m experiments.build_rewiring --out "$out/dataset"
& $py -m experiments.audit_rewiring --dataset "$out/dataset"
& $py -m experiments.train_rewiring --dataset "$out/dataset" --out "$out/models"
$models = foreach ($arm in "old","swap","mixed") {
    foreach ($seed in 42,43,44) { "$out/models/$arm-$seed/best.pt" }
}
& $py -m experiments.evidence_dependency @models --out "$out/evidence"
& $py -m experiments.diagnose_shortcuts --evidence "$out/evidence"
& $py -m experiments.compare_rewiring --dataset "$out/dataset" --evidence "$out/evidence"
& $py -m experiments.rewiring_capacity --dataset "$out/dataset" --out "$out/capacity"
& $py -m pytest -q
~~~

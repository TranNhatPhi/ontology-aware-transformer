page(28,'Phản biện lý thuyết','Ba nhãn có trái với logic OWL?','Cách gán nhãn hiện tại phù hợp với suy luận cổ điển trên ontology nhất quán và câu hỏi về cá thể. Ba nhãn mô tả tri thức suy ra từ O. Chúng không yêu cầu gán giá trị chân lý thứ ba cho một phát biểu trong từng mô hình. [1, 13]','Kiểm tra  /  HermiT trên các ví dụ A(x), r(x,y) và O nhất quán. Nguồn chuẩn  /  W3C [1, 13].','PHẢN VÍ DỤ')
h('Phân biệt chưa biết với sai')
p('Nếu O không suy ra q và cũng không suy ra ¬q thì có mô hình của O trong đó q đúng và mô hình khác trong đó q sai. Một ontology mâu thuẫn không có mô hình. Vì vậy phải kiểm tra nhất quán trước khi dùng ba nhãn.')
tb(['Khẳng định dễ sai','Phản ví dụ hoặc điều kiện cần'],[['“Có ∃r.B và r(x,y) thì y thuộc B.”','Với A(x), A ⊑ ∃r.B, r(x,y), lấy thêm đích z thuộc B và cho y ngoài B. Cũng có thể cho y thuộc B. HermiT trả Unknown cho B(y).'],['“Mọi đích là B nghĩa là có ít nhất một đích.”','A(x), A ⊑ ∀r.B cho phép x không có cạnh r nào. Khi thiếu cạnh tới y, HermiT trả Unknown cho B(y).'],['“Tên khác nhau luôn chỉ hai cá thể khác nhau.”','OWL không mặc định tên duy nhất. Thay tên trong một dữ kiện tạo khả năng khác nhau, chưa chứng minh hai cá thể khác nhau.'],['“Cat và Bird loại trừ nhau thì Cat ⊑ Bird luôn làm O mâu thuẫn.”','Nếu chưa buộc Cat có phần tử, Cat rỗng vẫn thỏa hai điều kiện. Khi thêm Cat(Tom), mâu thuẫn mới bị bắt buộc.']],[39,61])
h('Vì sao không thể suy ra Unknown từ top-K?')
p('Với S chỉ chứa A(x), HermiT trả Unknown khi hỏi B(x). Thêm A ⊑ B để có O, câu trả lời thành Entailed. Theo tính đơn điệu, S suy ra q thì O chứa S cũng suy ra q. Chiều ngược lại không đúng.')
note('Ranh giới của chứng minh','Có thể xác nhận Entailed hoặc Contradicted từ tập con đủ mạnh khi O nhất quán. Chưa chứng minh được trong tập con phải dẫn tới “chưa đủ bằng chứng”, không tự động gán Unknown.',True)
finish()
page(29,'Phản biện lý thuyết','Đảo tiên đề làm đổi dự đoán','Một ontology có cùng các tiên đề phải giữ nguyên hệ quả logic khi đổi thứ tự liệt kê. Phép thử trên toàn bộ tệp đã đảo ngược danh sách axioms của từng câu, giữ query và tên ký hiệu nguyên vẹn, rồi chạy lại HermiT và V3 tiny trên CPU. [1, 14]','Thực đo  /  runs/V3-tiny-42/best.pt, model.eval(), argmax, không huấn luyện lại. Đảo thứ tự đúng một lần.','KẾT QUẢ KIỂM TRA')
tb(['Tập','Câu','HermiT đổi nhãn','V3 đổi nhãn','Tỷ lệ V3 đổi'],[['Train','144','0','15','10,42%'],['Dev','36','0','2','5,56%'],['Deep-dev','36','0','8','22,22%'],['Pairs','24','0','0','0,00%'],['Toàn bộ','240','0','25','10,42%']],[24,12,24,21,19])
p('Ví dụ trên deep-dev, E39(i10) có nhãn Contradicted. Mạng chuyển từ Contradicted sang Entailed khi đảo danh sách. Trên tập này, chênh lệch điểm softmax tuyệt đối lớn nhất chỉ khoảng 0,004. Hai lớp sát điểm nhau đủ làm argmax đổi.')
h('Hai cơ chế cần tách khi sửa')
p('*Vị trí toàn chuỗi.* Embedding vị trí tuyệt đối thay đổi khi di chuyển tiên đề. Kiến trúc hiện tại không bảo đảm bất biến theo hoán vị. Có thể mã hóa vị trí cục bộ trong từng tiên đề rồi tổng hợp tập tiên đề bằng cơ chế bất biến. [14]')
p('*Quan hệ đầu tiên được giữ.* Trong features.py, links.setdefault() ghi hướng liên kết đầu tiên. Cho cả E0 ⊑ E1 và E1 ⊑ E0, mã hướng từ E0 đến E1 đổi từ 2 sang 3 khi đảo thứ tự. Đây là phản ví dụ riêng, chưa chứng minh nó gây ra 25 lần đổi trên bộ mẫu.')
note('Cách khắc phục và kiểm tra lại','Lưu tập các hướng hoặc mã đa nhãn thay vì lấy hướng đầu tiên. Trộn thứ tự khi train, giữ nguyên vị trí nội bộ của toán tử có hướng. Đo cả F1 và tỷ lệ đổi dự đoán trên nhiều hoán vị. Mạng luôn đoán một lớp cũng có thể đạt 0% thay đổi.')
p('Kết quả đo độ nhạy với thứ tự. 25 lần đổi không đồng nghĩa với 25 lỗi mới, vì một dự đoán sai có thể chuyển thành đúng. Không coi 240 câu phụ thuộc cùng nguồn là 240 thí nghiệm độc lập.')
finish()
page(30,'Phản biện lý thuyết','Độ sâu đang lẫn với độ dài','Train có tối đa 99 token, deep-dev có tối thiểu 116 token. Với bảng vị trí học được, các hàng từ chỉ số 99 trở lên chưa nhận tín hiệu học theo vị trí từ token thật. Mọi mẫu sâu đều dùng những hàng này.','Kiểm tra trực tiếp  /  độ dài từ encode(), cấu trúc vế trái/phải trong smoke.jsonl. Tham khảo [2, 12].','YẾU TỐ GÂY NHIỄU')
def lengthfig(y):
    for i,(n,a,b,col) in enumerate([('Train',68,99,teal),('Dev',71,98,teal),('Deep-dev',116,169,blue),('Pairs',36,40,ochre)]):
        yy=y+21+26*i
        lab(L,yy+4,n,10,'B',navy)
        start=L+77
        line(start,yy,start+380,yy,linec,1)
        rect(start+a*2,yy-5,(b-a)*2+2,10,col,3)
        lab(start+a*2-5,yy+4,a,9,'B',gray,'r');lab(start+b*2+7,yy+4,b,9,'B',gray)
    line(start+198,y+1,start+198,y+115,navy,.8)
    lab(start+198,y+128,'99 token  /  tối đa của train',9,'B',navy,'m')
fig(lengthfig,135)
h('Tách hai yếu tố bằng thiết kế 2 × 2')
tb(['Bằng chứng','Chuỗi ngắn','Chuỗi dài'],[['Nông','Mức tham chiếu.','Thêm nhiễu không đổi nhãn để đo ảnh hưởng độ dài.'],['Sâu','Giữ bằng chứng dài, bớt nhiễu để khớp khoảng token khả thi.','Đánh giá khi cả hai cùng tăng.']],[22,37,41])
p('Chọn các khoảng độ dài có phần giao khả thi giữa hai mức sâu. Giữ biến thể chung nguồn trong một tập. Xác nhận lại nhãn và độ sâu sau biến đổi. Có thể thử vị trí tương đối hoặc cố định, rồi so với vị trí học được trong cùng điều kiện.')
h('Còn một thay đổi về cấu trúc lượng từ')
p('Đếm theo từng dòng train, ∃ xuất hiện trực tiếp ở vế trái 318 lần và ở vế phải 0 lần. ∀ xuất hiện ở vế phải 270 lần và vế trái 0 lần. Các ontology lặp theo câu hỏi. Đây là số lượt xuất hiện, không phải số quy tắc độc lập.')
note('Điều cần sửa trước khi kết luận','Cặp ∃/∀ đặt cả hai ở vế phải. Riêng ∃ ở vị trí này chưa gặp khi học. Hãy báo cáo riêng khả năng xử lý cấu trúc đã gặp và chuyển sang tổ hợp mới. Điểm 0/12 chưa giải thích được nguyên nhân thất bại.',True)
finish()
page(31,'Phản biện lý thuyết','Những kết luận cần thu hẹp','Điểm yếu chính hiện nay là khoảng cách giữa điều mô hình được thiết kế để làm và điều thí nghiệm thật sự chứng minh. Dưới đây là cách phát biểu có thể bảo vệ trước phản biện.','Cơ sở  /  paoat/model.py, features.py, train.py và tài liệu [1, 2, 12, 15].','KHUYẾN NGHỊ')
tb(['Phát biểu quá mạnh','Kiểm tra hoặc phát biểu thay thế'],[['“V2 không thể phân biệt ∃ và ∀.”','Tensor token đầu vào vẫn khác. Chỉ các kênh đồ thị, quan hệ và loại có thể giống nhau. Hỏi xem bias bổ sung giúp học tốt hơn bao nhiêu.'],['“Một lớp attention là một bước chứng minh.”','Attention toàn cục có thể trộn nhiều tiên đề cùng lúc. Độ sâu bằng chứng đếm tiên đề. Số lớp mạng là biến kiến trúc riêng.'],['“Hệ số δ lớn chứng minh kênh tiên đề quan trọng.”','Điểm phụ thuộc tích δB. Nhân bảng với 2 rồi chia δ cho 2 giữ nguyên tích. Cần loại bỏ từng kênh, huấn luyện lại và so tác động.'],['“C1 ngang V3 nên ý tưởng chắc chắn sai.”','C1 giữ số tham số và phân bố mã, nhưng phá cả vị trí số 0. Hai bản có thể cùng chưa học được. Thêm đối chứng giữ nguyên cờ chung tiên đề rồi xáo vai trò.'],['“Attention cao là lời giải.”','Đó là tín hiệu của mô hình. Dùng HermiT kiểm tra tập con có đủ không, rồi kiểm tra tính cần thiết bằng cách loại từng tiên đề. [15]'],['“Mô hình đạt điểm cao nên là reasoner đúng và đầy đủ.”','Kết quả phân loại chỉ đo tập đã kiểm tra. Muốn bảo đảm truy vấn cụ thể, dùng bộ suy luận phù hợp với miền logic đã khai báo.']],[39,61])
h('Một ví dụ phản chứng cho tiêu chí cặp tối thiểu')
p('Với A(x), r(x,y), nếu thêm B(y) độc lập, cả A ⊑ ∃r.B lẫn A ⊑ ∀r.B đều cho Entailed khi hỏi B(y). HermiT xác nhận cả hai. Luôn đổi nhãn khi toán tử đổi cũng là một lối tắt.')
note('Thứ tự ưu tiên sửa','Đầu tiên kiểm tra bất biến và độ dài. Sau đó cân bằng vị trí lượng từ và thêm các cặp giữ nhãn. Cuối cùng mới so V2, V3, C1 và kiến trúc mới. Chưa cần RL để sửa những vấn đề này.')
finish()
page(32,'Tra cứu','Chẩn đoán lỗi theo triệu chứng','Bắt đầu từ lớp phát sinh lỗi. Nếu HermiT gán sai nhãn kỳ vọng, kiểm tra ý nghĩa tiên đề trước khi xem optimizer. Nếu chỉ số thấp dù kiểm thử qua, quay lại phân bố dữ liệu và hành vi mô hình.','Thực hành  /  Các lệnh bên dưới chỉ đọc cấu hình và thống kê tệp. Chạy từ thư mục gốc.','THỰC HÀNH')
tb(['Triệu chứng','Việc cần kiểm tra và xử lý'],[['PowerShell không chạy & $python','Đặt lại biến theo trang 4, dùng Test-Path $python. Nếu thiếu .venv, kiểm tra thư mục hiện tại.'],['Java cảnh báo nhóm CPU','Đọc kết quả cuối của check. Cảnh báo OpenJDK có thể giới hạn tài nguyên CPU. Nếu JVM không khởi động, kiểm tra jdk4py, JPype và HermiT.jar.'],['InconsistentOntology','Tách mẫu lỗi. Tìm hai khẳng định xung đột hoặc vi phạm loại trừ. Không chuyển thành Unknown.'],['KeyError / quá nhiều tên','Soát tên chuẩn và cú pháp toán tử. Nếu vượt giới hạn, cần đổi từ vựng, phiên bản bộ mã hóa và huấn luyện lại.'],['Ontology crosses splits','Nhóm theo nguồn rồi chia lại toàn bộ biến thể. Không sửa riêng ID nhằm vượt kiểm tra.'],['Input exceeds max_len','Kiểm tra kích thước. Nếu cần thu gọn, dùng module bảo toàn suy luận hoặc kiểm chứng lại. Không cắt thẳng cuối chuỗi.'],['CUDA out of memory','Giảm batch từ 16 xuống 8 hoặc 4, xem độ dài lớn nhất và đo lại đỉnh bộ nhớ.'],['F1 Unknown bằng 0','Đếm dự đoán từng nhãn, đo theo độ dài, kiểm tra câu thiếu bằng chứng, cách đọc query và số lần cập nhật.']],[36,64])
code(r'''$python = ".\.venv\Scripts\python.exe"
Test-Path $python
& $python -m pip show torch jdk4py jpype1 owlready2
$check = "from paoat.data import load; d=load('data/generated/smoke.jsonl');"
$check += "print({k:len(v) for k,v in d.items()})"
& $python -c $check''')
note('Đầu ra thống kê dự kiến','train 144, dev 36, deep-dev 36 và pairs 24. Nếu khác, đối chiếu SHA-256 trước khi so điểm với các bảng trong tài liệu.')
finish()
page(33,'Tra cứu','Danh sách nghiệm thu một lần chạy','Dùng bảng này khi chuyển từ bộ chạy thử sang nguồn do bạn chọn. Ghi ngày, mã nguồn, phiên bản dữ liệu và người thực hiện. Mỗi quyết định thay đổi cấu hình cần có lý do và tập dùng để đưa ra quyết định.','Dấu vân tay dưới đây chỉ áp dụng cho tệp smoke.jsonl đã đo. So sánh không phân biệt chữ hoa, chữ thường.','THỰC HÀNH')
tb(['Thời điểm','Bằng chứng cần lưu'],[['Trước nhập','Nguồn, giấy phép, phiên bản, kiểu truy vấn, phạm vi logic được hỗ trợ, quy tắc loại mẫu.'],['Sau nhập','Số lượng theo nhãn và nhóm, độ dài, độ sâu, dạng lượng từ, số mẫu lỗi hoặc mâu thuẫn, mã băm tệp.'],['Sau chia','Danh sách nhóm không giao nhau, cặp cùng tập, kiểm tra đổi tên và thứ tự, tập test được giữ riêng.'],['Trước train','Chỉ số chính, baseline, seed, ngân sách, cách chọn epoch, quy tắc dừng và ngưỡng quyết định.'],['Sau train','Câu lệnh, phiên bản thư viện, GPU, thời gian, bộ nhớ đỉnh, best.pt, metrics.json và predictions.jsonl.'],['Khi báo cáo','Điểm theo seed, chênh lệch ghép cặp, khoảng tin cậy, lỗi từng lớp, tỷ lệ cặp đúng và chi phí dự phòng.']],[27,73])
h('Đối chiếu đúng tệp chạy thử')
code('''SHA-256   data/generated/smoke.jsonl
cce50c185d18394993ed7c1d54d154954e3063a6c712455707d6102d96139477''')
p('Nếu cần tái tạo bộ tổng hợp để kiểm tra, dùng một đường dẫn mới. Ví dụ dưới đây chỉ là lệnh tùy chọn. Hãy giữ tệp gốc và so mã băm. Khác kiểu xuống dòng giữa các hệ điều hành cũng có thể làm mã băm thay đổi.')
code(r'''$dest = "data/generated/check-$(Get-Date -Format yyyyMMdd-HHmmss).jsonl"
& $python -m paoat generate --path $dest --groups 48 --seed 42
Get-FileHash $dest -Algorithm SHA256''')
note('Phân biệt hai loại seed','Seed của generate điều khiển dữ liệu. Seed của train điều khiển khởi tạo và thứ tự học. Khi so kiến trúc, giữ nguyên tệp dữ liệu cho các seed mô hình. Không chọn lại mẫu sau khi thấy điểm.')
finish()
page(34,'Tra cứu','Tài liệu và nguồn kiểm chứng','Bấm tên công trình để mở bản gốc. Số liệu của PA-OAT lấy từ tệp trong dự án và các kiểm tra trực tiếp. Tài liệu ngoài cung cấp định nghĩa, nền tảng thuật toán và phương pháp đối chứng.','Bản ghi ngày 17.12.2026  /  Phạm vi rà soát có mục tiêu, chưa phải tổng quan hệ thống hay xác nhận ưu tiên phát minh.','THAM KHẢO')
refs=[
('W3C • OWL 2 Web Ontology Language Direct Semantics','https://www.w3.org/TR/owl2-direct-semantics/'),
('Vaswani và cộng sự • Attention Is All You Need','https://arxiv.org/abs/1706.03762'),
('Ying và cộng sự • Do Transformers Really Perform Bad for Graph Representation?','https://arxiv.org/abs/2106.05234'),
('Loshchilov & Hutter • Decoupled Weight Decay Regularization','https://arxiv.org/abs/1711.05101'),
('scikit-learn • f1_score, định nghĩa F1 và cách gộp macro','https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html'),
('Poulis và cộng sự • Transformers in the Service of Description Logic-based Contexts','https://arxiv.org/abs/2311.08941'),
('Zheng và cộng sự • Enhancing Transformers for Generalizable First-Order Logical Entailment','https://aclanthology.org/2025.acl-long.274/'),
('AST-Transformer • Encoding Abstract Syntax Trees Efficiently for Code Summarization','https://arxiv.org/abs/2112.01184'),
('HyKGA • Neuro-Symbolic Graph Transformers with Ontology-Guided Attention','https://www.mdpi.com/2227-7080/14/11/734'),
('Bansal và cộng sự • Learning to Reason in Large Theories without Imitation','https://arxiv.org/abs/1905.10501'),
('Magnushammer • A Transformer-Based Approach to Premise Selection','https://proceedings.iclr.cc/paper_files/paper/2024/hash/ab5f5f22e3e09f4424592ffb06840ab0-Abstract-Conference.html'),
('Cawley & Talbot • On Over-fitting in Model Selection and Subsequent Selection Bias','https://www.jmlr.org/papers/v11/cawley10a.html'),
('W3C • OWL 2 Primer, thế giới mở và định danh cá thể','https://www.w3.org/TR/owl2-primer/'),
('Lee và cộng sự • Set Transformer, mạng bất biến theo hoán vị','https://arxiv.org/abs/1810.00825'),
('Jain & Wallace • Attention is not Explanation','https://aclanthology.org/N19-1357/')]
def references(y):
    for i,(t,url) in enumerate(refs):
        yy=y+30*i;line(L,yy,W-L,yy,linec,.6)
        lab(L,yy+19,f'[{i+1}]',10,'B',teal)
        lab(L+32,yy+19,t,10.4,'R',navy,'l',A-54)
        lab(W-L-1,yy+19,'→',11,'M',teal,'r');link(L,yy,A,28,url)
fig(references,450)
note('Tra cứu trong thư mục dự án','PLAN.md ghi mục tiêu và ngưỡng. Thư mục paoat/ chứa quy trình. Các tệp tests/ mô tả kiểm thử. Mở runs/ để xem kết quả gốc và experiments/HUONG_NGHIEN_CUU.md để đối chiếu thử nghiệm đầu ra. Mã nguồn chưa tích hợp các đề xuất ở trang 24 đến 27.')
finish()

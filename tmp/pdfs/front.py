c.bookmarkPage('p1');c.addOutlineEntry('01   PA-OAT','p1',0)
rect(0,0,W,H,navy);rect(L,52,37,4,aqua)
lab(L+49,58,'SỔ TAY KỸ THUẬT     /     17.12.2026',10,'B',aqua)
lab(L,165,'PA-OAT',79,'D',white)
lab(L,220,'Từ dữ liệu đến đánh giá',37,'D',white)
lab(L,263,'Transformer suy luận trên ontology',19,'R',aqua)
lab(L,295,'Lý thuyết, mã nguồn và thực hành với PyTorch và HermiT',13,'R','#DAE5F1')
for i,j in [(0,1),(1,2),(2,3),(2,4)]:
    ns=[(78,509),(207,509),(348,509),(487,417),(487,603)]
    x,y=ns[i];a,b=ns[j]
    line(x,y,a,b,'#7192B1' if j!=4 else '#F2A376',2)
for (x,y),t,r in zip(ns,['Tom','Cat','Mammal','Animal','Bird'],[32,33,46,40,35]):
    col=('#FFC598' if t=='Bird' else aqua if t=='Tom' else white)
    dot(x,y,r+1,col);dot(x,y,r,navy);lab(x,y+5,t,14,'B',col,'m')
lab(144,496,'thuộc',10,'R',white,'m');lab(271,496,'⊑',16,'M',white,'m')
lab(402,444,'⊑',16,'M',white,'m')
lab(365,586,'loại trừ',11,'B','#FFC598')
line(L,682,W-L,682,'#4D6682')
for i,(val,unit) in enumerate([('240','câu hỏi chạy thử'),('05','biến thể mô hình'),('29','kiểm thử đã qua')]):
    x=L+i*177; lab(x,733,val,31,'D',white);lab(x,755,unit,11,'R','#B6D4E5')
lab(L,806,'PHIÊN BẢN THỰC NGHIỆM     /     DỮ LIỆU TỔNG HỢP',9,'B',aqua)
lab(W-L,806,'MỤC LỤC   →',10,'B',white,'r');jump(W-L-88,783,93,33,2)
c.showPage()

page(2,'Bắt đầu','Cách dùng sổ tay','Đọc từ trang 3 để hiểu toàn bộ quy trình. Nếu đã có môi trường trên máy, bắt đầu tại trang 4, sau đó chuyển đến trang 18 để chạy thử. Bấm vào một dòng dưới đây để mở phần tương ứng.','Mỗi trang có liên kết về mục lục ở góc dưới bên trái. Các số trong ngoặc vuông chỉ tài liệu ở trang 34.','ĐIỀU HƯỚNG')
def contents(y):
    for j,(n,end,title,detail) in enumerate([
    (3,4,'Quy trình và môi trường','Hai luồng xử lý, lệnh kiểm tra trong PowerShell'),
    (5,7,'Bài toán và nhãn chuẩn','Logic ALC, ví dụ Tom, kiểm chứng bằng HermiT'),
    (8,10,'Dữ liệu đầu vào','Cấu trúc JSONL, sinh mẫu và chia theo ontology'),
    (11,14,'Tiền xử lý và mã hóa','Chuẩn hóa tên, cây cú pháp, bốn ma trận và ghép lô'),
    (15,16,'Lý thuyết Transformer','Self-attention, khối encoder và các phiên bản đối chứng'),
    (17,19,'Huấn luyện và dự đoán','Hàm mất mát, AdamW, checkpoint, hậu xử lý'),
    (20,23,'Kiểm thử và đánh giá','29 kiểm thử, macro-F1, kết quả thật và thử nghiệm đầu ra'),
    (24,25,'Thiết kế thí nghiệm','Tập test độc lập, khoảng tin cậy và tối ưu bộ nhớ'),
    (26,27,'Hướng nghiên cứu','Liên kết lượng từ với dữ kiện và học tăng cường'),
    (28,31,'Phản biện lý thuyết','Phản ví dụ, đặc tính bất biến, yếu tố gây nhiễu và cách sửa'),
    (32,34,'Tra cứu','Chẩn đoán lỗi, quy trình nghiệm thu và nguồn tham khảo')]):
        yy=y+j*45;line(L,yy,W-L,yy)
        lab(L,yy+26,f'{n:02d} - {end:02d}',11,'B',teal)
        lab(L+75,yy+17,title,12,'B',navy)
        lab(L+75,yy+33,detail,10,'R',gray)
        lab(W-L-5,yy+26,'→',14,'M',teal,'r');jump(L,yy,A,43,n)
fig(contents,495)
note('Đọc đúng trạng thái','“Đã triển khai” mô tả code đang có. “Kết quả” dùng số thực đo. “Đề xuất” và “Kế hoạch” là việc cần kiểm tra tiếp. Bộ dữ liệu nghiên cứu chính thức vẫn do bạn lựa chọn.')
finish()
page(3,'Bắt đầu','Một câu hỏi, hai cách trả lời','Trong ví dụ xuyên suốt, ta biết Tom là mèo và hỏi Tom có phải chim không. Cùng một đầu vào có thể đi qua bộ suy luận logic để lấy đáp án chuẩn hoặc qua mạng nơ-ron để dự đoán.','Mã nguồn  /  paoat/__main__.py, reasoner.py, train.py, predict.py')
h('Luồng 1  /  Tìm đáp án chuẩn')
bar([('JSON','tiên đề + câu hỏi'),('OWL API','tạo ontology'),('HermiT','xét nhất quán'),('Nhãn chuẩn','contradicted')])
p('Lệnh *label* chuyển các biểu thức thành đối tượng logic. HermiT kiểm tra xem giả định Tom là chim có gây mâu thuẫn không. Câu trả lời đúng theo những gì đã khai báo trong ontology.')
h('Luồng 2  /  Học từ nhãn rồi dự đoán')
bar([('Mã hóa','token + cặp'),('Transformer','học biểu diễn'),('Phân loại','3 điểm thô'),('Softmax','chọn nhãn')])
p('Khi huấn luyện, mạng so sánh dự đoán với nhãn chuẩn để sửa trọng số. Khi dùng *predict*, mạng chỉ cần câu hỏi, tiên đề và trọng số đã lưu. Điểm cao nhất không thay thế chứng minh logic.')
tb(['Giai đoạn','Đọc gì?','Tạo ra gì?'],[['Gán nhãn','Ontology O và câu hỏi q','Một trong ba nhãn hoặc báo lỗi'],['Huấn luyện','Các dòng train và dev','Trọng số tốt nhất trên dev'],['Đánh giá','Checkpoint, đầu vào, nhãn thật','Điểm số và từng dự đoán'],['Suy luận mới','Một JSON và best.pt','Nhãn dự đoán cùng ba điểm']],[25,35,40])
note('Quy tắc xuyên suốt','Chỉ axioms và query được mã hóa làm đầu vào mạng. Nhãn, lời giải, độ sâu và mã ontology phục vụ huấn luyện hoặc kiểm tra sau dự đoán.')
finish()
page(4,'Bắt đầu','Chạy ví dụ đầu tiên trên Windows','Mở PowerShell ở thư mục dự án. Mỗi cửa sổ mới cần đặt lại biến $python để trỏ tới đúng môi trường. Các lệnh dưới đây chỉ đọc ví dụ, trọng số và kiểm tra cài đặt.','Đối chiếu  /  requirements.txt, README.md, examples/tom.json và môi trường Windows x64 hiện tại.','THỰC HÀNH')
code(r'''Set-Location C:\OAT-ontology
$python = ".\.venv\Scripts\python.exe"
& $python -m paoat --help
& $python -m paoat check
& $python -m paoat label examples/tom.json
& $python -m pytest -q''')
tb(['Kiểm tra','Kết quả trên máy này'],[['Python và PyTorch','Python 3.11.9, PyTorch 2.6.0+cu124, RTX 3060 12 GB'],['Logic','Java 21 trong jdk4py, JPype1 1.8.1, Owlready2 0.50'],['check và label','10/10 HermiT checks passed. Nhãn của Bird(Tom) là contradicted.'],['pytest','29 passed. Đây là số kiểm thử phần mềm đã qua.']],[30,70])
h('Nếu thiết lập trên máy mới')
p('Dùng Python 3.11 x64. Tạo môi trường mới ở một bản sao sạch. Máy hiện tại dùng PyTorch CUDA sẵn có của Python gốc qua tùy chọn --system-site-packages. Môi trường tách biệt cần cài PyTorch phù hợp phần cứng.')
code(r'''python -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python -c "import torch; print(torch.__version__, torch.cuda.is_available())"''')
note('Điểm kiểm tra','Nếu CUDA trả về False, chạy train với --device cpu để kiểm tra luồng. Nếu Java báo giới hạn nhóm bộ xử lý nhưng check vẫn đạt 10/10, lưu cảnh báo khi đo tốc độ. Không cần đổi cấu hình hệ thống chỉ để chạy ví dụ.')
finish()

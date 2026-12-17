page(17,'Huấn luyện','Mạng học qua mỗi bước ra sao?','Mỗi mẫu có một nhãn đúng y và ba điểm thô z. Mạng được huấn luyện có giám sát. Cross-entropy phạt việc gán xác suất thấp cho nhãn thật. Train truyền thẳng logits vào cross_entropy để thư viện xử lý ổn định.','Mã nguồn  /  paoat/train.py • train(). Thuật toán AdamW [4].','THUẬT TOÁN')
eq('p(k) = exp(zₖ) / Σⱼ exp(zⱼ)           L = − (1/B) Σᵢ log pᵢ(yᵢ)')
p('Với ba lớp có xác suất bằng nhau, mất mát một mẫu là ln(3) ≈ 1,099. Nếu p của nhãn đúng tăng lên 0,8, mất mát giảm còn khoảng 0,223. Giá trị trên batch là trung bình các mẫu.')
tb(['Thứ tự','Thao tác','Tác dụng'],[['01','zero_grad','Xóa gradient cũ trước batch mới.'],['02','forward','Từ ids và pairs, tính ba logits cho mỗi câu.'],['03','cross_entropy','Đo sai khác với lớp thật. Không softmax hai lần.'],['04','backward','Dùng quy tắc dây chuyền để tính đạo hàm theo các tham số.'],['05','clip_grad_norm_','Giới hạn chuẩn gradient toàn cục ở 1,0. Dừng khi phát hiện giá trị không hữu hạn.'],['06','AdamW.step','Dùng trung bình động của gradient và bình phương gradient để cập nhật trọng số.']],[14,26,60])
h('AdamW và một vòng qua dữ liệu')
p('AdamW tách bước giảm trọng số khỏi cập nhật theo gradient thích nghi. Code đặt learning rate cố định 0,0005 và dùng mặc định PyTorch cho các tham số còn lại. Chưa có scheduler, warm-up hay dừng sớm.')
p('Một epoch duyệt hết tập train đã xáo. Với 144 câu và batch 16, có 9 bước cập nhật mỗi epoch. Lần chạy tiny hai epoch chỉ có 18 bước. Loss báo cáo theo số mẫu để batch cuối nhỏ hơn không bị tính quá trọng số.')
note('Dấu hiệu cần theo dõi','Nếu loss train giảm nhưng dev mất điểm, xem phân bố dự đoán và điểm từng lớp trước khi tăng epoch. Đừng chọn epoch bằng tập test.')
finish()
page(18,'Huấn luyện','Chạy lại mà vẫn giữ kết quả cũ','Các lệnh dùng tệp smoke.jsonl hiện có. Đường dẫn đầu ra có dấu thời gian để giảm nguy cơ ghi đè. Chạy từ thư mục gốc. Cả năm biến thể tiny sẽ lần lượt học trên cùng một tệp.','Lệnh thực tế  /  python -m paoat train --help. Tệp gốc không cần sinh lại để chạy các lệnh trên.','THỰC HÀNH')
code(r'''$python = ".\.venv\Scripts\python.exe"
$data = "data/generated/smoke.jsonl"
$out = "runs/replay-$(Get-Date -Format yyyyMMdd-HHmmss)"
Get-FileHash $data -Algorithm SHA256
& $python -m paoat train --data $data --out $out --preset tiny --epochs 2''')
p('Mặc định phiên bản V0, V1, V2, V3, C1, seed 42, batch 16. Chọn CUDA nếu sẵn có. Để chạy riêng V3 đầy đủ một epoch, dùng lệnh sau. PowerShell truyền các phần tử trong mảng bằng @opts.')
code(r'''$opts = @("--data",$data,"--out",$out,"--versions","V3",
          "--preset","full","--epochs","1","--device","cuda")
& $python -m paoat train @opts
Get-ChildItem $out
Get-Content "$out/V3-tiny-42/metrics.json"''')
h('Cách chọn và đọc checkpoint')
p('Sau mỗi epoch, model.eval() tắt dropout. evaluate() không tính gradient. Chỉ lưu best.pt khi macro-F1 trên dev cao hơn kỷ lục trước đó. Nếu bằng nhau, giữ epoch sớm hơn. Cuối cùng nạp lại best.pt để chấm dev, deep-dev và pairs.')
tb(['Tệp trong thư mục phiên bản','Nội dung'],[['best.pt','Trọng số, phiên bản, preset, seed và epoch. Thiếu trạng thái optimizer để tiếp tục chính xác một lần train.'],['metrics.json','Lịch sử loss, F1, ma trận nhầm lẫn, SHA-256 và epoch tốt nhất.'],['predictions.jsonl','Mã ontology, câu hỏi, nhãn thật, dự đoán, split và pair_id.']],[40,60])
note('Lưu ý khi tái lập','Cùng --out, phiên bản, preset và seed sẽ dùng lại thư mục. Ghi cả câu lệnh và môi trường. Seed giống nhau không bảo đảm kết quả giống từng bit giữa các máy.',True)
finish()
page(19,'Hậu xử lý','Đọc dự đoán và kiểm chứng lại','Lệnh predict nạp checkpoint trên CPU, chuẩn hóa tên đầu vào, gọi encode(), tắt dropout rồi dùng softmax và argmax. Lệnh label gọi HermiT độc lập. So hai đầu ra để biết dự đoán có khớp với suy luận hay không.','Đo lại  /  examples/tom.json với runs/V3-tiny-42/best.pt • paoat/predict.py và reasoner.py.','KẾT QUẢ')
code(r'''$python = ".\.venv\Scripts\python.exe"
$ckpt = "runs/V3-tiny-42/best.pt"
& $python -m paoat predict examples/tom.json $ckpt
& $python -m paoat label examples/tom.json''')
def scorebars(y):
    for j,(s,pct) in enumerate([('Entailed',.3345757),('Contradicted',.3556734),('Unknown',.3097509)]):
        yy=y+j*32
        lab(L,yy+14,s,11,'B',navy);rect(L+110,yy+2,316,14,pale,3)
        rect(L+110,yy+2,316*pct,14,teal if j==1 else '#7596AD',3)
        lab(W-L,yy+14,f'{100*pct:.2f}%'.replace('.',','),11,'B',teal if j==1 else gray,'r')
    lab(L+110,y+104,'0%',9,'R',gray);lab(L+426,y+104,'100%',9,'R',gray,'r')
fig(scorebars,111)
p('Đầu ra lớn nhất là *Contradicted, 35,57%*. HermiT cũng trả contradicted. Khoảng cách giữa hai lớp đứng đầu chỉ khoảng 2,11 điểm phần trăm. Một câu trùng đáp án không đủ cho thấy mô hình đáng tin cậy.')
h('Hậu xử lý cho quy trình đánh giá')
p('*Giữ đủ ba điểm.* Sắp theo đúng thứ tự lớp. Với logits hữu hạn, argmax trên logits cho cùng nhãn với argmax sau softmax. evaluate() chỉ lưu nhãn. Nếu cần hiệu chuẩn, hãy bổ sung xuất logits và khớp tham số hiệu chuẩn trên tập dev dành riêng.')
p('*Đối chiếu từng lỗi.* Ghép dự đoán với dữ liệu nguồn qua split, ontology_id và query. Khi có bản ghi trùng, bổ sung ID dòng ổn định. Gắn cờ dự đoán khác HermiT rồi phân tích theo toán tử, độ sâu và độ dài.')
note('Không nhầm hai loại bất định','Unknown có nghĩa logic cụ thể. Mạng thiếu tự tin có thể yêu cầu kiểm chứng thêm, nhưng không được tự chuyển mọi dự đoán có điểm thấp thành Unknown.',True)
finish()
page(20,'Kiểm thử','Các kiểm thử bảo đảm điều gì?','Đợt chạy hiện tại qua 29 kiểm thử tự động. Lệnh check dùng lại 10 ví dụ logic trong bộ kiểm thử, do đó không cộng thành 39 trường hợp độc lập. Kiểm thử phần mềm và đo khả năng tổng quát hóa trả lời hai câu hỏi khác nhau.','Đối chiếu  /  tests/test_logic.py, tests/test_model.py và paoat/examples.py.','KẾT QUẢ')
tb(['Nhóm','Số','Điều kiện kiểm tra'],[['Ví dụ viết tay','10','Ba nhãn, phủ định, phép giao/hợp, lượng từ và cạnh.'],['Nhất quán','1','Loại ontology mâu thuẫn, xử lý đúng dữ kiện đã có.'],['Độ sâu','5','Mỗi độ sâu từ 3 đến 7. Kiểm tra nhánh, nhãn, số lần xuất hiện và tác động khi bỏ tiên đề.'],['Cặp tối thiểu','2','Cùng câu hỏi, chỉ một tiên đề khác. Cả hai đáp án khớp HermiT.'],['Rò rỉ','1','Chặn nhóm gốc nằm ở hai tập.'],['Mã hóa','3','Chuẩn hóa tên, cây và khoảng cách, xáo mã C1.'],['Mô hình','5','Kiểm tra padding, hình dạng đầu ra và gradient trên từng biến thể.'],['Đối chứng và điểm','2','C1 bằng số tham số V3. Kiểm tra macro-F1 và quy tắc chấm cặp.']],[28,10,62])
code(r'''& $python -m pytest -q
& $python -m pytest tests/test_logic.py -q
& $python -m pytest tests/test_model.py -q''')
h('Kiểm tra nên bổ sung trước thí nghiệm lớn')
p('Đổi tên toàn bộ ký hiệu rồi xác nhận HermiT giữ nguyên nhãn. Đảo thứ tự tiên đề và kiểm tra liên kết trùng hoặc ngược hướng. Thử dữ liệu thiếu trường, vượt 512 token, trùng ID và cặp thiếu một vế. Kiểm tra dự đoán giống nhau trước và sau khi lưu, nạp lại trọng số.')
note('Tiêu chí dừng','Nếu nhãn không khớp HermiT, một nhóm gốc xuất hiện ở nhiều tập hoặc truy vấn bị đổi nghĩa khi chuẩn hóa, sửa dữ liệu trước khi diễn giải F1.',True)
finish()
page(21,'Đánh giá','Tính macro-F1 từ ma trận nhầm lẫn','Ví dụ sử dụng đúng 36 câu trên deep-dev của V3 tiny, seed 42, checkpoint epoch 1. Hàng là nhãn thật. Cột là nhãn mô hình dự đoán. Mỗi hàng có 12 câu. [5]','Số liệu  /  runs/V3-tiny-42/metrics.json • deep-dev.confusion. Công thức  /  paoat/train.py • metrics().','KẾT QUẢ')
def conf(y):
    x=L+133;w=99
    lab(L,y+17,'Thật / Dự đoán',10.2,'B',gray)
    for i,t in enumerate(['Entailed','Contradicted','Unknown']):
        lab(x+w*(i+.5),y+17,t,10.7,'B',navy,'m')
        lab(L,y+51+38*i,t,11,'B',teal)
    for i,row in enumerate([[8,4,0],[7,5,0],[8,4,0]]):
        for j,a in enumerate(row):
            xx=x+w*j;yy=y+26+i*38
            rect(xx,yy,w-3,35,(teal if i==j else '#FADFC2') if a else pale,4)
            lab(xx+w/2,yy+24,a,17,'B',white if i==j and a else navy,'m')
    lab(W-L,y+17,'Tổng',10.2,'B',gray,'r')
    for i in range(3):lab(W-L,y+51+i*38,12,11,'B',gray,'r')
    lab(L,y+158,'Tổng dự đoán',10.3,'B',navy)
    for j,t in enumerate([23,13,0]):lab(x+w*(j+.5),y+158,t,11,'B',navy,'m')
    lab(W-L,y+158,'36',11,'B',navy,'r')
fig(conf,164)
eq('Precision = TP / (TP + FP)           Recall = TP / (TP + FN)')
eq('F1 = 2TP / (2TP + FP + FN)          Macro-F1 = (F1E + F1C + F1U) / 3')
p('TP là số đoán đúng lớp đang xét. FP là số dự đoán nhầm vào lớp đó. FN là số mẫu của lớp đó bị bỏ sót. Với Entailed, TP = 8, FP = 15 và FN = 4. Precision = 8/23, recall = 8/12, F1 = 16/35.')
tb(['Nhãn','TP / FP / FN','Cách tính F1','Kết quả'],[['Entailed','8 / 15 / 4','16 / 35','45,71%'],['Contradicted','5 / 8 / 7','10 / 25','40,00%'],['Unknown','0 / 0 / 12','0 / 12','0,00%']],[31,24,25,20])
p('Macro-F1 bằng *28,57%*. Accuracy bằng (8 + 5 + 0) / 36 = *36,11%*. Không có dự đoán Unknown nên precision của lớp này không xác định. F1 của nó bằng 0 vì vẫn có 12 mẫu thật.')
note('Cách chấm pairs','Mỗi pair_id phải có hai dòng. Một cặp chỉ tính đúng nếu cả hai vế đều đúng. Tỷ lệ bằng số cặp đạt chia tổng số cặp. Không gộp 24 dòng này vào ma trận ba lớp phía trên.')
finish()

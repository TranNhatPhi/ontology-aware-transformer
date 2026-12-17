page(11,'Tiền xử lý','Làm sạch và chuẩn hóa dữ liệu','Mục tiêu của tiền xử lý là giữ nguyên nghĩa, loại mẫu không hợp lệ và bảo đảm mô hình nhận cùng biểu diễn khi cùng một ký hiệu xuất hiện nhiều lần. Phân biệt rõ bước đã có với bước cần bổ sung khi nhập dữ liệu mới.','Mã nguồn  /  paoat/predict.py • normalize(). Hợp đồng dữ liệu  /  paoat/data.py, features.py.','QUY TRÌNH')
tb(['Bước','Xử lý cụ thể','Trạng thái'],[['1. Kiểm tra tệp','Đọc UTF-8, một đối tượng trên mỗi dòng JSONL. Kiểm tra đủ trường, đúng kiểu, arity và nhãn hợp lệ.','Cần bộ kiểm tra schema đầy đủ.'],['2. Chuẩn hóa tên','Tách lớp, cá thể và quan hệ. Dành chỗ trước cho tên chuẩn đã có. Ánh xạ nhất quán cả query lẫn axioms.','Có trong predict.'],['3. Soát logic','Kiểm tra nhất quán trước. Đối chiếu từng nhãn bằng HermiT. Tách riêng mẫu lỗi hoặc vượt thời gian.','Có cho bộ sinh. Chưa có xử lý timeout riêng.'],['4. Chống trùng','Nhóm theo nguồn, dò bản sao, bản đổi tên, câu hỏi trùng và cặp tối thiểu bị chia tách.','load() kiểm tra mã và tiên đề trùng.'],['5. Giới hạn','Đếm lớp, cá thể, quan hệ và token. Không bỏ tùy ý tiên đề để vừa bộ nhớ.','Có giới hạn từ vựng và độ dài.']],[23,48,29])
h('Ánh xạ thực tế của ví dụ Tom')
code('''Cat    -> E0      Mammal -> E1      Animal -> E2
Bird   -> E3      Tom    -> i0      bottom -> bottom
query  -> ["E3", "i0"]''')
p('Mô hình có 64 mã lớp E0 đến E63, 16 mã cá thể i0 đến i15 và 16 mã quan hệ r0 đến r15. “bottom” là ký hiệu dành riêng. Mọi lần nhắc lại Cat trong cùng một mẫu đều dùng E0.')
note('Khác biệt dễ gây lỗi khi nhập dữ liệu','Lệnh train gọi encode() trực tiếp trên JSONL. Nó không gọi normalize() như predict. Trước khi huấn luyện nguồn mới, hãy chuẩn hóa từng ontology bằng cùng một bảng tên qua tất cả truy vấn và lưu ánh xạ ngược.',True)
finish()
page(12,'Mã hóa','Theo dấu 18 token của Tom','Mỗi toán tử đứng trước các đối số theo thứ tự duyệt cây từ gốc xuống. Chuỗi bắt đầu bằng CLS, dấu query, tên lớp cần hỏi và cá thể. Cách đọc này giữ được cấu trúc lồng nhau vì mỗi phép toán có số đối số xác định.','Dữ liệu thực  /  examples/tom.json sau normalize() và encode(). Vị trí đánh số từ 0.')
code('''vitri   0     1     2   3    4    5   6    7    8   9
token   CLS   query E3  i0   sub  E0  E1   sub  E1  E2
id      1     2     15  76   4    12  13   4    13  14

vitri   10    11    12  13   14      15   16  17
token   sub   and   E3  E1   bottom  isa  E0  i0
id      4     7     15  13   3       5    12  76''')
h('Cấu trúc của tiên đề ở vị trí 10 đến 14')
def tree(y):
    rect(L,y,A,162,pale,6)
    nodes=[(130,24,'sub  /  10'),(84,79,'and  /  11'),(204,79,'bottom  /  14'),(52,135,'E3  /  12'),(131,135,'E1  /  13')]
    for a,b in [(0,1),(0,2),(1,3),(1,4)]:
        x1,y1,_=nodes[a];x2,y2,_=nodes[b];line(L+x1,y+y1,L+x2,y+y2,gray,1.3)
    for i,(x,b,s) in enumerate(nodes):
        w=88 if i==2 else 69
        rect(L+x-w/2,y+b-13,w,26,navy if i<2 else teal,5)
        lab(L+x,y+b+3.5,s,9.6,'B',white,'m')
    line(L+265,y+16,L+265,y+146,linec)
    lab(L+282,y+29,'Nút chung gần nhất',12,'B',navy)
    for i,t in enumerate(['E3 và E1 gặp nhau tại and.','Vai trò của cả hai là vế trái.','E3 và bottom gặp nhau tại sub.','bottom nằm ở vế phải.','Mỗi cặp nhận một mã riêng theo','toán tử và hai vai trò.']):
        lab(L+282,y+51+i*17,t,10.2,'R',textc)
fig(tree,162)
p('Toàn bộ từ vựng có 108 token, gồm 96 tên chuẩn, 8 phép toán và 4 ký hiệu PAD, CLS, query, bottom. ID chỉ là địa chỉ tra bảng vector. E3 có ID 15 không có nghĩa nó lớn hơn E1.')
h('Từ chỉ số đến vector')
eq('X[i] = EmbeddingToken[id(i)] + EmbeddingVịTrí[i]')
p('Cùng ký hiệu E3 ở vị trí 2 và 12 dùng chung vector token nhưng nhận vector vị trí khác nhau. Đầu vào V3 tiny của Tom có kích thước 18 × 64. V3 full dùng 18 × 256.')
finish()
page(13,'Mã hóa','Bốn ma trận mô tả cặp token','Hàm encode() tạo bốn bảng số nguyên kích thước N × N. Mỗi số là mã để tra một giá trị học được cho từng đầu attention. Mã lớn hơn không biểu thị quan hệ quan trọng hơn.','Mã nguồn  /  paoat/features.py • kind(), visit(), encode(). Bảng tra nằm trong OAT.tables.')
tb(['Kênh','Số mã','Quy tắc tạo mã'],[['Đồ thị','8','Nối các tên trong cùng tiên đề. Tính đường đi ngắn nhất qua từng đỉnh trung gian. Mã 1 là cùng tên, 2 đến 5 là 1 đến 4 cạnh, 6 là xa hơn, 7 là không tới được. Mã 0 dành cho vị trí không có tên.'],['Quan hệ','8','0 khi không có liên kết đã ghi, 1 khi trùng ký hiệu. Các cặp mã 2/3, 4/5, 6/7 lần lượt là hai hướng của sub, isa và edge.'],['Loại token','16','Phân biệt toán tử hoặc ký hiệu đặc biệt, lớp, cá thể, quan hệ. Với hai loại a và b, mã là 4a + b.'],['Tiên đề','289','Tám toán tử, sáu vai trò ở mỗi đầu. Mã 0 cho hai vị trí không chung tiên đề. Các mã còn lại ghi toán tử chung gần nhất và hai vai trò.']],[21,12,67])
h('Ví dụ cụ thể cho kênh tiên đề của Tom')
eq('code(i,j) = 1 + 36 × op + 6 × role(i) + role(j)')
p('Thứ tự vai trò là nút, trái, phải, quan hệ, lớp đích và cá thể. Đánh số từ 0. Với E3 và E1 ở vị trí 12, 13, toán tử and có chỉ số 3 và cả hai vai trò là 1. Mã bằng 1 + 108 + 6 + 1 = *116*.')
p('E3 ở vị trí 12 và bottom ở 14 có nút chung sub, chỉ số 0. Vai trò lần lượt là 1 và 2, nên mã bằng *9*. Cùng E3 nhưng ở vị trí truy vấn 2 và vị trí 12 thì mã tiên đề bằng *0*.')
note('Điểm cần thử nghiệm','V3 mô tả được quan hệ nội bộ tiên đề. Truy vấn vẫn liên hệ với các token qua self-attention và các kênh còn lại. Cần kiểm tra riêng việc nối lượng từ với dữ kiện thuộc tiên đề khác.')
finish()
page(14,'Xử lý theo lô','Từ một mẫu đến một batch','Một batch là nhóm câu hỏi xử lý cùng lúc. Hàm batch() lấy độ dài lớn nhất trong nhóm, thêm PAD ở cuối chuỗi ngắn và thêm hàng, cột 0 vào các ma trận tương ứng. N là độ dài sau padding, B là số mẫu.','Mã nguồn  /  paoat/train.py • batch(), loader(). Ví dụ tính từ kiểu dữ liệu, không phải số đo VRAM.')
bar([('encode','từng mẫu'),('collate','đệm cùng độ dài'),('to(device)','GPU hoặc CPU'),('forward','B × 3 điểm')])
tb(['Tensor','Kích thước','Kiểu','Vai trò'],[['ids','B × N','int64','Chỉ số token, PAD = 0.'],['pairs','B × 4 × N × N','int16','Bốn kênh cấu trúc, chuyển sang long khi tra bảng.'],['targets','B','int64','Chỉ số nhãn thật dùng trong loss.'],['hidden','B × N × d','float32','Biểu diễn ngữ cảnh sau mỗi lớp.'],['logits','B × 3','float32','Một điểm thô cho mỗi nhãn.']],[18,26,16,40])
h('Điều gì xảy ra với padding?')
p('Mô hình cộng âm vô cùng vào cột khóa của token PAD trước softmax. Vị trí thực không lấy thông tin từ khóa đệm. Đầu ra chỉ đọc vị trí CLS. Kiểm thử so sánh một mẫu đứng riêng với chính nó khi đặt cạnh một mẫu dài hơn.')
h('Ước lượng chi phí trước khi tăng batch')
eq('Bộ nhớ pairs = B × 4 × N² × 2 byte')
p('Nếu B = 16, N = 128 thì riêng pairs chiếm 2 MiB. Với N = 512, con số tăng thành 32 MiB. Một bias float32 bốn đầu cùng kích thước chiếm thêm 64 MiB. Còn có gradient, kích hoạt trung gian và trạng thái AdamW.')
note('Tối ưu có thể đo','Loader đang đệm theo batch và nhớ tối đa 256 mẫu đã mã hóa cho từng tập. Có thể thử nhóm chuỗi cùng độ dài, đo số token đệm và đỉnh VRAM. Không cắt mất tiên đề để vừa 512 token.')
finish()
page(15,'Lý thuyết mô hình','Self-attention tính gì?','Mỗi token tạo ba vector. Query Q mô tả thông tin nó cần tìm, Key K mô tả thông tin để so khớp, Value V mang nội dung được tổng hợp. Đây là ba phép chiếu học được từ biểu diễn ngữ cảnh. [2, 3]','Công thức  /  Attention Is All You Need [2], Graphormer [3]. Cài đặt  /  paoat/model.py.','LÝ THUYẾT')
eq('S = QKᵀ / √dₖ + αBrel + βBtype + γBgraph + δBaxiom + M')
eq('A = softmax(S)     •     Z = AV')
p('*Bước 1.* Tích vô hướng của Q tại i và K tại j đo mức phù hợp. Chia cho căn bậc hai của số chiều mỗi đầu giúp hạn chế logit quá lớn. Với full, 256 chiều chia 4 đầu cho dₖ = 64, nên chia cho 8.')
p('*Bước 2.* Thêm các bias cấu trúc đã tra bảng và mặt nạ M. M bằng 0 ở vị trí hợp lệ và âm vô cùng ở khóa PAD. Mỗi kênh có một hệ số học được, dùng chung cho các câu hỏi. Các bảng bias được dùng chung giữa các lớp.')
p('*Bước 3.* Softmax theo từng hàng biến điểm thành trọng số tổng bằng 1 trước dropout. Nhân với V để trộn nội dung. Các đầu làm việc song song rồi ghép lại và chiếu về d chiều.')
h('Tính tay một hàng attention')
tb(['Hai khóa hợp lệ','Điểm sau cộng bias','Trọng số gần đúng'],[['Ban đầu','[1, 1]','[0,50 • 0,50]'],['Thêm 1 vào khóa thứ hai','[1, 2]','[0,269 • 0,731]'],['Nếu khóa thứ hai là PAD','[1, âm vô cùng]','[1,00 • 0,00]']],[38,31,31])
note('Cách diễn giải','Hàng thứ hai cho đầu ra gần 0,269 V1 + 0,731 V2 trong ví dụ minh họa. Attention cao chỉ cho biết mức trộn thông tin. Muốn xác nhận một tập tiên đề có đủ bằng chứng, phải gọi reasoner.')
finish()
page(16,'Kiến trúc','Từ khối Transformer đến V3','PA-OAT dùng encoder hai chiều. Mỗi lớp chuẩn hóa đầu vào trước attention, cộng kết quả vào đường truyền gốc, rồi lặp lại cách cộng này với mạng truyền thẳng. Các phép cộng giữ đường truyền gradient qua nhiều lớp.','Mã nguồn  /  paoat/model.py • Block, OAT, PRESETS, CHANNELS. Tham số lấy từ runs/*/metrics.json.')
bar([('LayerNorm','chuẩn hóa'),('Attention','trộn token'),('Cộng tắt','giữ đầu vào'),('FFN + cộng','biến đổi từng vị trí')])
eq('U = X + Dropout(Attention(LN(X)))')
eq('Y = U + Dropout(FFN(LN(U)))')
p('FFN mở rộng từ d lên 4d, dùng GELU, dropout rồi chiếu về d. Sau lớp cuối, LayerNorm và một lớp tuyến tính biến vector CLS thành ba logits. Dropout 0,1 hoạt động khi train và được tắt khi đánh giá.')
tb(['Bản','Thành phần so với encoder cơ sở','Tham số tiny'],[['V0','Chuỗi đầy đủ, vị trí tuyệt đối, mask đệm.','139.971'],['V1','V0 cộng bias khoảng cách đồ thị.','140.004'],['V2','V1 cộng kênh quan hệ và loại token.','140.102'],['V3','V2 cộng kênh tiên đề có cấu trúc.','141.259'],['C1','Như V3, xáo toàn bộ mã tiên đề kể cả số 0.','141.259']],[14,65,21])
p('Tiny có 2 lớp, 4 đầu, d = 64, FFN = 256. Full có 6 lớp, 4 đầu, d = 256, FFN = 1.024. V3 full có *4.899.851 tham số*. Cả hai cho phép tối đa 512 vị trí.')
note('So sánh cần giữ','V3 so với V2 đo đóng góp của kênh tiên đề. V3 so với C1 kiểm tra lợi ích của cấu trúc đúng khi số tham số bằng nhau. Giữ nguyên ký hiệu logic trong chuỗi của mọi biến thể.')
finish()

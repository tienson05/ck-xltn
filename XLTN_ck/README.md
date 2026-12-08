# Bài 2 — Nhận dạng nguyên âm bằng MFCC

Chương trình nhận một bản ghi có khoảng lặng ở hai đầu và một nguyên âm ở giữa, rồi dự đoán một trong năm nhãn **/a/, /e/, /i/, /o/, /u/**. Người nói trong tập kiểm thử độc lập với người nói dùng để học các tâm cụm. Hạn nộp được cung cấp là **10/11**.

Trên 70 file kiểm thử, **K = 4 đạt 67/70 file đúng (95,71%)**. Các bảng và hình dùng để trình bày nằm trong [báo cáo kết quả](ket_qua/bao_cao.md).

**Để trình bày vì sao có file nhận sai**, mở [phan_tich_loi.html](ket_qua/phan_tich_loi.html) bằng trình duyệt và chọn tên file. Báo cáo chạy ngoại tuyến, có WAV gốc để nghe đối chiếu và có nút lưu hình PNG cho từng lỗi. Hình và âm thanh nằm ngay trong file HTML nên có thể chép riêng file này sang máy trình chiếu.

## Cấu trúc dự án

```text
XLTN_ck/
├── main.py                  # Chạy toàn bộ thí nghiệm
├── requirements.txt         # Thư viện và phiên bản
├── README.md
├── du_lieu/
│   ├── NguyenAmHuanLuyen-16k/  # 28 người, 140 file WAV
│   └── NguyenAmKiemThu-16k/    # 14 người, 70 file WAV
├── nguyen_am/
│   ├── __init__.py
│   ├── cau_hinh.py          # Tần số lấy mẫu, độ dài khung, số MFCC và các K
│   ├── du_lieu.py           # Đọc file, kiểm tra nhãn và chuẩn bị từng bản ghi
│   ├── phan_doan.py         # Tách khoảng lặng và xác định một phần ba ở giữa
│   ├── mfcc.py              # Trích vector 13 chiều cho từng khung ổn định
│   ├── huan_luyen.py        # Học K tâm của từng nguyên âm từ tập huấn luyện
│   ├── nhan_dang.py         # So khớp Euclidean để dự đoán nhãn
│   ├── danh_gia.py          # Chấm 70 file, chọn K và lập ma trận nhầm lẫn
│   ├── do_thi.py            # Vẽ các đồ thị của thí nghiệm
│   ├── phan_tich_loi.py     # So khoảng cách, hệ số, khung và độ nhạy của đoạn cắt
│   ├── do_thi_loi.py        # Vẽ khoảng cách và phân tích từng file sai
│   ├── bao_cao_loi.py       # Ghép số liệu, WAV và hình vào báo cáo ngoại tuyến
│   ├── mau_phan_tich.html   # Bố cục báo cáo phân tích lỗi
│   └── xuat_ket_qua.py      # Ghi bảng CSV, xuất hình và lập báo cáo
└── ket_qua/
    ├── bang/                # Dự đoán từng file, độ chính xác, ma trận, vector MFCC
    ├── hinh/                # Sáu hình PNG dùng để trình bày
    ├── phan_tich_loi.html   # Nghe, xem và tải hình phân tích từng trường hợp sai
    └── bao_cao.md           # Kết quả và nhận xét của lần chạy
```

## 1. Chuẩn bị dữ liệu

Bản trên GitHub chứa mã nguồn. Sau khi clone, mở thư mục `XLTN_ck` rồi giải nén hai ZIP của môn học vào `du_lieu/` theo bảng dưới đây, hoặc truyền trực tiếp hai đường dẫn ZIP qua `--train` và `--test`. Chương trình tạo các báo cáo, bảng và hình trong `ket_qua/` khi chạy xong.

| Tập | Thư mục mặc định | Người nói | File WAV | File mỗi nguyên âm |
|---|---|---:|---:|---:|
| Huấn luyện | `du_lieu/NguyenAmHuanLuyen-16k/` | 28 | 140 | 28 |
| Kiểm thử | `du_lieu/NguyenAmKiemThu-16k/` | 14 | 70 | 14 |

Mỗi file là âm thanh mono, PCM 16-bit, 16.000 Hz. Mỗi thư mục người nói có đủ năm file `a.wav`, `e.wav`, `i.wav`, `o.wav`, `u.wav`. Ví dụ, `du_lieu/NguyenAmKiemThu-16k/34MQP/e.wav` có mã người nói `34MQP` và nhãn thật `e`. Hàm dự đoán chỉ nhận vector trích từ âm thanh và các tâm đã học. Tên file cung cấp nhãn để chấm sau bước dự đoán.

## 2. Chạy chương trình

**Trên máy hiện tại**, mở PowerShell trong thư mục mới và dùng môi trường Python đã có ở thư mục cha.

```powershell
Set-Location 'D:\ChatGPT\XLTN\XLTN_ck'
$python = '..\.venv\Scripts\python.exe'
& $python main.py
```

**Trên máy Windows mới**, chép cả thư mục `XLTN_ck`, cài Python 3.13 và mở PowerShell trong thư mục chứa `main.py`. Tạo môi trường, cài các thư viện rồi chạy chương trình.

```powershell
py -3.13 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
& $python main.py
```

Chương trình mặc định đọc hai thư mục WAV trong `du_lieu/`. Nếu muốn đọc trực tiếp hai ZIP, dùng biến `$python` đã thiết lập ở trên và thay đường dẫn cho phù hợp với máy của bạn.

```powershell
$trainZip = 'D:\ASM_XLTN\Thi CK\NguyenAmHuanLuyen-16k-20261205T075318Z-1-001.zip'
$testZip = 'D:\ASM_XLTN\Thi CK\NguyenAmKiemThu-16k-20261205T075302Z-1-001.zip'
& $python main.py --train $trainZip --test $testZip --out ket_qua
```

Chương trình in bốn kết quả, giá trị K được chọn và đường dẫn đầu ra. Mở `ket_qua/bao_cao.md` ở chế độ Markdown Preview để xem hình kèm nhận xét. Các CSV dùng UTF-8 có BOM và dấu phẩy phân cách cột để nhập vào Excel.

## 3. Cách làm từng bước

### Bước 1 — Tách nguyên âm khỏi hai khoảng lặng

Đọc dạng sóng, trừ giá trị trung bình để bỏ thành phần một chiều, rồi chia thành khung 25 ms (400 mẫu) với bước trượt 10 ms (160 mẫu). Với mỗi khung, tính mức RMS theo dBFS bằng `10 × log10(trung bình bình phương biên độ)`.

Lấy 10% số khung ở mỗi đầu bản ghi, ghép lại và dùng phân vị thứ 20 để ước lượng mức nền. Đặt ngưỡng bằng giá trị lớn hơn giữa **mức nền + 8 dB** và **mức cực đại − 25 dB**. Nối các nhóm vượt ngưỡng có tối đa ba khung hụt ngưỡng liên tiếp ở giữa. Chọn nhóm có tổng năng lượng các khung vượt ngưỡng lớn nhất. Biên của khung đầu và khung cuối trong nhóm cho biết khoảng phát âm. Xem hàm `segment_vowel` trong [phan_doan.py](nguyen_am/phan_doan.py).

### Bước 2 — Lấy vùng ổn định và trích 13 hệ số MFCC

Chia khoảng phát âm vừa tìm được thành ba phần bằng nhau và giữ phần giữa. Chương trình phân đoạn cả hai tập và dùng file kiểm thử đầu tiên để minh họa quá trình nhận dạng. Với `du_lieu/NguyenAmKiemThu-16k/32MTP/a.wav`, vùng nguyên âm kéo dài từ **0,960 đến 1,345 s**. Phần giữa từ **1,088 đến 1,217 s** cho **11 khung** và một ma trận MFCC **11 × 13**. [Hình phân đoạn file kiểm thử](ket_qua/hinh/01_phan_doan.png)

Chuẩn hóa RMS của phần giữa về 0,1 để giảm ảnh hưởng chênh lệch âm lượng thu. Trên từng khung, dùng cửa sổ Hamming, FFT 400 điểm, phổ công suất, 40 bộ lọc Mel từ 0 đến 8 kHz, lấy log và biến đổi cosin rời rạc loại II. Giữ 13 hệ số từ C0 đến C12. Tham số `center=False` giữ các khung trọn vẹn trong phần đã cắt. Nếu phần giữa ngắn hơn 25 ms thì đệm 0 để có một khung. Xem hàm `extract_mfcc` trong [mfcc.py](nguyen_am/mfcc.py) và [tài liệu librosa.feature.mfcc](https://librosa.org/doc/latest/api/generated/librosa.feature.mfcc.html).

### Bước 3 — Học K tâm cho từng nguyên âm

Với **/a/**, xếp dọc toàn bộ vector khung từ 28 file `a.wav` huấn luyện. Dữ liệu thực tế cho ma trận **319 × 13**. Chạy K-means trên 319 hàng này. Thuật toán khởi tạo K tâm, gán mỗi hàng vào tâm gần nhất, rồi cập nhật tâm thành trung bình các hàng thuộc cụm. Các bước gán và cập nhật lặp đến khi hội tụ hoặc đạt giới hạn số vòng.

Làm tương tự cho từng nguyên âm còn lại. Với K = 4, mỗi nguyên âm có 4 tâm và mô hình có **20 vector 13 chiều**. Chương trình dùng `k-means++`, 20 lượt khởi tạo và hạt giống 42 cho từng lần huấn luyện. Các ngưỡng và tham số MFCC được giữ cố định khi đánh giá cả bốn cấu hình. Xem hàm `fit_centers` trong [huan_luyen.py](nguyen_am/huan_luyen.py) và [tài liệu scikit-learn KMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html).

Để vẽ **năm đường MFCC** theo yêu cầu, tính trung bình các khung của từng file huấn luyện trước, rồi tính trung bình 28 vector của cùng nguyên âm. Mỗi người đóng góp một vector vào đường trung bình. Trong hình cụm, mỗi điểm là một khung huấn luyện và mỗi dấu X là một tâm. [Năm đường MFCC](ket_qua/hinh/02_vector_mfcc.png) · [Các cụm của /a/](ket_qua/hinh/05_cum_kmeans.png)

### Bước 4 — Tự tính khoảng cách để nhận dạng một file

Áp dụng bước 1 và 2 cho file kiểm thử. Nếu thu được M khung, lấy trung bình theo M hàng để còn **một vector 13 chiều**. Với từng tâm, lấy hiệu theo từng hệ số, bình phương, cộng qua 13 hệ số rồi lấy căn bậc hai. So sánh đủ **5 × K khoảng cách Euclidean** và chọn nhãn của tâm gần nhất. Phần này được tự cài đặt trong hàm `predict_vowel` của [nhan_dang.py](nguyen_am/nhan_dang.py).

Ví dụ, `34MQP/e.wav` cho 13 khung. Với K = 4, chương trình tính 20 khoảng cách. Bảng sau rút gọn kết quả bằng cách lấy khoảng cách nhỏ nhất trong bốn tâm của từng nguyên âm.

| Nhãn của tâm | /a/ | /e/ | /i/ | /o/ | /u/ |
|---|---:|---:|---:|---:|---:|
| Khoảng cách nhỏ nhất | **49,987** | 51,455 | 68,690 | 83,960 | 110,596 |

Tâm gần nhất mang nhãn **/a/**. Nhãn thật là **/e/** nên file này đóng góp một lỗi vào **hàng /e/, cột /a/** của ma trận nhầm lẫn.

### Bước 5 — Đánh giá cả bốn giá trị K

Chạy trên cùng 70 file với K = 2, 3, 4, 5 và 13 hệ số MFCC. Độ chính xác bằng **100 × số file đúng / 70**. Chọn K có số file đúng cao nhất để vẽ ma trận. Nếu đồng hạng, chương trình chọn K nhỏ nhất trong nhóm đồng hạng.

| K | Số tâm | Đúng | Sai | Độ chính xác |
|---:|---:|---:|---:|---:|
| 2 | 10 | 65 | 5 | 92,86% |
| 3 | 15 | 63 | 7 | 90,00% |
| **4** | **20** | **67** | **3** | **95,71%** |
| 5 | 25 | 65 | 5 | 92,86% |

## 4. Đọc và trình bày kết quả

1. **Minh họa một file.** Trên hình phân đoạn, chỉ hai khoảng lặng, khoảng phát âm màu xanh nhạt và phần giữa màu xanh đậm. Từ phần giữa, mỗi khung cho một hàng MFCC.
2. **Giải thích mô hình.** Dùng đồ thị năm vector để giới thiệu đặc trưng của năm nguyên âm. Chuyển sang hình cụm /a/ để chỉ cách 319 khung tạo thành bốn tâm. Hình chỉ hiển thị C1 và C2, còn việc gán cụm sử dụng đủ 13 chiều.
3. **So sánh K.** K = 4 nhận đúng 67 file. Tăng lên K = 5 thì số file đúng giảm còn 65 trên cùng tập kiểm thử. [Đồ thị độ chính xác](ket_qua/hinh/03_do_chinh_xac.png)
4. **Chỉ ra lỗi cụ thể.** Ở K = 4, /i/ và /u/ đều đúng 14/14. Ba lỗi là /a/ → /o/, /e/ → /a/ và /o/ → /a/, mỗi cặp một lần. Ma trận có 14 file mỗi hàng, tổng 70 file và tổng đường chéo 67. [Ma trận nhầm lẫn](ket_qua/hinh/04_ma_tran_nham_lan.png)
5. **Giải thích vì sao file bị nhận sai.** Trong báo cáo HTML, chọn `34MQP/e.wav`. K = 2 đoán đúng /e/, còn K = 4 đoán /a/. Ở K = 4, khoảng cách nhỏ nhất của /a/ là 49,99 và của /e/ là 51,46. File /e/ đối chứng `33MHP/e.wav` gần tâm /e/ hơn (36,63 so với 49,41 đến /a/). Bật hai bản ghi và chỉ vào đồ thị khoảng cách để so sánh.

Trong hình chi tiết, cột của hệ số Cj bằng **(xj − tâm thật j)² − (xj − tâm dự đoán j)²**, với x là vector trung bình của file và mỗi tâm là tâm gần file nhất trong nhãn tương ứng. Tổng 13 cột là chênh lệch giữa hai khoảng cách bình phương. Đồ thị theo khung dùng chính cặp tâm này để chỉ đoạn nào nghiêng về mỗi nhãn. Phép thử dời vùng ổn định sớm và muộn 10 ms kiểm tra độ nhạy quanh vị trí đã chọn. Để kết luận biên phát âm bị cắt sai, cần thêm mốc phân đoạn do người nghe đánh dấu.

| Tệp | Nội dung |
|---|---|
| [du_doan.csv](ket_qua/bang/du_doan.csv) | 70 dòng, một dòng mỗi file, nhãn thật, nhãn dự đoán và Đúng/Sai cho từng K |
| [do_chinh_xac.csv](ket_qua/bang/do_chinh_xac.csv) | Bốn cấu hình, số đúng/sai và phần trăm chính xác |
| [vector_mfcc.csv](ket_qua/bang/vector_mfcc.csv) | Năm vector trung bình với 13 giá trị dùng để vẽ |
| [ma_tran_nham_lan.csv](ket_qua/bang/ma_tran_nham_lan.csv) | Số đếm gốc của ma trận ở K tốt nhất |
| [khoang_cach.csv](ket_qua/bang/khoang_cach.csv) | 280 lượt dự đoán, mỗi lượt có khoảng cách đến tâm gần nhất của cả năm nhãn |

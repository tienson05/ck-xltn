# Bài 2 — Nhận dạng nguyên âm bằng MFCC

Thông tin sinh viên thực hiện
Họ và tên: Nguyễn Hữu Đại
Mã số sinh viên: 102230232
Lớp sinh hoạt 23T_DT2

Đầu vào nhận dạng là **một file WAV thuộc tập kiểm thử**, chứa một nguyên âm ở giữa và hai khoảng lặng ở hai đầu. Chương trình dự đoán một trong năm nhãn **/a/, /e/, /i/, /o/, /u/** bằng **13 hệ số MFCC, K-means và khoảng cách Euclidean**. Các tâm đại diện được học từ tập huấn luyện. Người nói trong tập kiểm thử độc lập với người nói dùng để học các tâm cụm.

Trên 70 file kiểm thử, **K = 4 đạt 67/70 file đúng (95,71%)**. Các bảng và hình dùng để trình bày nằm trong [báo cáo kết quả](XLTN_ck/ket_qua/bao_cao.md).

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
│   ├── cau_hinh.py          # Tham số MFCC, các K và người nói minh họa 02FVA
│   ├── du_lieu.py           # Đọc file, kiểm tra nhãn và chuẩn bị từng bản ghi
│   ├── phan_doan.py         # Tách khoảng lặng và xác định một phần ba ở giữa
│   ├── mfcc.py              # Trích vector 13 chiều cho từng khung ổn định
│   ├── huan_luyen.py        # Học K tâm của từng nguyên âm từ tập huấn luyện
│   ├── nhan_dang.py         # So khớp Euclidean để dự đoán nhãn
│   ├── danh_gia.py          # Chấm 70 file, chọn K và lập ma trận nhầm lẫn
│   ├── do_thi.py            # Vẽ các đồ thị của thí nghiệm
│   └── xuat_ket_qua.py      # Ghi bảng CSV, xuất hình và lập báo cáo
└── ket_qua/
    ├── bang/                # Dự đoán từng file, độ chính xác, ma trận, vector MFCC
    ├── hinh/                # Bảy hình tự xuất và các ảnh bổ sung cho slide
    └── bao_cao.md           # Kết quả và nhận xét của lần chạy
```

## 1. Chuẩn bị dữ liệu

**Đầu vào nhận dạng** là tín hiệu tiếng nói trong `du_lieu/NguyenAmKiemThu-16k/`, gồm **14 người nói và 70 file kiểm thử**. Mỗi lần nhận dạng xử lý một file, ví dụ `32MTP/a.wav`. Trong lần chạy đánh giá, chương trình xử lý lần lượt toàn bộ 70 file.

**Dữ liệu huấn luyện** nằm trong `du_lieu/NguyenAmHuanLuyen-16k/`, gồm **28 người nói và 140 file**. Các vector MFCC cấp khung của tập này được dùng để học các tâm K-means làm dữ liệu tham chiếu khi nhận dạng.

Kho GitHub chứa mã nguồn, hai tập WAV trong `du_lieu/` và các kết quả đã xuất trong `ket_qua/`. Sau khi clone, mở thư mục `XLTN_ck` để chạy chương trình hoặc xem báo cáo có sẵn. Khi sử dụng bộ dữ liệu khác, có thể giải nén vào các thư mục theo bảng dưới đây hoặc truyền trực tiếp hai đường dẫn ZIP qua `--train` và `--test`. Chương trình cập nhật báo cáo, bảng và hình trong `ket_qua/` khi chạy xong.

| Tập | Vai trò | Thư mục mặc định | Người nói | File WAV | File mỗi nguyên âm |
|---|---|---|---:|---:|---:|
| Huấn luyện | Học các tâm đại diện | `du_lieu/NguyenAmHuanLuyen-16k/` | 28 | 140 | 28 |
| Kiểm thử | Cung cấp tín hiệu đầu vào để nhận dạng và chấm điểm | `du_lieu/NguyenAmKiemThu-16k/` | 14 | 70 | 14 |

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

Đọc dạng sóng, trừ giá trị trung bình để bỏ thành phần một chiều, rồi chia thành khung 25 ms (400 mẫu) với bước trượt 10 ms (160 mẫu). Chương trình phân đoạn dựa trên **năng lượng ngắn hạn STE được chuẩn hóa theo số mẫu trong khung**. Với mỗi khung, tính trung bình bình phương biên độ rồi chuyển sang thang dB. Đồ thị ghi đại lượng này là mức RMS theo dBFS.

Lấy 10% số khung ở mỗi đầu bản ghi, ghép lại và dùng phân vị thứ 20 để ước lượng mức nền. Đặt ngưỡng bằng giá trị lớn hơn giữa **mức nền + 8 dB** và **mức cực đại − 25 dB**. Ngưỡng được tính riêng từ tín hiệu của từng file. Nối các nhóm vượt ngưỡng có tối đa ba khung hụt ngưỡng liên tiếp ở giữa, tương ứng **30 ms theo bước trượt**. Chọn nhóm có tổng năng lượng các khung vượt ngưỡng lớn nhất. Biên của khung đầu và khung cuối trong nhóm cho biết khoảng phát âm. Xem hàm `segment_vowel` trong [phan_doan.py](XLTN_ck/nguyen_am/phan_doan.py).

### Bước 2 — Lấy vùng ổn định

Chia khoảng phát âm vừa tìm được thành ba phần bằng nhau và giữ phần giữa theo yêu cầu đề bài. Chương trình phân đoạn cả hai tập và dùng năm nguyên âm của người nói **02FVA trong tập huấn luyện** để minh họa, với chung trục thời gian bắt đầu từ 0 giây. Mã người nói minh họa được đặt bằng `SEGMENTATION_SPEAKER` trong `nguyen_am/cau_hinh.py`. Khi dùng bộ huấn luyện khác thiếu mã này, chương trình minh họa người nói đầu tiên trong bộ đó. Với `du_lieu/NguyenAmHuanLuyen-16k/02FVA/a.wav`, vùng nguyên âm kéo dài từ **0,600 đến 1,025 s**. Phần giữa từ **0,742 đến 0,883 s**, dài khoảng **142 ms**. Xanh nhạt biểu diễn vùng nguyên âm, xanh đậm biểu diễn một phần ba giữa dùng để trích MFCC. [Hình phân đoạn năm nguyên âm](XLTN_ck/ket_qua/hinh/01_phan_doan.png)

### Bước 3 — Trích xuất 13 hệ số MFCC

Chuẩn hóa RMS của phần giữa về 0,1 để giảm ảnh hưởng chênh lệch âm lượng thu. Trên từng khung, dùng cửa sổ Hamming, FFT 400 điểm, phổ công suất, 40 bộ lọc Mel từ 0 đến 8 kHz, lấy log và biến đổi cosin rời rạc loại II. Giữ 13 hệ số từ C0 đến C12. Tham số `center=False` giữ các khung trọn vẹn trong phần đã cắt. Nếu phần giữa ngắn hơn 25 ms thì đệm 0 để có một khung. Xem hàm `extract_mfcc` trong [mfcc.py](XLTN_ck/nguyen_am/mfcc.py) và [tài liệu librosa.feature.mfcc](https://librosa.org/doc/latest/api/generated/librosa.feature.mfcc.html).

Với `02FVA/a.wav`, vùng giữa cho **12 khung**, tạo thành ma trận MFCC **12 × 13**. Mỗi hàng là một vector đặc trưng của một khung, mỗi cột tương ứng một hệ số từ C0 đến C12. Trong hình bổ sung, bên trái là tín hiệu vùng ổn định sau chuẩn hóa RMS, bên phải là ma trận MFCC thực tế với các số hiển thị làm tròn đến số nguyên. [Hình trích MFCC của 02FVA/a.wav](XLTN_ck/ket_qua/hinh/mfcc_02FVA/trich_mfcc_02FVA_a.png)

### Bước 4 — Học các tâm đại diện bằng K-means

Với **/a/**, xếp dọc toàn bộ vector khung từ 28 file `a.wav` huấn luyện. Dữ liệu thực tế cho ma trận **319 × 13**. Chạy K-means trên 319 hàng này. Thuật toán khởi tạo K tâm, gán mỗi hàng vào tâm gần nhất, rồi cập nhật tâm thành trung bình các hàng thuộc cụm. Các bước gán và cập nhật lặp đến khi hội tụ hoặc đạt giới hạn số vòng.

Làm tương tự cho từng nguyên âm còn lại. Với K = 4, mỗi nguyên âm có 4 tâm và mô hình có **20 vector 13 chiều**. Chương trình dùng `k-means++`, 20 lượt khởi tạo và hạt giống 42 cho từng lần huấn luyện. Các ngưỡng và tham số MFCC được giữ cố định khi đánh giá cả bốn cấu hình. Xem hàm `fit_centers` trong [huan_luyen.py](XLTN_ck/nguyen_am/huan_luyen.py) và [tài liệu scikit-learn KMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html).

Các giá trị **K = 2, 3, 4, 5** được thử theo phần cập nhật của giảng viên. K = 1 tương ứng với một tâm đại diện cho mỗi nguyên âm. Dữ liệu đưa vào K-means trong chương trình là các vector MFCC cấp khung của toàn bộ 28 người nói.

Để vẽ **năm đường MFCC** theo yêu cầu, tính trung bình các khung của từng file huấn luyện trước, rồi tính trung bình 28 vector của cùng nguyên âm. Mỗi người đóng góp một vector vào đường trung bình. Trong hình cụm, mỗi điểm là một khung huấn luyện và mỗi dấu X là một tâm. [Năm đường MFCC](XLTN_ck/ket_qua/hinh/02_vector_mfcc.png) · [Các cụm của /a/](XLTN_ck/ket_qua/hinh/05_cum_kmeans.png)

### Bước 5 — So khớp và nhận dạng nguyên âm

Áp dụng bước 1 đến bước 3 cho file kiểm thử. Nếu thu được M khung, lấy trung bình theo M hàng để còn **một vector 13 chiều**. Với từng tâm, lấy hiệu theo từng hệ số, bình phương, cộng qua 13 hệ số rồi lấy căn bậc hai. So khớp ở đây là so sánh vector đầu vào với các tâm đại diện. Chương trình tính đủ **5 × K khoảng cách Euclidean** và chọn nhãn của tâm gần nhất. Phần này được tự cài đặt trong hàm `predict_vowel` của [nhan_dang.py](XLTN_ck/nguyen_am/nhan_dang.py).

Ví dụ, file kiểm thử **`32MTP/a.wav`** cho **11 khung**. Lấy trung bình 11 vector MFCC rồi so khớp với 20 tâm của K = 4. Bảng sau rút gọn kết quả bằng cách lấy khoảng cách nhỏ nhất trong bốn tâm của từng nguyên âm.

| Nhãn của tâm | /a/ | /e/ | /i/ | /o/ | /u/ |
|---|---:|---:|---:|---:|---:|
| Khoảng cách nhỏ nhất | **30,31** | 48,30 | 73,78 | 48,70 | 99,55 |

Tâm gần nhất là **tâm số 3 của /a/**, có khoảng cách **30,31**. Chương trình dự đoán **/a/**, khớp nhãn thật. Trong hình, bảng bên trái hiển thị đủ 20 khoảng cách, ô viền xanh đánh dấu tâm gần nhất, biểu đồ bên phải hiển thị khoảng cách nhỏ nhất của mỗi nguyên âm. Nhãn thật từ tên file được dùng để đối chiếu sau khi dự đoán. [Hình so khớp 32MTP/a.wav](XLTN_ck/ket_qua/hinh/nhan_dang/so_khop_32MTP_a_K4.png)

### Bước 6 — Đánh giá và so sánh kết quả

Chạy trên toàn bộ **70 file của 14 người nói trong tập kiểm thử** với K = 2, 3, 4, 5 và 13 hệ số MFCC. Độ chính xác bằng tỷ lệ số file đúng trên tổng số file kiểm thử, biểu diễn theo phần trăm. Chọn K có số file đúng cao nhất để vẽ ma trận. Nếu đồng hạng, chương trình chọn K nhỏ nhất trong nhóm đồng hạng.

Đề bài yêu cầu lập ma trận nhầm lẫn cho trường hợp có độ chính xác cao nhất trong bốn K. **K = 4 là kết quả thực nghiệm của bộ dữ liệu hiện tại**. Các tâm được học trên tập huấn luyện, còn việc so sánh và chọn K để lập ma trận sử dụng kết quả trên tập kiểm thử.

| K | Số tâm | Đúng | Sai | Độ chính xác |
|---:|---:|---:|---:|---:|
| 2 | 10 | 65 | 5 | 92,86% |
| 3 | 15 | 63 | 7 | 90,00% |
| **4** | **20** | **67** | **3** | **95,71%** |
| 5 | 25 | 65 | 5 | 92,86% |

Ở K = 4, độ chính xác tổng hợp đạt **95,71% — 67/70 file đúng**. Tỷ lệ theo từng nguyên âm được tính trên số file có nhãn thật tương ứng.

| Nguyên âm thật | Đúng / tổng file | Tỷ lệ nhận đúng |
|---|---:|---:|
| /a/ | 13/14 | 92,86% |
| /e/ | 13/14 | 92,86% |
| /i/ | 14/14 | 100,00% |
| /o/ | 13/14 | 92,86% |
| /u/ | 14/14 | 100,00% |

## 4. Đọc và trình bày kết quả

1. **Minh họa xử lý dữ liệu huấn luyện.** Hình phân đoạn dùng năm nguyên âm của 02FVA trong tập huấn luyện để minh họa bước chuẩn bị đặc trưng. Các ô dùng chung trục thời gian bắt đầu từ 0 giây. Khoảng phát âm màu xanh nhạt, phần giữa màu xanh đậm. Hình MFCC riêng của `02FVA/a.wav` thể hiện 12 hàng tương ứng 12 khung. Tín hiệu kiểm thử được xử lý cùng quy trình trước khi so khớp ở bước 5.
2. **Giải thích mô hình.** Dùng đồ thị năm vector để giới thiệu đặc trưng của năm nguyên âm. Chuyển sang hình cụm /a/ để chỉ cách 319 khung tạo thành bốn tâm. Hình chỉ hiển thị C1 và C2, còn việc gán cụm sử dụng đủ 13 chiều.
   Để so sánh cả năm nguyên âm theo cập nhật 05/12, mở [hình C1–C2 của hai tập](XLTN_ck/ket_qua/hinh/07_nguyen_am_c1_c2.png). Mỗi điểm nhỏ dùng C1 và C2 của vector trung bình một file. Màu và ký hiệu là nhãn thật. Ô trái có 140 điểm và 20 tâm của K = 4, ô phải có 70 điểm và khoanh ba lỗi. Điểm số 1, `34MQP/e.wav`, có C1 = 56,50 và C2 = −56,84. Nó nằm gần một số bản ghi /a/ trên mặt phẳng này.
3. **So sánh K.** K = 4 nhận đúng 67 file. Tăng lên K = 5 thì số file đúng giảm còn 65 trên cùng tập kiểm thử. Mỗi cột ghi phần trăm và số file đúng trên 70 file, cấu hình cao nhất được tô vàng. [Đồ thị độ chính xác](XLTN_ck/ket_qua/hinh/03_do_chinh_xac.png)
4. **Chỉ ra lỗi cụ thể.** Ở K = 4, /i/ và /u/ đều đúng 14/14. Ba lỗi là /a/ → /o/, /e/ → /a/ và /o/ → /a/, mỗi cặp một lần. Ma trận có 14 file mỗi hàng, tổng 70 file và tổng đường chéo 67. Ô đúng nhiều nhất được tô vàng, các cặp nhầm nhiều nhất có viền cam. [Ma trận nhầm lẫn](XLTN_ck/ket_qua/hinh/04_ma_tran_nham_lan.png)
5. **Trình bày tỷ lệ theo nguyên âm.** Mỗi cột ghi tỷ lệ nhận đúng và số file đúng trên 14 file có nhãn thật tương ứng. /i/ và /u/ đạt 100%, ba nguyên âm còn lại đạt 92,86%. [Đồ thị từng nguyên âm](XLTN_ck/ket_qua/hinh/06_do_chinh_xac_tung_nguyen_am.png)

### Bảng CSV do main.py xuất

| Tệp | Nội dung |
|---|---|
| [du_doan.csv](XLTN_ck/ket_qua/bang/du_doan.csv) | 70 dòng, một dòng mỗi file, nhãn thật, nhãn dự đoán và Đúng/Sai cho từng K |
| [do_chinh_xac.csv](XLTN_ck/ket_qua/bang/do_chinh_xac.csv) | Bốn cấu hình, số đúng/sai và phần trăm chính xác |
| [vector_mfcc.csv](XLTN_ck/ket_qua/bang/vector_mfcc.csv) | Năm vector trung bình với 13 giá trị dùng để vẽ |
| [ma_tran_nham_lan.csv](XLTN_ck/ket_qua/bang/ma_tran_nham_lan.csv) | Số đếm gốc của ma trận ở K tốt nhất |

### Bảy hình do main.py xuất

| Hình | Nội dung |
|---|---|
| [01_phan_doan.png](XLTN_ck/ket_qua/hinh/01_phan_doan.png) | Phân đoạn năm nguyên âm của 02FVA, đánh dấu vùng nguyên âm và một phần ba giữa |
| [02_vector_mfcc.png](XLTN_ck/ket_qua/hinh/02_vector_mfcc.png) | Năm vector MFCC trung bình trên cùng hệ trục |
| [03_do_chinh_xac.png](XLTN_ck/ket_qua/hinh/03_do_chinh_xac.png) | Độ chính xác theo K, kèm số file đúng trên tổng số file |
| [04_ma_tran_nham_lan.png](XLTN_ck/ket_qua/hinh/04_ma_tran_nham_lan.png) | Ma trận của K đạt kết quả cao nhất, tô vàng các ô đúng nhiều nhất |
| [05_cum_kmeans.png](XLTN_ck/ket_qua/hinh/05_cum_kmeans.png) | Các vector khung và tâm cụm /a/ trên mặt phẳng C1–C2 |
| [06_do_chinh_xac_tung_nguyen_am.png](XLTN_ck/ket_qua/hinh/06_do_chinh_xac_tung_nguyen_am.png) | Tỷ lệ nhận đúng và số đúng/tổng của từng nguyên âm ở K tốt nhất |
| [07_nguyen_am_c1_c2.png](XLTN_ck/ket_qua/hinh/07_nguyen_am_c1_c2.png) | Phân bố năm nguyên âm ở hai tập, các tâm và các file nhận sai |

### Hình bổ sung đã xuất cho slide

Các hình dưới đây được xuất riêng trong quá trình chuẩn bị bài trình bày và hiện có trong thư mục `ket_qua/hinh/`. Khi chạy `main.py`, chương trình cập nhật bảy hình trong bảng phía trên.

| Hình | Nội dung |
|---|---|
| [Phân đoạn 02FVA/a.wav](XLTN_ck/ket_qua/hinh/phan_doan_02FVA/phan_doan_02FVA_a.png) | Hình riêng để minh họa vùng ổn định ở bước 2 |
| [Trích MFCC của 02FVA/a.wav](XLTN_ck/ket_qua/hinh/mfcc_02FVA/trich_mfcc_02FVA_a.png) | Tín hiệu sau chuẩn hóa RMS và ma trận MFCC 12 × 13 |
| [So khớp 32MTP/a.wav, K = 4](XLTN_ck/ket_qua/hinh/nhan_dang/so_khop_32MTP_a_K4.png) | Đủ 20 khoảng cách, tâm gần nhất và nhãn dự đoán |
| [Kết quả từng file đúng và sai](XLTN_ck/ket_qua/hinh/phan_tich_loi/ket_qua_tung_file_dung_sai.png) | Ba ví dụ đúng và toàn bộ ba file sai ở K = 4, kèm dự đoán của cả bốn K |

## 5. Kết quả đã hoàn thành theo yêu cầu bài

- Cài đặt phân đoạn nguyên âm và khoảng lặng, lấy một phần ba giữa và trích 13 hệ số MFCC bằng librosa.
- Học K tâm cho từng nguyên âm từ toàn bộ vector khung ổn định của tập huấn luyện, thử K = 2, 3, 4, 5.
- Tự cài đặt phần tính khoảng cách Euclidean và chọn nhãn từ 5 × K tâm.
- Xuất nhãn dự đoán, Đúng/Sai của từng file, năm vector MFCC, bảng độ chính xác và ma trận nhầm lẫn của cấu hình đạt điểm cao nhất.
- Bổ sung trực quan hóa C1–C2 theo cập nhật 05/12, hình phân đoạn, phân cụm và tỷ lệ nhận đúng từng nguyên âm.

## 6. Phân tích các lỗi nhận dạng

Ba file sau là toàn bộ lỗi ở K = 4. Các khoảng cách trong bảng là khoảng cách nhỏ nhất đến bốn tâm của nhãn tương ứng, được tính trên đủ 13 hệ số MFCC.

| File kiểm thử | Nhãn thật | Dự đoán | Khoảng cách đến nhãn thật | Khoảng cách đến nhãn dự đoán |
|---|---|---|---:|---:|
| `34MQP/e.wav` | /e/ | /a/ | 51,46 | 49,99 |
| `34MQP/o.wav` | /o/ | /a/ | 48,15 | 41,95 |
| `35MMQ/a.wav` | /a/ | /o/ | 46,88 | 35,85 |

- `34MQP/e.wav` có chênh lệch khoảng cách giữa nhãn thật và nhãn dự đoán khoảng 1,47. File này đúng ở K = 2 và sai ở K = 3, 4, 5, cho thấy kết quả phụ thuộc cấu hình K.
- `34MQP/o.wav` và `35MMQ/a.wav` sai ở cả bốn K đã thử. Việc thay đổi K trong phạm vi thí nghiệm chưa khắc phục hai trường hợp này.
- Các khoảng cách giải thích lựa chọn nhãn của mô hình. Nguyên nhân âm học hoặc sai biên phân đoạn của từng file cần được xác nhận bằng phân tích bổ sung.

## 7. Hạn chế còn tồn tại

- Còn ba lỗi giữa các nguyên âm /a/, /e/, /o/ ở cấu hình đạt điểm cao nhất.
- Vector trung bình của file chưa thể hiện biến thiên đặc trưng giữa các khung. Phân đoạn, cách biểu diễn MFCC, thang đo các hệ số và mức độ đại diện của các tâm đều có thể ảnh hưởng kết quả.
- Tập kiểm thử có 70 file và được dùng để so sánh, chọn K. Điểm 95,71% là kết quả cao nhất quan sát được trên chính bộ dữ liệu này.
- Code sử dụng ngưỡng năng lượng thích nghi theo từng file và quy tắc nối qua tối đa ba khung hụt ngưỡng. Chất lượng phân đoạn trên toàn bộ dữ liệu chưa được đánh giá bằng các mốc biên gán tay.

## 8. Hướng cải tiến thuật toán

Các hướng dưới đây là đề xuất nghiên cứu tiếp theo. Hiệu quả cần được kiểm chứng bằng thực nghiệm trên dữ liệu của bài.

- **Cải tiến phát hiện biên phát âm** bằng cách kết hợp năng lượng ngắn hạn STE và tỷ lệ vượt qua mức không ZCR, tham khảo thuật toán xác định điểm đầu và cuối phát âm của Rabiner và Sambur. [Rabiner & Sambur, 1975](https://doi.org/10.1002/j.1538-7305.1975.tb02840.x)
- **Chuẩn hóa từng chiều MFCC** bằng trung bình và độ lệch chuẩn được tính từ tập huấn luyện, áp dụng cùng phép biến đổi khi nhận dạng. Thử nghiệm này nhằm hạn chế các hệ số có phương sai lớn chi phối phân cụm và khoảng cách. [Tài liệu StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)
- **Thử nghiệm so khớp cấp khung theo hướng lượng tử hóa vector VQ**. Tính khoảng cách từ từng vector khung đến tâm gần nhất của mỗi nguyên âm, sau đó tổng hợp khoảng cách để quyết định nhãn. Hướng mở rộng này tham khảo cơ chế so khớp codebook trong nghiên cứu nhận dạng người nói của Soong và cộng sự. [Soong và cộng sự, 1985](https://web.ece.ucsb.edu/Faculty/Rabiner/ece259/Reprints/230_ICASSP_85.pdf)

Khi đánh giá các cải tiến, có thể dùng tập xác thực tách theo người nói từ dữ liệu huấn luyện để chọn tham số, sau đó đánh giá cấu hình đã chốt trên tập kiểm thử độc lập.

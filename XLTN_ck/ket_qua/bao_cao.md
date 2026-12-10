# Kết quả nhận dạng năm nguyên âm bằng MFCC

Tập huấn luyện gồm 140 file của 28 người. Tập kiểm thử gồm 70 file của 14 người khác.

## Từ tín hiệu đến vector MFCC

Hình phân đoạn minh họa người nói `02FVA` thuộc tập huấn luyện. Cùng quy trình được áp dụng cho cả tập huấn luyện và tập kiểm thử.

Với file huấn luyện `02FVA/a.wav`, vùng nguyên âm nằm từ 0,600 đến 1,025 s. Một phần ba giữa nằm từ 0,742 đến 0,883 s và cho 12 khung MFCC.

![Dạng sóng, năng lượng và vùng ổn định](hinh/01_phan_doan.png)

| Nguyên âm | File huấn luyện | Vector khung đưa vào K-means |
|---|---:|---:|
| /a/ | 28 | 319 |
| /e/ | 28 | 299 |
| /i/ | 28 | 270 |
| /o/ | 28 | 309 |
| /u/ | 28 | 266 |

Hình sau biểu diễn trung bình từng file rồi trung bình theo người nói. Khi phân cụm, mỗi khung trong cột cuối của bảng trên đóng góp một vector 13 chiều.

![Năm vector MFCC trên cùng hệ trục](hinh/02_vector_mfcc.png)

Với K = 4, màu mỗi điểm dưới đây là cụm của một khung /a/ trong tập huấn luyện. Dấu X là tâm cụm. Các điểm có thể chồng lên nhau khi chỉ nhìn C1 và C2.

![Các khung và tâm cụm của nguyên âm a](hinh/05_cum_kmeans.png)

## Năm nguyên âm có tách nhau trên hai hệ số MFCC?

Ô trái có 140 vector file huấn luyện và 20 tâm học từ các khung ổn định. Ô phải có 70 vector file kiểm thử. Mỗi điểm nhỏ là một file, màu và ký hiệu chỉ nhãn thật. Hai ô dùng cùng tỷ lệ trục C1 và C2.

![Phân bố năm nguyên âm theo C1 và C2 trên hai tập](hinh/07_nguyen_am_c1_c2.png)

Trong tập huấn luyện, trung vị C2 của /a/ là -44,5 và của /u/ là 14,3. Các điểm khác nhãn ở gần nhau có C1 và C2 tương tự. Vòng tròn đánh số chỉ lỗi của bộ nhận dạng khi so khớp đủ 13 hệ số.

## Độ chính xác trên tập kiểm thử

| N_MFCC | K | Số tâm | Đúng | Sai | Độ chính xác |
|---:|---:|---:|---:|---:|---:|
| 13 | 2 | 10 | 65 | 5 | 92,86% |
| 13 | 3 | 15 | 63 | 7 | 90,00% |
| 13 | 4 | 20 | 67 | 3 | 95,71% |
| 13 | 5 | 25 | 65 | 5 | 92,86% |

Giá trị K đạt mức cao nhất là **4**, đúng **67/70** file (**95,71%**). Ma trận bên dưới dùng K = 4.

![So sánh độ chính xác theo K](hinh/03_do_chinh_xac.png)

## Phân tích nhầm lẫn ở K = 4

Hàng là nhãn thật, cột là nhãn dự đoán. Đơn vị trong mỗi ô là số file.

![Ma trận nhầm lẫn và số lỗi theo nguyên âm](hinh/04_ma_tran_nham_lan.png)

Màu vàng đánh dấu các ô nhận đúng nhiều nhất. Hình dưới biểu diễn tỷ lệ nhận đúng trên số file có nhãn thật của từng nguyên âm, kèm số file đúng trên tổng số file.

![Độ chính xác theo từng nguyên âm](hinh/06_do_chinh_xac_tung_nguyen_am.png)

- Nhận dạng đúng nhiều nhất gồm **/i/, /u/**, đạt 14 file mỗi nguyên âm.
- Nguyên âm thật có nhiều lỗi nhất gồm **/a/, /e/, /o/**, sai 1 file mỗi nguyên âm.
- Cặp nhầm nhiều nhất (thật → dự đoán) là **/a/ → /o/, /e/ → /a/, /o/ → /a/**, 1 file mỗi cặp.

Đối chiếu từng dự đoán trong [bảng kết quả từng file](bang/du_doan.csv).

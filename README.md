# Bài 2 — Nhận dạng nguyên âm bằng MFCC

Nhận dạng năm nguyên âm `/a/`, `/e/`, `/i/`, `/o/`, `/u/` trên bản ghi của những người nói chưa có trong tập huấn luyện.

## Dữ liệu sử dụng

Sử dụng nguyên cách chia huấn luyện và kiểm thử trong hai tệp ZIP dưới đây. Mỗi thư mục người nói có đủ năm file `a.wav`, `e.wav`, `i.wav`, `o.wav`, `u.wav`. Hai tập không có mã thư mục người nói trùng nhau.

| Tập dữ liệu | Tệp ZIP sử dụng | Kiểm đếm trong ZIP | Số lượng ghi trong đề |
| --- | --- | --- | --- |
| Huấn luyện | `NguyenAmHuanLuyen-16k-20261205T075318Z-1-001.zip` | 28 người, 140 file WAV | 21 người, 105 file |
| Kiểm thử | `NguyenAmKiemThu-16k-20261205T075302Z-1-001.zip` | 14 người, 70 file WAV | 21 người, 105 file |

Mỗi mẫu MFCC trung bình toàn tập huấn luyện được tính từ 28 bản ghi của cùng một nguyên âm. Với mỗi giá trị `K`, độ chính xác được tính bằng số dự đoán đúng chia cho 70 rồi nhân 100%. Ma trận nhầm lẫn của cấu hình tốt nhất có tổng 70 mẫu, với 14 mẫu cho mỗi nhãn thật.

## Quy trình xử lý một file WAV

```mermaid
flowchart LR
    A["File WAV"] --> B["Tìm vùng nguyên âm"]
    B --> C["Lấy 1/3 giữa của vùng nguyên âm"]
    C --> D["Tính 13 hệ số MFCC cho mỗi khung"]
    D --> E["Lấy trung bình theo khung để được vector 13 chiều"]
    E --> F["So khớp Euclidean với các mẫu huấn luyện"]
    F --> G["Chọn nhãn nguyên âm gần nhất"]
```

Nhãn thật lấy từ tên file và được dùng để chấm Đúng/Sai sau khi dự đoán.

## Đầu ra cần nộp

- Kết quả dự đoán cho 70 file kiểm thử theo từng giá trị `K`, gồm tên file kèm thư mục người nói, nhãn thật, nhãn dự đoán và Đúng/Sai.
- Một đồ thị gồm năm vector MFCC trung bình toàn tập huấn luyện, mỗi vector có 13 hệ số.
- Bảng độ chính xác cho `K = 2, 3, 4, 5`, với số hệ số MFCC cố định là 13.
- Ma trận nhầm lẫn của cấu hình có độ chính xác cao nhất. Hàng là nhãn thật, cột là nhãn dự đoán. Đánh dấu nguyên âm đúng nhiều nhất, nguyên âm có tổng số lỗi cao nhất và cặp nhầm lẫn xuất hiện nhiều nhất.

## Cách kết hợp K-means và Euclidean cần xác nhận

Phương án dự kiến là ghép năm vector MFCC theo thứ tự `/a/`, `/e/`, `/i/`, `/o/`, `/u/` thành một vector 65 chiều cho mỗi người huấn luyện. K-means phân cụm các vector người nói. Mỗi cụm cung cấp năm mẫu nguyên âm 13 chiều. Khi dự đoán, tính khoảng cách Euclidean nhỏ nhất qua các cụm cho từng nguyên âm rồi chọn nhãn có khoảng cách nhỏ nhất trong năm nhãn.

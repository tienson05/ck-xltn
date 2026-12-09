# BT1 Nhận dạng nguyên âm bằng FFT

Bài 1 nhận dạng năm nguyên âm /a/, /e/, /i/, /o/, /u/ bằng phổ FFT và
khoảng cách Euclidean. Chương trình tách vùng phát âm bằng RMS ngắn hạn,
lấy một phần ba ở giữa và tính phổ cho từng khung. Mẫu của mỗi nguyên âm
là trung bình các vector từ 28 người huấn luyện.

## Cài đặt và chạy

Dùng Python 3.10 trở lên. Chuẩn bị thư mục `Dataset_vowels` từ bộ dữ liệu
giảng viên cung cấp. Thư mục này phải chứa cả `NguyenAmHuanLuyen-16k`
và `NguyenAmKiemThu-16k`.

Từ thư mục gốc của repo, chạy

```bash
python -m pip install -r bt1/requirements.txt
python -m bt1 evaluate --dataset /duong/dan/toi/Dataset_vowels
```

Lệnh đánh giá giữ nguyên cách chia 28 người huấn luyện và 14 người kiểm
thử. Chương trình chọn thông số bằng kiểm định trên tập huấn luyện rồi
chạy ba cấu hình FFT 512, 1024 và 2048 trên 70 file kiểm thử.

Sau khi đánh giá, có thể nhận dạng một WAV riêng hoặc chạy đối chứng
với phổ biên độ gốc.

```bash
python -m bt1 predict /duong/dan/toi/mau.wav
python -m bt1 evaluate --dataset /duong/dan/toi/Dataset_vowels --baseline
```

Kết quả chạy mặc định nằm trong `results/bt1/` và
`results/bt1-baseline/`. Dùng `--output` để chọn thư mục khác.

## Tiến độ nộp mã nguồn

Đợt 1 đưa lên mã xử lý, mô hình so khớp và lệnh chạy lại. Đợt 2 sẽ bổ
sung bảng kết quả, hình, phân tích ca sai và slide BT1 để ghép với bài
của nhóm.

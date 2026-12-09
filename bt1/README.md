# Bài 1 Nhận dạng nguyên âm bằng FFT

Chương trình nhận dạng /a/, /e/, /i/, /o/, /u/ từ người nói chưa gặp trong
tập huấn luyện. Mỗi file được phân đoạn bằng RMS ngắn hạn. Chương trình
lấy một phần ba giữa của vùng nguyên âm, tính phổ biên độ FFT rồi so
khớp với năm mẫu bằng khoảng cách Euclidean.

## Cài đặt

Dùng Python 3.10 trở lên. Chạy các lệnh từ thư mục gốc của repo.

```bash
python -m pip install -r bt1/requirements.txt
```

## Dữ liệu

BT1 dùng cùng thư mục dữ liệu nguyên âm với BT3.

```text
data/
├── NguyenAmHuanLuyen-16k/  28 người, 140 WAV
└── NguyenAmKiemThu-16k/    14 người, 70 WAV
```

Mỗi thư mục người nói chứa `a.wav`, `e.wav`, `i.wav`, `o.wav`, `u.wav`.
Toàn bộ dữ liệu là WAV PCM 16-bit, mono, 16 kHz.
Nếu chạy trong bản làm việc có dữ liệu ở thư mục giải nén thay cho `data/`,
truyền đường dẫn đến thư mục `Dataset_vowels` qua `--dataset`.

## Chạy theo từng bước

### 1. Kiểm tra dữ liệu và phân đoạn

```bash
python -m bt1 preprocess --dataset data --output outputs/bt1/preprocess
```

Xem [thống kê 210 file](../outputs/bt1/preprocess/segment_stats.csv)
và [hình mẫu đã phân đoạn](../outputs/bt1/preprocess/segmentation.svg).

### 2. Chọn tham số trên tập huấn luyện

```bash
python -m bt1 validate --dataset data --output outputs/bt1
```

Mỗi lượt giữ lại một người để kiểm định, dùng 27 người còn lại để tạo mẫu.
Kết quả chọn ngưỡng RMS tương đối `0,12` và chuẩn hóa L1 theo từng file.
Xem [kết quả từng thử nghiệm](../outputs/bt1/validation.csv) và
[tham số đã chọn](../outputs/bt1/validation_settings.json).

### 3. Huấn luyện lại và kiểm thử

```bash
python -m bt1 evaluate --dataset data --output outputs/bt1 --model-output models/bt1/model.npz
python -m bt1 evaluate --dataset data --baseline --output outputs/bt1-baseline --model-output models/bt1/baseline.npz
```

Lệnh `evaluate` tự chọn lại tham số trên tập train, tạo mẫu từ đủ 28 người
rồi nhận dạng 70 file test cho mỗi FFT. Có thể chạy trực tiếp bước này.
Lệnh `--baseline` dùng phổ biên độ gốc để đối chứng.

### 4. Nhận dạng một file

```bash
python -m bt1 predict data/NguyenAmKiemThu-16k/32MTP/a.wav --model models/bt1/model.npz
```

## Kết quả kiểm thử

| Số điểm FFT | Phổ biên độ gốc | Phổ chuẩn hóa L1 |
| ---: | ---: | ---: |
| 512 | 57/70 (81,43%) | 61/70 (87,14%) |
| 1024 | 57/70 (81,43%) | 61/70 (87,14%) |
| 2048 | 57/70 (81,43%) | 61/70 (87,14%) |

Ba cấu hình đồng hạng nên dùng FFT 512 để trình bày ma trận. Với L1,
`/a/` và `/e/` cùng đúng 13/14. Có 3 mẫu `/o/` bị nhận thành `/a/`,
là cặp nhầm nhiều nhất.

- [Dự đoán từng file](../outputs/bt1/predictions.csv)
- [Bảng độ chính xác](../outputs/bt1/accuracy.csv)
- [Ma trận nhầm lẫn](../outputs/bt1/confusion_matrix.svg)
- [Năm phổ đại diện tại FFT 512](../outputs/bt1/spectra_512.svg)
- [Hai chiều FFT của tập kiểm thử](../outputs/bt1/test_features_2d.svg)
- [Kết quả đối chứng](../outputs/bt1-baseline/accuracy.csv)

## Cấu trúc mã nguồn

| File | Vai trò |
| --- | --- |
| `audio.py` | Đọc WAV, kiểm tra tập dữ liệu, phân đoạn RMS và trích xuất phổ FFT |
| `model.py` | Chuẩn hóa phổ, so khớp Euclidean và kiểm định theo người nói |
| `__main__.py` | Các lệnh tiền xử lý, kiểm định, đánh giá và nhận dạng WAV |
| `plots.py` | Xuất đồ thị phân đoạn, phổ, ma trận và phân bố 2D |

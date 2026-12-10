# Bài 1 – Nhận dạng nguyên âm không phụ thuộc người nói bằng phổ FFT

## Thông tin sinh viên thực hiện

| Thông tin | Nội dung |
| --- | --- |
| Họ và tên | Ngô Văn Quang Long |
| Mã số sinh viên | 102230198 |
| Lớp sinh hoạt | 23T_DT1 |
| Học phần | Xử lý tiếng nói |
| Lớp học phần | 23N14 |
| GitHub | [nvqlong123](https://github.com/nvqlong123) |

## Mô tả đề tài

Nhận dạng năm nguyên âm tiếng Việt /a/, /e/, /i/, /o/, /u/ từ file WAV của người nói chưa xuất hiện trong tập huấn luyện. Chương trình tách vùng nguyên âm bằng RMS ngắn hạn, trích phổ FFT ở một phần ba giữa của vùng phát âm và so khớp với năm mẫu bằng khoảng cách Euclidean. Thực nghiệm khảo sát FFT 512, 1024 và 2048 điểm, đồng thời so sánh phổ chuẩn hóa L1 với phổ biên độ gốc.

## Cài đặt

Dùng Python 3.10 trở lên. Chạy lệnh từ thư mục gốc của repo.

```bash
python -m pip install -r bt1/requirements.txt
```

## Dữ liệu

```text
data/
├── NguyenAmHuanLuyen-16k/<mã người nói>/{a,e,i,o,u}.wav
└── NguyenAmKiemThu-16k/<mã người nói>/{a,e,i,o,u}.wav
```

| Tập | Số người nói | Số file mỗi nguyên âm | Tổng số file |
| --- | ---: | ---: | ---: |
| Huấn luyện | 28 | 28 | 140 |
| Kiểm thử | 14 | 14 | 70 |
| Tổng | 42 | 42 | 210 |

Hai tập không trùng mã người nói. Các file đều là WAV PCM 16 bit, mono, 16 kHz. Tên file cung cấp nhãn thật để huấn luyện hoặc chấm kết quả. Lệnh dự đoán xác định nhãn từ tín hiệu âm thanh. Nếu dữ liệu nằm ở thư mục khác, đổi giá trị của `--dataset` sang thư mục chứa hai tập trên.

## Chạy theo từng bước

| Bước | Lệnh | Nội dung | Đầu ra chính |
| --- | --- | --- | --- |
| 1 | `python -m bt1 preprocess --dataset data --output outputs/bt1/preprocess` | Kiểm tra dữ liệu và tìm ranh giới nguyên âm, vùng giữa của từng file | [segment_stats.csv](../outputs/bt1/preprocess/segment_stats.csv), [segmentation.svg](../outputs/bt1/preprocess/segmentation.svg) |
| 2 | `python -m bt1 validate --dataset data --output outputs/bt1` | Chọn ngưỡng RMS và kiểu chuẩn hóa bằng kiểm định bỏ ra từng người nói trên tập train | [validation.csv](../outputs/bt1/validation.csv), [validation_settings.json](../outputs/bt1/validation_settings.json) |
| 3 | `python -m bt1 evaluate --dataset data --output outputs/bt1 --model-output models/bt1/model.npz` | Tạo năm mẫu cho mỗi FFT từ 28 người huấn luyện và nhận dạng 70 file test | [model.npz](../models/bt1/model.npz), [accuracy.csv](../outputs/bt1/accuracy.csv), [predictions.csv](../outputs/bt1/predictions.csv) |
| 4 | `python -m bt1 evaluate --dataset data --baseline --output outputs/bt1-baseline --model-output models/bt1/baseline.npz` | Chạy đối chứng với phổ biên độ gốc | [baseline.npz](../models/bt1/baseline.npz), [accuracy.csv](../outputs/bt1-baseline/accuracy.csv) |
| 5 | `python -m bt1 predict data/NguyenAmKiemThu-16k/32MTP/a.wav --model models/bt1/model.npz` | Nạp mô hình đã lưu để nhận dạng một file | Nhãn dự đoán, kích thước FFT và khoảng cách đến năm mẫu |

Lệnh `evaluate` tự kiểm định tham số trên tập huấn luyện nên có thể chạy ngay sau khi cài phụ thuộc. Lệnh `predict` dùng cấu hình FFT lưu trong mô hình. Có thể thêm `--n-fft 512`, `--n-fft 1024` hoặc `--n-fft 2048` để chọn kích thước cụ thể.

### Kiểm tra kết quả đã xuất

```bash
python -m bt1 verify --dataset data --output outputs/bt1
python -m bt1 verify --dataset data --output outputs/bt1-baseline
```

Lệnh kiểm tra rằng mỗi cấu hình FFT có đủ 70 file test khác nhau. Lệnh cũng đối chiếu nhãn thật, cột Đúng/Sai, số liệu trong bảng độ chính xác và từng ô của ma trận nhầm lẫn.

## Phương pháp

1. **Phân đoạn.** Tính RMS theo khung 25 ms (400 mẫu), bước dịch 10 ms (160 mẫu). Ngưỡng của mỗi file là `q20 + α × (RMS_max − q20)`, với `q20` là phân vị 20% của dãy RMS. Chương trình gộp các cụm cách nhau tối đa ba khung dưới ngưỡng, rồi giữ cụm chứa đỉnh RMS.
2. **Chọn vùng ổn định và tính FFT.** Lấy một phần ba giữa của vùng nguyên âm. Với mỗi khung trong vùng giữa, trừ giá trị trung bình, nhân cửa sổ Hamming rồi tính trị tuyệt đối FFT bằng NumPy. Chương trình dùng đủ `N_FFT` phần tử để so khớp.
3. **Tạo mẫu.** Lấy trung bình phổ của các khung trong từng file. Với L1, chia vector trung bình cho tổng trị tuyệt đối các phần tử. Tiếp theo, lấy trung bình 28 vector cùng nhãn để tạo một mẫu đại diện. Mô hình lưu 5 mẫu riêng cho từng cấu hình 512, 1024 và 2048.
4. **Chọn tham số.** Thử 4 ngưỡng tương đối (0,12, 0,08, 0,18 và 0,25) kết hợp với 3 chế độ phổ (gốc, L2 và L1). Trong mỗi lượt kiểm định, dùng 27 người để tạo mẫu và giữ lại người còn lại để đánh giá. Cặp 0,12 và L1 đạt 127/140 (90,71%) ở mỗi FFT. Cặp 0,18 và L1 đồng hạng. Chương trình giữ cấu hình gặp trước. Tập test được dùng sau bước chọn tham số.
5. **Nhận dạng.** Áp dụng cùng quy trình cho file kiểm thử. Chọn mẫu có khoảng cách Euclidean nhỏ nhất trong năm mẫu cùng cấu hình FFT, rồi ghi nhãn thật, nhãn dự đoán và kết quả Đúng/Sai.

## Kết quả

| Số điểm FFT | Phổ biên độ gốc | Phổ chuẩn hóa L1 |
| ---: | ---: | ---: |
| 512 | 57/70 (81,43%) | **61/70 (87,14%)** |
| 1024 | 57/70 (81,43%) | **61/70 (87,14%)** |
| 2048 | 57/70 (81,43%) | **61/70 (87,14%)** |

Chuẩn hóa L1 giúp nhận đúng thêm 4 file, tăng 5,71 điểm phần trăm. Ba cấu hình L1 đồng hạng nên dùng FFT 512 để trình bày ma trận nhầm lẫn. Hàng là nhãn thật và cột là nhãn dự đoán. Mỗi hàng có 14 file và đường chéo có tổng 61 file đúng.

| Nhãn thật | /a/ | /e/ | /i/ | /o/ | /u/ |
| --- | ---: | ---: | ---: | ---: | ---: |
| /a/ | **13** | 0 | 0 | 1 | 0 |
| /e/ | 0 | **13** | 0 | 1 | 0 |
| /i/ | 0 | 0 | 12 | 0 | 2 |
| /o/ | **3** | 0 | 0 | 11 | 0 |
| /u/ | 0 | 0 | 2 | 0 | 12 |

/a/ và /e/ cùng nhận đúng nhiều nhất (13/14). /o/ bị nhận sai nhiều nhất (3/14), cả ba lần đều thành /a/. Ví dụ, file `34MQP/o.wav` có khoảng cách đến mẫu /a/ là 0,05465 và đến mẫu /o/ là 0,07227 nên chương trình chọn /a/.

- [Dự đoán từng file và năm khoảng cách](../outputs/bt1/predictions.csv)
- [Ma trận nhầm lẫn dạng CSV](../outputs/bt1/confusion_matrix.csv) và [hình minh họa](../outputs/bt1/confusion_matrix.svg)
- Đồ thị năm phổ đại diện tại FFT [512](../outputs/bt1/spectra_512.svg), [1024](../outputs/bt1/spectra_1024.svg) và [2048](../outputs/bt1/spectra_2048.svg)
- [Phân bố file test trên hai chiều FFT](../outputs/bt1/test_features_2d.svg) và [phân đoạn file nhận sai](../outputs/bt1/error_segmentation.svg)

## Cấu trúc mã nguồn

| Đường dẫn | Vai trò |
| --- | --- |
| `bt1/audio.py` | Đọc WAV, kiểm tra tập dữ liệu, phân đoạn RMS và trích phổ FFT |
| `bt1/model.py` | Chuẩn hóa phổ, tính khoảng cách Euclidean và kiểm định theo người nói |
| `bt1/__main__.py` | Các lệnh tiền xử lý, kiểm định, đánh giá và nhận dạng một WAV |
| `bt1/verification.py` | Đối chiếu bảng kết quả với tập kiểm thử |
| `bt1/plots.py` | Vẽ vùng phân đoạn, phổ, ma trận nhầm lẫn và phân bố 2D |
| `models/bt1/` | Hai mô hình đã huấn luyện, gồm bản L1 và bản đối chứng |
| `outputs/bt1/` và `outputs/bt1-baseline/` | Kết quả thực nghiệm của hai lần chạy |

## Tài liệu tham khảo

- Đề thi cuối kỳ học phần Xử lý tiếng nói, phần Bài 1 và bản cập nhật tập dữ liệu nguyên âm.
- Ninh Khánh Duy, *Chapter 6 – Speech Signal Processing*, tài liệu học phần về phân tích ngắn hạn và phân đoạn.
- *So sánh phương pháp đường bao phổ và phương pháp ảnh phổ trong tìm kiếm âm nhạc*, CITA 2021, phần mô hình so khớp mẫu.

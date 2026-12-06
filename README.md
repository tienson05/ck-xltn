# BT4: Nhận dạng tiếng nói rời rạc bằng MFCC và GMM-HMM

## Cấu trúc dự án

```text
ck-xltn/
├── Dataset_Train/                 # Dữ liệu gốc, giữ nguyên
├── src/                           # Mã nguồn ứng dụng và thuật toán
├── tests/                         # Kiểm thử tự động
├── outputs/
│   ├── models/                    # Model và cấu hình huấn luyện
│   └── reports/                   # CSV, XLSX, PNG, PDF và cache
├── requirements.txt
└── README.md
```

Mọi lệnh dưới đây chạy tại thư mục gốc repo. Dữ liệu gốc `Dataset_Train/`
không bị di chuyển hay chỉnh sửa.

## Cài đặt và kiểm thử

```bash
py -3.11 -m pip install -r requirements.txt
py -3.11 -m unittest discover -s tests
```

## Khảo sát dữ liệu

```bash
py -3.11 -m src.data_survey
```

Lưu thống kê WAV, nhãn và hình mẫu vào `outputs/reports/data_survey/`.

## Tiền xử lý và MFCC

`src.audio_preprocessing` và `src.feature_extraction` dùng cùng pipeline cho
train và nhận dạng: mono, resample 16 kHz, trim khoảng lặng đầu/cuối,
pre-emphasis, frame 25 ms / bước 10 ms, Hamming, rồi ghép 13 MFCC tĩnh,
13 Delta và 13 Delta-Delta. Mỗi tệp trả về chuỗi có dạng `(T, 39)` theo thứ tự
frame; không lấy trung bình theo thời gian.

```bash
py -3.11 -m src.visualize_mfcc --samples 3
```

Hình được lưu trong `outputs/reports/mfcc_visualization/`.

## Thuật toán và huấn luyện

`src.gmm` cài đặt Gaussian mixture covariance đường chéo; `src.hmm` và
`src.gmm_hmm` cài Forward, Viterbi và Baum–Welch trong log-domain cho topology
Left-to-Right.

Huấn luyện 52 mô hình từ dữ liệu của 20 speaker:

```bash
py -3.11 -m src.model_training --states 5 --mixes 2 --max-iter 30
```

Mỗi WAV được giữ là một chuỗi MFCC riêng. Model lưu tại
`outputs/models/word_models/`, cùng `training_config.json` và
`log_likelihood.csv`. Chạy lại cùng cấu hình sẽ tiếp tục các model chưa được
lưu hoàn tất.

Vẽ likelihood thực tế riêng từng từ:

```bash
py -3.11 -m src.visualize_training
```

Tạo PNG và `convergence.csv` trong `outputs/reports/training_plots/`.

## Cross-validation chọn siêu tham số

```bash
py -3.11 -m src.cross_validation
```

Chạy 5-fold theo speaker trên `Dataset_Train`, với `nStates=3,5,7,9,11`,
`nMixes=1,2,3`, seed cố định, MFCC cache và checkpoint từng fold. Kết quả gồm
`cv_results.csv`, `cv_results.xlsx`, `best_config.json`, `cv_accuracy.png`,
`mfcc_features.pkl` và `cv_checkpoint.pkl`, lưu trong
`outputs/reports/cross_validation/`. Không dùng Dataset_Test.

Có thể giảm hoặc tăng số worker bằng `--workers`, ví dụ:
`py -3.11 -m src.cross_validation --workers 2`.

## Nhận dạng tập test

Khi có WAV kiểm thử, chạy:

```bash
py -3.11 -m src.hmm_predict --test-dir path/to/test
```

Mặc định nạp các model từ `outputs/models/word_models/` và lưu prediction,
confusion matrix, accuracy cùng tối đa 5 biểu đồ Viterbi vào
`outputs/reports/test/`.

# Bài 4 – Nhận dạng tiếng nói rời rạc không phụ thuộc người nói bằng MFCC + GMM-HMM

## Thông tin sinh viên thực hiện

- **Họ và tên:** Huỳnh Bảo Toàn
- **Lớp học phần:** 23Nh14
- **GitHub ID:** [toanhuynh712](https://github.com/toanhuynh712)

## Mô tả đề tài

Nhận dạng 52 từ tiếng Việt bằng đặc trưng MFCC và mô hình Markov ẩn có hàm
mật độ output là hỗn hợp Gauss (GMM-HMM), với topology trái-phải và ma trận
hiệp phương sai đường chéo. Mỗi phát ngôn được biểu diễn bằng chuỗi frame MFCC,
không lấy trung bình đặc trưng theo thời gian.

## Cài đặt

Mở PowerShell tại thư mục gốc project:

```powershell
py -3.11 -m pip install -r requirements.txt
py -3.11 -m unittest discover -s tests
```

## Dữ liệu

```text
Dataset_Train/
└── Dataset_NhanDangTuRoiRac/
    ├── train/<speaker>/<speaker><word-number>.wav
    ├── test/<speaker>/<speaker><word-number>.wav (nếu được cung cấp)
    └── TextLabels.docx
```

Tập huấn luyện có 20 speaker A–T, mỗi speaker đọc 52 từ (tổng cộng 1.040 WAV).
Nhãn được đọc từ `TextLabels.docx`; ví dụ `A01.wav` tương ứng nhãn `VC001`.
Giữ nguyên cấu trúc thư mục và dữ liệu gốc. Khi nhận Dataset_Test, có thể đặt
ở thư mục `Dataset_Test/` tại gốc project hoặc thay đường dẫn trong các lệnh
bên dưới bằng vị trí thực tế.

## Chạy theo từng bước

Chạy các bước 0–3 để khảo sát dữ liệu, chọn và huấn luyện mô hình. Khi đã có
Dataset_Test, chạy bước 4 để nhận dạng/đánh giá và bước 5 để trực quan hóa
chuỗi trạng thái Viterbi.

| Bước | Lệnh | Nội dung | Đầu ra chính (`outputs/`) |
|---|---|---|---|
| 0 | `py -3.11 -m src.data_survey` | Kiểm tra cấu trúc dữ liệu, nhãn và thuộc tính WAV | `reports/data_survey/` |
| 1 | `py -3.11 -m src.visualize_mfcc --samples 3` | Vẽ waveform, MFCC, Delta và Delta-Delta của các mẫu | `reports/mfcc_visualization/` |
| 2 | `py -3.11 -m src.cross_validation` | Chọn `nStates`, `nMixes` bằng speaker-grouped 5-fold CV; N_MFCC cố định 39 | `reports/cross_validation/` |
| 3 | `py -3.11 -m src.final_training` | Huấn luyện lại 52 mô hình tốt nhất trên toàn bộ tập train | `models/word_models/final/` |
| 4a | `py -3.11 -m src.final_recognition --input "Dataset_Test"` | Dự đoán nhãn cho tất cả WAV trong tập test | `reports/test/final_predictions.csv` |
| 4b | `py -3.11 -m src.final_evaluation --test-dir "Dataset_Test"` | Tính accuracy và confusion matrix từ nhãn trong tên file | `reports/test/` |
| 5 | `py -3.11 -m src.viterbi_visualization --input "Dataset_Test"` | Vẽ chuỗi trạng thái Viterbi trên tối đa 5 WAV test | `reports/test_viterbi/` |

Bước 3 đọc cấu hình tốt nhất từ `outputs/reports/cross_validation/best_config.json`.
Nếu cấu hình này chưa tồn tại, cần chạy bước 2 trước. Bước 4b chỉ cho kết quả
đáng tin cậy khi tên file test mã hóa nhãn thật theo quy tắc của dataset.

## Phương pháp

1. **Tiền xử lý:** chuyển âm thanh về mono, resample về 16 kHz, xử lý khoảng
   lặng đầu/cuối, pre-emphasis, chia frame 25 ms với bước nhảy 10 ms và áp dụng
   cửa sổ Hamming.
2. **Đặc trưng:** trích 13 MFCC tĩnh, 13 Delta và 13 Delta-Delta. Mỗi WAV được
   giữ thành ma trận `(T, 39)` theo thứ tự frame.
3. **Mô hình:** mỗi từ có một GMM-HMM trái-phải với covariance đường chéo.
   Huấn luyện bằng Baum–Welch/EM; Forward dùng tính log-likelihood và Viterbi
   tìm chuỗi trạng thái tối ưu.
4. **Nhận dạng:** tính log-likelihood chuỗi đặc trưng dưới từng mô hình từ và
   chọn nhãn có điểm cao nhất.
5. **Chọn mô hình:** speaker-grouped 5-fold CV, không để cùng speaker xuất hiện
   trong cả train và validation của một fold. N_MFCC cố định 39; mặc định thử
   `nStates = 3, 5, 7, 9, 11` và `nMixes = 1, 2, 3`. Mô hình được chọn sẽ được
   huấn luyện lại trên toàn bộ tập train.

## Kết quả baseline

| | Giá trị |
|---|---|
| N_MFCC | 39 |
| nStates | 11 |
| nMixes | 1 |
| Độ chính xác speaker-grouped 5-fold CV | 76,63% (797/1.040) |

Accuracy trên tập test cần được tính trên Dataset_Test được cung cấp và báo cáo
riêng. Kết quả đánh giá trên các speaker đã xuất hiện trong tập train không
được xem là đánh giá độc lập theo speaker.

## Cấu trúc mã nguồn

```text
src/
├── audio_preprocessing.py       đọc WAV, mono/resample và xử lý khoảng lặng
├── feature_extraction.py        MFCC 39 chiều
├── gmm.py                       Gaussian mixture covariance đường chéo
├── hmm.py, gmm_hmm.py           mô hình HMM, Forward, Viterbi và Baum–Welch
├── model_training.py            pipeline huấn luyện ban đầu
├── cross_validation.py          speaker-grouped 5-fold và chọn siêu tham số
├── final_training.py            retrain và lưu 52 mô hình cuối
├── final_recognition.py         dự đoán nhãn cho WAV mới
├── final_evaluation.py          accuracy và confusion matrix
└── viterbi_visualization.py     trực quan hóa chuỗi trạng thái

outputs/
├── models/word_models/          artifacts của pipeline huấn luyện ban đầu
│   └── final/                   52 mô hình baseline cuối cùng
└── reports/                     báo cáo CV, dự đoán, đánh giá và hình ảnh
```

## Chạy Dataset_Test

Các lệnh sau chạy tại thư mục gốc repo. Đường dẫn model mặc định là
`outputs\models\word_models\final`; không cần huấn luyện lại nếu các model này
đã có. Nếu test nằm nơi khác, thay `"Dataset_Test"` bằng đường dẫn thực tế.

### 1. Xuất dự đoán

```powershell
py -3.11 -m src.final_recognition --input "Dataset_Test" --model-dir "outputs\models\word_models\final" --output-csv "outputs\reports\test\final_predictions.csv"
```

CSV chứa nhãn dự đoán, số frame và log-likelihood của từng mô hình. `--input`
cũng có thể trỏ tới một file WAV riêng lẻ.

### 2. Accuracy và confusion matrix

Chỉ chạy bước này khi tên file chứa nhãn thật theo đúng quy tắc dataset, ví dụ
`A01.wav` tương ứng `VC001`:

```powershell
py -3.11 -m src.final_evaluation --test-dir "Dataset_Test" --model-dir "outputs\models\word_models\final" --output-dir "outputs\reports\test"
```

Các đầu ra gồm `final_predictions.csv`, `evaluation_predictions.csv`,
`confusion_matrix.csv`, `accuracy.txt` và `accuracy.json` trong
`outputs\reports\test\`.

### 3. Chuỗi trạng thái Viterbi

```powershell
py -3.11 -m src.viterbi_visualization --input "Dataset_Test" --model-dir "outputs\models\word_models\final" --output-dir "outputs\reports\test_viterbi" --samples 5 --seed 42
```

Lệnh chọn ngẫu nhiên tối đa 5 file và lưu hình PNG cùng chuỗi trạng thái CSV
trong `outputs\reports\test_viterbi\`. Chế độ này không tính accuracy.

## Tài liệu tham khảo

- [3] Lê Vũ Công Hòa et al., “Xây dựng mô-đun điều khiển bằng giọng nói trong
  ứng dụng đọc báo điện tử cho người khiếm thị”, CITA, 2017.

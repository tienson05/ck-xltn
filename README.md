# Bài 4 – Nhận dạng tiếng nói rời rạc không phụ thuộc người nói bằng MFCC + GMM-HMM

## Thông tin sinh viên thực hiện

- **Họ và tên:** Huỳnh Bảo Toàn
- **Lớp học phần:** 23Nh14
- **GitHub ID:** [toanhuynh712](https://github.com/toanhuynh712)

## Mô tả đề tài

Nhận dạng 52 từ tiếng Việt bằng đặc trưng MFCC và mô hình Markov ẩn có hàm mật
độ phát xạ là hỗn hợp Gauss (GMM-HMM). Mỗi từ có một HMM topology trái-phải,
Gaussian dùng covariance đường chéo. Phát ngôn được biểu diễn bằng chuỗi frame
MFCC, không lấy trung bình đặc trưng theo thời gian.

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
    ├── test/<speaker>/<speaker><word-number>.wav
    └── TextLabels.docx
```

Tập train gồm 20 speaker A–T, mỗi speaker đọc 52 từ, tổng cộng 1.040 WAV.
Nhãn được đọc từ `TextLabels.docx`; ví dụ `A01.wav` ánh xạ sang `VC001`.
Khảo sát ghi nhận toàn bộ WAV train đọc được, 16 kHz, mono, 16-bit. Có một file
có 5 mẫu đạt full-scale; xem `outputs/reports/data_survey/summary.txt` và
`issues.csv` để biết chi tiết.

## Chạy theo từng bước

Chạy các bước 0–3 theo thứ tự để khảo sát dữ liệu, chọn cấu hình và huấn luyện
mô hình cuối. Khi có tập test, chạy bước 4. Bước 5 tạo hình trực quan hóa phục
vụ báo cáo.

| Bước | Lệnh | Nội dung | Đầu ra chính (`outputs/`) |
|---|---|---|---|
| 0 | `py -3.11 -m src.data_survey` | Kiểm tra cấu trúc, nhãn và thuộc tính WAV | `reports/data_survey/` |
| 1 | `py -3.11 -m src.visualize_mfcc --samples 3` | Vẽ waveform, MFCC, Delta và Delta-Delta | `reports/mfcc_visualization/` |
| 2 | `py -3.11 -m src.cross_validation` | Thử 15 cấu hình bằng speaker-grouped 5-fold CV | `reports/cross_validation/` |
| 3 | `py -3.11 -m src.final_training` | Huấn luyện lại 52 mô hình tốt nhất trên toàn bộ train | `models/word_models/final/` |
| 4 | `py -3.11 -m src.test_report --test-dir "Dataset_Train\Dataset_NhanDangTuRoiRac\test"` | Chạy toàn bộ đánh giá test và Viterbi | `reports/test/` |
| 5 | `py -3.11 -m src.visualize_model_structure` | Tạo PCA/t-SNE 2D và heatmap Gaussian theo state | `reports/model_visualization/` |

Bước 3 dùng cấu hình tại `outputs/reports/cross_validation/best_config.json`.
Nếu cấu hình chưa có hoặc thay đổi, hãy chạy lại bước 2 trước bước 3. Bước 4
đọc nhãn thật từ số thứ tự trong tên WAV theo `TextLabels.docx`.

## Phương pháp

1. **Tiền xử lý:** chuyển mono, resample về 16 kHz, cắt khoảng lặng theo năng
   lượng frame (ngưỡng 20 dB dưới mức cao nhất, đệm 100 ms mỗi đầu), pre-emphasis
   0,97, frame 25 ms, bước nhảy 10 ms và cửa sổ Hamming.
2. **Đặc trưng:** 13 MFCC tĩnh + 13 Delta + 13 Delta-Delta. Mỗi phát ngôn là
   ma trận `(T, 39)` theo đúng thứ tự frame.
3. **Mô hình:** 52 GMM-HMM trái-phải, covariance đường chéo; huấn luyện bằng
   Baum-Welch/EM. Forward tính log-likelihood, Viterbi tìm chuỗi trạng thái
   tối ưu.
4. **Nhận dạng:** chấm log-likelihood của chuỗi MFCC trên 52 mô hình và chọn
   nhãn có điểm cao nhất.
5. **Chọn mô hình:** N_MFCC cố định 39; thử `nStates = {3, 5, 7, 9, 11}` và
   `nMixes = {1, 2, 3}` bằng speaker-grouped 5-fold CV. Mỗi fold giữ riêng
   4 speaker validation, không để speaker trùng giữa train và validation.
   Mô hình tốt nhất được huấn luyện lại bằng toàn bộ tập train.

## Kết quả

| | Giá trị |
|---|---|
| Cấu hình được chọn | N_MFCC = 39, nStates = 11, nMixes = 1 |
| Speaker-grouped 5-fold OOF | **82,31% (856/1.040)** |
| Độ lệch chuẩn giữa 5 fold | 10,12 điểm phần trăm |
| Baseline cũ, cùng fold | 76,63% (797/1.040) |
| Mức cải thiện | **+5,67 điểm phần trăm** |

Baseline dùng ngưỡng cắt khoảng lặng 30 dB; pipeline được chọn dùng 20 dB và
đệm 100 ms. Trên một cách chia speaker 5-fold khác, baseline đạt 75,67%, còn
pipeline mới đạt 84,04%. Các kết quả này là OOF validation trên Dataset_Train,
không phải accuracy test độc lập. Bảng hình dùng cho slide:
`baseline_vs_improvement_table.png`.

Thư mục `Dataset_Train\Dataset_NhanDangTuRoiRac\test` hiện có trong project
không độc lập: cả 208 WAV trùng nội dung/tên với train và speaker Q–T cũng có
trong train. Kết quả 98,08% trên thư mục này chỉ là kết quả tham khảo, không
được báo cáo như khả năng tổng quát hóa trên test độc lập. Khi giảng viên cấp
tập test riêng, thay đường dẫn `--test-dir` trong lệnh bước 4.

## Đánh giá test và đầu ra

Lệnh test thực hiện theo thứ tự: quét WAV và ánh xạ nhãn từ `TextLabels`, trích
MFCC bằng pipeline dùng lúc huấn luyện, chấm điểm bằng 52 mô hình, tính Accuracy,
confusion matrix, classification report và cặp nhầm lẫn, chọn tối đa 5 mẫu
Viterbi, rồi lưu báo cáo.

```powershell
py -3.11 -m src.test_report --test-dir "Dataset_Train\Dataset_NhanDangTuRoiRac\test" --labels "Dataset_Train\Dataset_NhanDangTuRoiRac\TextLabels.docx" --model-dir "outputs\models\word_models\final" --train-dir "Dataset_Train\Dataset_NhanDangTuRoiRac\train" --output-dir "outputs\reports\test" --samples 5 --seed 42
```

Đầu ra trong `outputs\reports\test\` gồm:

- `final_predictions.csv`, `evaluation_predictions.csv`
- `confusion_matrix.csv`, `confusion_matrix.png`
- `classification_report.csv`, `classification_report.txt`
- `frequent_confusions.csv`
- `accuracy.json`, `accuracy.txt`, `test_report.json`, `test_report.txt`, `test_report.md`
- `viterbi\`: tối đa 5 hình PNG và CSV chuỗi trạng thái theo frame

Script kiểm tra đường dẫn, nhãn, speaker/file trùng với train và xác nhận model
cuối khớp cấu hình CV đang chọn. WAV cần đặt tên dạng `<speaker><word-number>.wav`,
ví dụ `A01.wav`. Nếu chỉ cần dự đoán mà không tính accuracy:

```powershell
py -3.11 -m src.final_recognition --input "Dataset_Test" --model-dir "outputs\models\word_models\final" --output-csv "outputs\reports\test\final_predictions.csv"
```

## Trực quan hóa

- Hội tụ Baum-Welch/EM cho 52 từ: `outputs/reports/final_training_plots/`;
  trạng thái hội tụ được tổng hợp trong `convergence.csv` (52/52 hội tụ).
- PCA 2D: `outputs/reports/model_visualization/word_embedding_pca.png`.
- t-SNE 2D: `outputs/reports/model_visualization/word_embedding_tsne.png`.
- Gaussian mean/độ lệch chuẩn theo state từ “Tới”:
  `outputs/reports/model_visualization/state_emissions_VC014.png`.
- Chuỗi trạng thái Viterbi test: `outputs/reports/test/viterbi/`.

Mỗi điểm trên PCA/t-SNE là một phát ngôn; mean và độ lệch chuẩn theo frame chỉ
dùng để trực quan hóa, không thay đổi đầu vào GMM-HMM. PCA hai chiều giữ 18,27%
phương sai nên không thể kết luận 52 từ được tách biệt hoàn toàn. Heatmap Gaussian
thể hiện tham số cuối theo state, không phải lịch sử hội tụ riêng từng state.

## Cấu trúc mã nguồn

```text
src/
├── audio_preprocessing.py       mono, resample và cắt khoảng lặng
├── feature_extraction.py        MFCC 39 chiều
├── gmm.py, gmm_hmm.py, hmm.py   GMM đường chéo, HMM, Forward, Viterbi, EM
├── cross_validation.py          speaker-grouped 5-fold và chọn siêu tham số
├── final_training.py            huấn luyện/lưu 52 mô hình cuối
├── final_recognition.py         nhận dạng WAV mới
├── final_evaluation.py          Accuracy và confusion matrix
├── test_report.py               điều phối toàn bộ quy trình test và báo cáo
├── viterbi_visualization.py     trực quan hóa chuỗi trạng thái
└── visualize_model_structure.py PCA/t-SNE và tham số Gaussian theo state

outputs/
├── models/word_models/final/    52 mô hình cuối theo pipeline cải tiến
└── reports/                     CV, đánh giá, dự đoán và hình trực quan hóa
```

## Tài liệu tham khảo

- [3] Lê Vũ Công Hòa et al., “Xây dựng mô-đun điều khiển bằng giọng nói trong
  ứng dụng đọc báo điện tử cho người khiếm thị”, CITA, 2017.
- [4] Ninh Khánh Duy, CITA 2021 (mô hình bài toán tìm kiếm/nhận dạng).
- L. R. Rabiner, “A tutorial on HMM and selected applications in speech
  recognition”, *Proceedings of the IEEE*, 1989.

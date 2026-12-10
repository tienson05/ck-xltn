# Bài 3 – Nhận dạng nguyên âm không phụ thuộc người nói dùng MFCC + HMM

## Thông tin sinh viên thực hiện

- **Họ và tên:** Nguyễn Tiến Sơn
- **Mã số sinh viên:** 102230370
- **Lớp sinh hoạt** 23T_DT4

## Mô tả đề tài

Nhận dạng 5 nguyên âm tiếng Việt /a/, /e/, /i/, /o/, /u/ bằng đặc trưng MFCC và
mô hình Markov ẩn có hàm mật độ output là hỗn hợp Gauss (GMM-HMM), với topology
trái-phải và ma trận hiệp phương sai đường chéo.

## Cài đặt

```bash
conda create -n xltn_env python=3.11 -y
conda activate xltn_env
pip install -r requirements.txt
```

## Dữ liệu

```
data/
├── NguyenAmHuanLuyen-16k/<mã người nói>/{a,e,i,o,u}.wav   (28 người, 140 file)
└── NguyenAmKiemThu-16k/<mã người nói>/{a,e,i,o,u}.wav     (14 người, 70 file)
```

Đặt dataset vào thư mục `data/` như trên.

## Chạy theo từng bước

| Bước | Lệnh | Nội dung | Đầu ra chính (`outputs/`) |
|---|---|---|---|
| 0 | `python data_utils.py` | Kiểm tra dataset | – |
| 1 | `python step1_preprocess.py` | Phân đoạn nguyên âm/khoảng lặng bằng Short-Time Energy, trích MFCC 13/26/39 chiều | `step1_segmentation_*.png`, `step1_mfcc_*.png` |
| 2 | `python step2_train_hmm.py [N_MFCC nStates nMixes]` | Huấn luyện 5 HMM bằng EM, vẽ đường hội tụ log-likelihood, chiếu các trạng thái lên 2D | `step2_em_convergence_*.png`, `step2_state_means_2d.png` |
| 3 | `python step3_model_selection.py` | Grid search 27 bộ {N_MFCC, nStates, nMixes} bằng 7-fold CV chia theo người nói | `step3_cv_heatmap.png`, `step3_cv_results.csv`, `best_params.json` |
| 4 | `python step4_final_test.py` | Huấn luyện lại mô hình tối ưu trên toàn bộ tập train, kiểm thử trên tập test | `step4_confusion_matrix.png`, `step4_test_predictions.csv` |
| 5 | `python step5_viterbi.py [seed]` | Vẽ chuỗi trạng thái Viterbi trên 5 mẫu test ngẫu nhiên | `step5_viterbi_5_samples.png` |

Các bước phải chạy theo thứ tự 1 → 5. Bước 3 mất khoảng 5 phút trên CPU 12 luồng.

## Phương pháp

1. **Phân đoạn** (slide Chapter 6): tính STE (dB) theo khung 25 ms, bước 10 ms.
   Ngưỡng tự động là `noise + 0.35·(peak − noise)`, với noise và peak lần lượt là
   phân vị 10% và 95%. Sau đó bỏ các xung ngắn hơn 60 ms, gộp các khoảng lặng
   ngắn hơn 300 ms, và giữ lại đoạn tiếng nói dài nhất.
2. **Đặc trưng**: MFCC 13 hệ số (librosa, n_fft = 512, 26 bộ lọc Mel). Có thêm
   delta (26 chiều) và delta-delta (39 chiều). HMM mô hình hoá **cả chuỗi khung**
   của đoạn nguyên âm.
3. **Mô hình**: mỗi nguyên âm có 1 `GMMHMM` (hmmlearn) với topology trái-phải,
   `covariance_type="diag"`. Khởi tạo bằng phân đoạn đều kết hợp K-means
   (giống HTK), rồi huấn luyện bằng Baum-Welch.
4. **Nhận dạng**: tính `argmax_v log P(O | HMM_v)`.
5. **Chọn mô hình**: dùng GroupKFold 7 fold theo người nói, chỉ trên tập train.
   Mô hình tốt nhất được huấn luyện lại trên toàn bộ tập train trước khi test.

## Kết quả

| | Giá trị |
|---|---|
| Mô hình tối ưu (CV) | N_MFCC = 39, nStates = 4, nMixes = 3 |
| Độ chính xác 7-fold CV | 94.29 % |
| **Độ chính xác trên tập test** | **95.71 % (67/70)** |
| Lỗi | /a/ → /o/ (2 lần), /i/ → /u/ (1 lần) |

## Cấu trúc mã nguồn

```
config.py               tham số chung
data_utils.py           đọc danh sách file + nhãn + người nói
segmentation.py         phân đoạn nguyên âm / khoảng lặng (STE)
features.py             MFCC + delta + cache
hmm_model.py            GMM-HMM trái-phải, huấn luyện, nhận dạng
step1_..step5_*.py      các bước thực nghiệm
```

## Tài liệu tham khảo

- [3] Lê Vũ Công Hòa et al., "Xây dựng mô-đun điều khiển bằng giọng nói trong
  ứng dụng đọc báo điện tử cho người khiếm thị", CITA 2017.
- [4] Ninh Khánh Duy, CITA 2021 (mô hình bài toán tìm kiếm / nhận dạng).
- L. R. Rabiner, "A tutorial on HMM and selected applications in speech
  recognition", Proc. IEEE, 1989.

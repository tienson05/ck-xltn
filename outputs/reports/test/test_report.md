# Báo cáo đánh giá tập test

- **Số mẫu:** 208
- **Đúng:** 204
- **Accuracy:** **98.08%**
- **Tính độc lập:** Chưa chứng minh độc lập — phát hiện trùng file/tên WAV/speaker với tập train. Không dùng kết quả làm đánh giá độc lập.

## Classification report

```text
label                   precision     recall   f1-score    support
------------------------------------------------------------------
VC001 Chủ                   1.000      1.000      1.000          4
VC002 Về                    1.000      1.000      1.000          4
VC003 Vào                   1.000      1.000      1.000          4
VC004 Tải                   1.000      0.750      0.857          4
VC005 Đầu                   1.000      1.000      1.000          4
VC006 Cuối                  0.800      1.000      0.889          4
VC007 Kế                    1.000      1.000      1.000          4
VC008 Trước                 1.000      1.000      1.000          4
VC009 Dừng                  1.000      1.000      1.000          4
VC010 Ngừng                 1.000      1.000      1.000          4
VC011 Đọc                   1.000      1.000      1.000          4
VC012 Tiếp                  1.000      1.000      1.000          4
VC013 Lui                   1.000      1.000      1.000          4
VC014 Tới                   0.800      1.000      0.889          4
VC015 Tăng                  1.000      1.000      1.000          4
VC016 To                    0.800      1.000      0.889          4
VC017 Giảm                  1.000      1.000      1.000          4
VC018 Nhỏ                   1.000      1.000      1.000          4
VC019 Lại                   1.000      0.750      0.857          4
VC020 Lặp                   0.800      1.000      0.889          4
VC021 Nhanh                 1.000      1.000      1.000          4
VC022 Chậm                  1.000      1.000      1.000          4
VC023 Lưu                   1.000      1.000      1.000          4
VC024 Xóa                   1.000      1.000      1.000          4
VC025 Hủy                   1.000      0.750      0.857          4
VC026 Chạy                  1.000      1.000      1.000          4
VC027 Xong                  1.000      1.000      1.000          4
VC028 Đúng                  1.000      1.000      1.000          4
VC029 Sai                   1.000      1.000      1.000          4
VC030 Giúp                  1.000      1.000      1.000          4
VC031 Giờ                   1.000      1.000      1.000          4
VC032 Ngày                  1.000      1.000      1.000          4
VC033 Tươi                  1.000      1.000      1.000          4
VC034 Có                    1.000      0.750      0.857          4
VC035 Không                 1.000      1.000      1.000          4
VC036 Mục                   1.000      1.000      1.000          4
VC037 Bài                   1.000      1.000      1.000          4
VC038 Một                   1.000      1.000      1.000          4
VC039 Hai                   1.000      1.000      1.000          4
VC040 Ba                    1.000      1.000      1.000          4
VC041 Bốn                   1.000      1.000      1.000          4
VC042 Năm                   1.000      1.000      1.000          4
VC043 Sáu                   1.000      1.000      1.000          4
VC044 Bảy                   1.000      1.000      1.000          4
VC045 Tám                   1.000      1.000      1.000          4
VC046 Chín                  1.000      1.000      1.000          4
VC047 A                     1.000      1.000      1.000          4
VC048 E                     1.000      1.000      1.000          4
VC049 I                     1.000      1.000      1.000          4
VC050 O                     1.000      1.000      1.000          4
VC051 U                     1.000      1.000      1.000          4
VC052 Thổ địa               1.000      1.000      1.000          4
macro avg                   0.985      0.981      0.980        208
weighted avg                0.985      0.981      0.980        208
```

## Các nhầm lẫn thường gặp

- Tải → Tới: 1
- Lại → Lặp: 1
- Hủy → Cuối: 1
- Có → To: 1

## Confusion matrix

![Confusion matrix](confusion_matrix.png)

## Viterbi examples

- `Dataset_Train\Dataset_NhanDangTuRoiRac\test\Q\Q19.wav` → `VC019 Lại`: [test_01_Q19_VC019.png](viterbi/test_01_Q19_VC019.png)
- `Dataset_Train\Dataset_NhanDangTuRoiRac\test\R\R39.wav` → `VC039 Hai`: [test_02_R39_VC039.png](viterbi/test_02_R39_VC039.png)
- `Dataset_Train\Dataset_NhanDangTuRoiRac\test\S\S31.wav` → `VC031 Giờ`: [test_03_S31_VC031.png](viterbi/test_03_S31_VC031.png)
- `Dataset_Train\Dataset_NhanDangTuRoiRac\test\T\T03.wav` → `VC003 Vào`: [test_04_T03_VC003.png](viterbi/test_04_T03_VC003.png)
- `Dataset_Train\Dataset_NhanDangTuRoiRac\test\T\T52.wav` → `VC052 Thổ địa`: [test_05_T52_VC052.png](viterbi/test_05_T52_VC052.png)

## OOF validation reference

Speaker-grouped 5-fold OOF: **856/1040 = 82.31%**.
Đây là validation trên Dataset_Train, không phải kết quả test.

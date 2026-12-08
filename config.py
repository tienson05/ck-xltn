"""
Cấu hình chung cho Bài 3: Nhận dạng nguyên âm dùng MFCC + HMM (GMM-HMM).
Mọi tham số dùng chung giữa các bước đều đặt ở đây.
"""
import os
from pathlib import Path

# ----------------------------------------------------------------------------
# Đường dẫn
# ----------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent

# Ưu tiên dataset nằm trong repo (thư mục data/), nếu không có thì dùng thư mục
# tài liệu của môn học. Có thể ghi đè bằng biến môi trường VOWEL_DATA_DIR.
_candidates = [
    os.environ.get("VOWEL_DATA_DIR"),
    ROOT_DIR / "data",
    ROOT_DIR.parent / "TaiLieu-CK" / "Dataset_vowels",
]
DATA_DIR = next(Path(p) for p in _candidates if p and Path(p).exists())

TRAIN_DIR = DATA_DIR / "NguyenAmHuanLuyen-16k"
TEST_DIR = DATA_DIR / "NguyenAmKiemThu-16k"

OUTPUT_DIR = ROOT_DIR / "outputs"     # hình vẽ, bảng kết quả
MODEL_DIR = ROOT_DIR / "models"       # mô hình đã huấn luyện
CACHE_DIR = ROOT_DIR / "cache"        # cache đặc trưng MFCC
for _d in (OUTPUT_DIR, MODEL_DIR, CACHE_DIR):
    _d.mkdir(exist_ok=True)

# ----------------------------------------------------------------------------
# Nhãn
# ----------------------------------------------------------------------------
VOWELS = ["a", "e", "i", "o", "u"]

# ----------------------------------------------------------------------------
# Tham số xử lý tín hiệu
# ----------------------------------------------------------------------------
SR = 16000                 # tần số lấy mẫu (Hz)
FRAME_MS = 25              # độ dài khung (ms)
HOP_MS = 10                # bước dịch khung (ms)
FRAME_LEN = int(SR * FRAME_MS / 1000)   # 400 mẫu
HOP_LEN = int(SR * HOP_MS / 1000)       # 160 mẫu
N_FFT = 512                # số điểm FFT khi tính MFCC
N_MELS = 26                # số bộ lọc Mel

# Phân đoạn nguyên âm / khoảng lặng (Chapter 6 - Short-Time Energy)
MIN_SILENCE_MS = 300       # khoảng lặng ngắn hơn 300ms coi như vẫn là tiếng nói
MIN_SPEECH_MS = 60         # đoạn "tiếng nói" ngắn hơn 60ms là nhiễu xung (click)
SEG_THRESHOLD_RATIO = 0.35 # ngưỡng = noise + ratio * (peak - noise), thang dB

# ----------------------------------------------------------------------------
# Siêu tham số HMM cần khảo sát (theo đề bài)
# ----------------------------------------------------------------------------
N_MFCC_LIST = [13, 26, 39]     # 13: tĩnh, 26: +delta, 39: +delta+delta-delta
N_STATES_LIST = [3, 4, 5]
N_MIXES_LIST = [1, 2, 3]

COVARIANCE_TYPE = "diag"       # ma trận hiệp phương sai đường chéo (gợi ý của GV)
N_ITER = 100                   # số vòng lặp EM tối đa
TOL = 1.0                      # ngưỡng hội tụ của EM (độ tăng log-likelihood
                               # tổng < 1.0, tức ~0.001/khung)
N_FOLDS = 7                    # k-fold CV (chia theo người nói)
RANDOM_STATE = 42

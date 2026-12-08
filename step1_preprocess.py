"""
BƯỚC 1: Phân đoạn nguyên âm / khoảng lặng và trích xuất MFCC.

Đầu ra (thư mục outputs/):
  - step1_segmentation_<speaker>.png : sóng âm + STE + ngưỡng + biên nguyên âm
  - step1_mfcc_<speaker>.png         : ảnh MFCC 39 chiều của 5 nguyên âm
  - step1_segment_stats.csv          : độ dài đoạn nguyên âm tìm được mỗi file
Chạy:  python step1_preprocess.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from data_utils import load_test, load_train
from features import add_deltas, extract_dataset, load_wav, mfcc_static
from segmentation import segment_vowel


def plot_segmentation(samples, speaker):
    fig, axes = plt.subplots(2, 5, figsize=(20, 6))
    for col, s in enumerate(samples):
        y = load_wav(s.path)
        start, end, info = segment_vowel(y)
        t = np.arange(len(y)) / config.SR
        ax = axes[0, col]
        ax.plot(t, y, lw=0.5, color="tab:blue")
        ax.axvspan(start / config.SR, end / config.SR, color="orange", alpha=0.3,
                   label="nguyên âm")
        ax.set_title(f"/{s.label}/ - {speaker}")
        ax.set_xlabel("Thời gian (s)")
        if col == 0:
            ax.set_ylabel("Biên độ")
            ax.legend(loc="upper right")

        ax = axes[1, col]
        tf = np.arange(len(info["ste_db"])) * config.HOP_MS / 1000
        ax.plot(tf, info["ste_db"], color="tab:green", label="STE (dB)")
        ax.axhline(info["thr"], color="red", ls="--", label="ngưỡng")
        ax.fill_between(tf, info["ste_db"].min(), info["ste_db"].max(),
                        where=info["mask"], color="orange", alpha=0.3)
        ax.set_xlabel("Thời gian (s)")
        if col == 0:
            ax.set_ylabel("STE (dB)")
            ax.legend(loc="upper right")
    fig.suptitle("Phân đoạn nguyên âm / khoảng lặng bằng Short-Time Energy")
    fig.tight_layout()
    out = config.OUTPUT_DIR / f"step1_segmentation_{speaker}.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def plot_mfcc(samples, speaker):
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.5), sharey=True)
    for ax, s in zip(axes, samples):
        y = load_wav(s.path)
        a, b, _ = segment_vowel(y)
        f = add_deltas(mfcc_static(y[a:b]), 39)
        # chuẩn hoá từng chiều để dễ nhìn (chỉ cho hình vẽ)
        f = (f - f.mean(0)) / (f.std(0) + 1e-8)
        im = ax.imshow(f.T, aspect="auto", origin="lower", cmap="viridis")
        ax.axhline(12.5, color="w", lw=1)
        ax.axhline(25.5, color="w", lw=1)
        ax.set_title(f"/{s.label}/  ({f.shape[0]} khung)")
        ax.set_xlabel("Khung")
    axes[0].set_ylabel("Chiều MFCC (0-12 tĩnh | 13-25 Δ | 26-38 ΔΔ)")
    fig.colorbar(im, ax=axes, fraction=0.015)
    fig.suptitle(f"Chuỗi MFCC 39 chiều của 5 nguyên âm - {speaker}")
    out = config.OUTPUT_DIR / f"step1_mfcc_{speaker}.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    train, test = load_train(), load_test()

    # 1) Minh hoạ phân đoạn + MFCC cho 2 người nói (1 nam, 1 nữ)
    for spk in ("01MDA", "02FVA"):
        ss = [s for s in train if s.speaker == spk]
        print("Đã lưu:", plot_segmentation(ss, spk))
        print("Đã lưu:", plot_mfcc(ss, spk))

    # 2) Thống kê độ dài nguyên âm tìm được trên toàn bộ dữ liệu
    rows = []
    for split, ss in (("train", train), ("test", test)):
        for s in ss:
            y = load_wav(s.path)
            a, b, _ = segment_vowel(y)
            rows.append(dict(split=split, file=s.name, label=s.label,
                             total_s=len(y) / config.SR,
                             vowel_s=(b - a) / config.SR,
                             n_frames=1 + (b - a - config.FRAME_LEN) // config.HOP_LEN))
    df = pd.DataFrame(rows)
    df.to_csv(config.OUTPUT_DIR / "step1_segment_stats.csv", index=False)
    print("\nĐộ dài đoạn nguyên âm (giây):")
    print(df.groupby(["split", "label"])["vowel_s"].describe()[["mean", "min", "max"]].round(3))

    # 3) Trích và cache đặc trưng cho mọi N_MFCC (dùng ở các bước sau)
    for n in config.N_MFCC_LIST:
        tr = extract_dataset(train, n, "train")
        te = extract_dataset(test, n, "test")
        print(f"N_MFCC={n}: train {len(tr)} chuỗi, test {len(te)} chuỗi, "
              f"shape ví dụ {tr[0].shape}")


if __name__ == "__main__":
    main()

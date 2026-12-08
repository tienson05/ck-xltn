"""Vẽ năm đồ thị sử dụng trong báo cáo nhận dạng nguyên âm."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator

from .cau_hinh import FRAME, HOP, N_MFCC, SAMPLE_RATE, VOWELS


INK = "#20384a"
TEAL = "#007769"
ORANGE = "#b04a17"
SLATE = "#52728c"
PALETTE = [TEAL, "#bd4d19", "#396abb", "#8c488d", "#816615"]


def vn(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def save_plot(fig, path: Path) -> None:
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def plot_segmentation(example, path: Path) -> None:
    fig, (wave, energy) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True,
                                      layout="constrained")
    audio, seg = example.audio, example.segment
    fig.suptitle(f"Phân đoạn file kiểm thử · {example.file}", fontweight="bold")
    for ax in (wave, energy):
        ax.axvspan(seg.start / SAMPLE_RATE, seg.end / SAMPLE_RATE, color="#d1ece5")
        ax.axvspan(seg.stable_start / SAMPLE_RATE, seg.stable_end / SAMPLE_RATE,
                   color="#82cebc")
        ax.grid(axis="y", alpha=0.17)

    wave.plot(np.arange(len(audio)) / SAMPLE_RATE, audio, color=INK, lw=0.7)
    wave.set(ylabel="Biên độ", xlim=(0, len(audio) / SAMPLE_RATE))
    wave.legend(handles=[Patch(color="#d1ece5", label="Vùng nguyên âm"),
                         Patch(color="#82cebc", label="1/3 giữa để trích MFCC")],
                loc="upper right", framealpha=0.95, fontsize=9)
    frame_times = (np.arange(len(seg.frame_db)) * HOP + FRAME / 2) / SAMPLE_RATE
    energy.plot(frame_times, seg.frame_db, color=INK, lw=1.5)
    energy.axhline(seg.threshold_db, color=ORANGE, ls="--", lw=1.5,
                   label=f"Ngưỡng {vn(seg.threshold_db, 1)} dBFS")
    energy.set(xlabel="Thời gian (s)", ylabel="Mức RMS (dBFS)")
    energy.legend(loc="lower right", fontsize=9)
    save_plot(fig, path)


def plot_vectors(vectors, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    indices = np.arange(N_MFCC)
    for vowel, color, marker in zip(VOWELS, PALETTE, ("o", "s", "^", "D", "v")):
        ax.plot(indices, vectors[vowel], marker=marker, ms=5, lw=2,
                color=color, label=f"/{vowel}/")
    ax.axhline(0, color=INK, alpha=0.35, lw=0.8)
    ax.set(xticks=indices, xticklabels=[f"C{i}" for i in indices],
           xlabel="Hệ số MFCC", ylabel="Giá trị hệ số trung bình")
    ax.set_title("Năm vector MFCC trung bình của tập huấn luyện", loc="left")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(ncol=5, loc="lower right", title="Nguyên âm")
    save_plot(fig, path)


def plot_accuracy(correct, total: int, best_k: int, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 5), layout="constrained")
    ks = list(correct)
    pct = [100 * correct[k] / total for k in ks]
    bars = ax.bar(ks, pct, width=0.56, color=[TEAL if k == best_k else SLATE for k in ks])
    for k, bar, value in zip(ks, bars, pct):
        x = bar.get_x() + bar.get_width() / 2
        ax.text(x, value + 1.5, f"{vn(value)}%", ha="center", fontweight="bold")
        if value > 10:
            ax.text(x, value - 5, f"{correct[k]}/{total}", ha="center", color="white")
    ax.set(xticks=ks, ylim=(0, 110), yticks=range(0, 101, 20),
           xlabel="Số cụm trên mỗi nguyên âm (K)", ylabel="Độ chính xác (%)")
    ax.set_title("Độ chính xác nhận dạng theo số cụm", loc="left")
    ax.grid(axis="y", alpha=0.2)
    save_plot(fig, path)


def plot_clusters(frames: np.ndarray, centers: np.ndarray, path: Path) -> None:
    # Tìm cụm trong không gian 13 chiều. Chỉ lấy C1, C2 làm tọa độ để vẽ.
    distances_sq = np.sum((frames[:, None, :] - centers[None, :, :])**2, axis=2)
    memberships = np.argmin(distances_sq, axis=1)
    fig, ax = plt.subplots(figsize=(8.8, 5.4), layout="constrained")
    for i, center in enumerate(centers):
        group = frames[memberships == i]
        ax.scatter(group[:, 1], group[:, 2], color=PALETTE[i], alpha=0.57,
                   s=23, edgecolors="none", label=f"Cụm {i+1} ({len(group)} khung)")
        ax.scatter(center[1], center[2], marker="X", color=PALETTE[i],
                   s=185, edgecolors=INK, linewidths=1.3, zorder=3,
                   label="Tâm cụm" if i == 0 else None)
    fig.suptitle(f"Phân cụm {len(frames)} khung MFCC của nguyên âm /a/", fontweight="bold")
    ax.set_title(f"K = {len(centers)} · Phân cụm bằng 13 hệ số, hiển thị hai hệ số C1 và C2",
                 fontsize=10, fontweight="normal")
    ax.set(xlabel="Hệ số C1", ylabel="Hệ số C2")
    ax.grid(alpha=0.17)
    ax.legend(loc="best", fontsize=9)
    save_plot(fig, path)


def plot_confusion(matrix: np.ndarray, k: int, path: Path) -> None:
    fig, (ax, side) = plt.subplots(1, 2, figsize=(9.3, 5.6), sharey=True,
                                  gridspec_kw={"width_ratios": [3.5, 1.4]},
                                  layout="constrained")
    fig.suptitle(f"Ma trận nhầm lẫn · K = {k}", fontweight="bold")
    indices = np.arange(len(VOWELS))
    names = [f"/{v}/" for v in VOWELS]
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, matrix.max()), aspect="auto")
    ax.set(xticks=indices, xticklabels=names, yticks=indices, yticklabels=names,
           xlabel="Nhãn dự đoán", ylabel="Nhãn thật")
    off_diag = matrix.copy()
    np.fill_diagonal(off_diag, 0)
    for (i, j), count in np.ndenumerate(matrix):
        ax.text(j, i, str(count), ha="center", va="center", fontsize=14,
                color="white" if count > 0.55 * matrix.max() else INK)
        edge = None
        if i == j and count and count == matrix.diagonal().max():
            edge = TEAL
        elif i != j and count and count == off_diag.max():
            edge = ORANGE
        if edge:
            ax.add_patch(Rectangle((j - 0.47, i - 0.47), 0.94, 0.94,
                                   fill=False, edgecolor=edge, lw=3))

    errors = off_diag.sum(axis=1)
    colors = [ORANGE if n and n == errors.max() else SLATE for n in errors]
    side.barh(indices, errors, height=0.48, color=colors)
    for i, n in enumerate(errors):
        side.text(n + 0.06, i, str(n), va="center")
    side.set(xlim=(0, max(1, errors.max()) + 0.8), xlabel="Số file sai")
    side.set_title("Lỗi theo nhãn thật", fontsize=12)
    side.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    side.tick_params(axis="y", left=False)
    side.grid(axis="x", alpha=0.2)
    legend = [Patch(facecolor="none", edgecolor=TEAL, linewidth=2, label="Đúng nhiều nhất")]
    if off_diag.max():
        legend.append(Patch(facecolor="none", edgecolor=ORANGE, linewidth=2,
                            label="Cặp nhầm nhiều nhất"))
    fig.legend(handles=legend, loc="outside lower center", ncol=2, frameon=False)
    save_plot(fig, path)


def plot_results(out, example, vectors, evaluation, total, frames_a, centers_a):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "figure.titlesize": 16, "axes.titlesize": 15,
                         "axes.titleweight": "bold", "axes.titlepad": 12,
                         "text.color": INK, "axes.labelcolor": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.axisbelow": True})
    plot_segmentation(example, out / "01_phan_doan.png")
    plot_vectors(vectors, out / "02_vector_mfcc.png")
    plot_accuracy(evaluation.correct, total, evaluation.best_k, out / "03_do_chinh_xac.png")
    plot_confusion(evaluation.confusion, evaluation.best_k, out / "04_ma_tran_nham_lan.png")
    plot_clusters(frames_a, centers_a, out / "05_cum_kmeans.png")

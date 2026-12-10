"""Vẽ các đồ thị tín hiệu, đặc trưng MFCC và kết quả nhận dạng."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator

from .cau_hinh import FRAME, HOP, N_MFCC, SAMPLE_RATE, VOWELS


INK = "#20384a"
TEAL = "#007769"
ORANGE = "#b04a17"
SLATE = "#52728c"
HIGHLIGHT = "#ffd54a"
PALETTE = [TEAL, "#bd4d19", "#396abb", "#8c488d", "#816615"]


def vn(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def save_plot(fig, path: Path) -> None:
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def plot_segmentation(example, path: Path, *, dataset="kiểm thử") -> None:
    """Vẽ một bản ghi hoặc các nguyên âm của cùng một người nói."""
    recordings = example if isinstance(example, list) else [example]
    width = 10 if len(recordings) == 1 else 17.5
    fig, axes = plt.subplots(2, len(recordings), figsize=(width, 6.3),
                             sharex=True, squeeze=False, layout="constrained")
    fig.suptitle(f"Phân đoạn nguyên âm · Người nói {recordings[0].speaker} · Tập {dataset}",
                 fontweight="bold")
    end_time = max(len(recording.audio) for recording in recordings) / SAMPLE_RATE
    for column, recording in enumerate(recordings):
        wave, energy = axes[:, column]
        audio, seg = recording.audio, recording.segment
        for ax in (wave, energy):
            ax.axvspan(seg.start / SAMPLE_RATE, seg.end / SAMPLE_RATE, color="#d1ece5")
            ax.axvspan(seg.stable_start / SAMPLE_RATE, seg.stable_end / SAMPLE_RATE,
                       color="#82cebc")
            ax.set_xlim(0, end_time)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.grid(axis="y", alpha=0.17)

        wave.plot(np.arange(len(audio)) / SAMPLE_RATE, audio, color=INK, lw=0.7)
        wave.set_title(f"/{recording.vowel}/ · {recording.file}", fontsize=13)
        frame_times = (np.arange(len(seg.frame_db)) * HOP + FRAME / 2) / SAMPLE_RATE
        energy.plot(frame_times, seg.frame_db, color=INK, lw=1.5)
        energy.axhline(seg.threshold_db, color=ORANGE, ls="--", lw=1.5)
        energy.set_title(f"Ngưỡng {vn(seg.threshold_db, 1)} dBFS", fontsize=10,
                         fontweight="normal")
        energy.set_xlabel("Thời gian (s)")
    axes[0, 0].set_ylabel("Biên độ")
    axes[1, 0].set_ylabel("Mức RMS (dBFS)")
    fig.legend(handles=[Patch(color="#d1ece5", label="Vùng nguyên âm"),
                        Patch(color="#82cebc", label="1/3 giữa để trích MFCC"),
                        Line2D([], [], color=ORANGE, ls="--", label="Ngưỡng thích nghi")],
               loc="outside lower center", ncol=3, frameon=False)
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


def plot_vowel_projection(train, test, centers, predictions, path: Path) -> None:
    """Mỗi điểm là MFCC trung bình của một file. Chỉ lấy C1, C2 để vẽ."""
    errors = [i for i, (r, guess) in enumerate(zip(test, predictions, strict=True))
              if r.vowel != guess]
    note_rows = (len(errors) + 2) // 3
    fig = plt.figure(figsize=(12.8, 6.7 + 0.22 * note_rows), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 0.065 + 0.06 * note_rows])
    left = fig.add_subplot(grid[0, 0])
    right = fig.add_subplot(grid[0, 1], sharex=left, sharey=left)
    axes = (left, right)
    key = fig.add_subplot(grid[1, :])
    key.set_axis_off()
    fig.suptitle("Năm nguyên âm trên mặt phẳng MFCC C1–C2", fontweight="bold", fontsize=18)
    handles = []
    for panel, (ax, recordings) in enumerate(zip(axes, (train, test))):
        xy = np.array([r.mfcc.mean(axis=0)[1:3] for r in recordings])
        labels = np.array([r.vowel for r in recordings])
        for j, (vowel, color, marker) in enumerate(zip(VOWELS, PALETTE, ("o", "s", "^", "D", "v"))):
            points = xy[labels == vowel]
            group = ax.scatter(points[:, 0], points[:, 1], s=46, marker=marker, color=color,
                               edgecolor="white", linewidth=0.55, alpha=0.84, label=f"/{vowel}/")
            if panel == 0:
                handles.append(group)
                ax.scatter(centers[j, :, 1], centers[j, :, 2], marker="X", s=136,
                           color=color, edgecolor=INK, linewidth=1.15, zorder=3)
        if panel == 1:
            ax.scatter(xy[errors, 0], xy[errors, 1], s=165, facecolors="none",
                       edgecolors=INK, linewidths=1.65, zorder=4)
            for number, i in enumerate(errors, 1):
                ax.annotate(str(number), xy[i], xytext=(8, 7), textcoords="offset points",
                            fontsize=9, fontweight="bold", color="white", zorder=5,
                            bbox=dict(boxstyle="round,pad=0.17", fc=INK, ec="none"))
        ax.set_xlabel("Hệ số C1")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.16)
    axes[0].set_ylabel("Hệ số C2")
    axes[0].set_title(f"Huấn luyện · {len(train)} file và {centers.shape[0]*centers.shape[1]} tâm",
                      fontsize=13)
    axes[1].set_title(f"Kiểm thử · {len(test)} file, {len(errors)} lỗi ở K = {centers.shape[1]}",
                      fontsize=13)
    handles.extend([
        Line2D([], [], ls="none", marker="X", ms=9, mfc="white", mec=INK, label="Tâm huấn luyện"),
        Line2D([], [], ls="none", marker="o", ms=10, mfc="none", mec=INK, label="File nhận sai"),
    ])
    key.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False,
               handletextpad=0.4, columnspacing=1.5, fontsize=10)
    notes = [f"{n}. {test[i].file}   /{test[i].vowel}/ → /{predictions[i]}/"
             for n, i in enumerate(errors, 1)]
    if notes:
        key.text(0.5, 0.03, "\n".join("       ".join(notes[i:i+3]) for i in range(0, len(notes), 3)),
                 ha="center", va="bottom", fontsize=10)
    save_plot(fig, path)


def plot_accuracy(correct, total: int, best_k: int, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.8, 5.8), layout="constrained")
    ks = list(correct)
    pct = [100 * correct[k] / total for k in ks]
    bars = ax.bar(ks, pct, width=0.56,
                  color=[HIGHLIGHT if k == best_k else SLATE for k in ks])
    for k, bar, value in zip(ks, bars, pct):
        x = bar.get_x() + bar.get_width() / 2
        ax.text(x, value + 2, f"{vn(value)}%\n{correct[k]}/{total} file đúng",
                 ha="center", va="bottom", fontweight="bold")
    ax.set(xticks=ks, ylim=(0, 115), yticks=range(0, 101, 20),
           xlabel="Số cụm trên mỗi nguyên âm (K)", ylabel="Độ chính xác (%)")
    ax.set_title("Độ chính xác nhận dạng theo số cụm", loc="left")
    fig.supxlabel(f"Cao nhất ở K = {best_k} · {vn(100 * correct[best_k] / total)}% · "
                  f"{correct[best_k]}/{total} file đúng", fontsize=13, fontweight="bold")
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
    total = int(matrix.sum())
    correct = int(matrix.trace())
    summary = (f"Độ chính xác {vn(100 * correct / total)}% · {correct}/{total} file đúng"
               if total else "Chưa có dữ liệu kiểm thử")
    fig.suptitle(f"Ma trận nhầm lẫn · K = {k}\n{summary}", fontweight="bold")
    indices = np.arange(len(VOWELS))
    names = [f"/{v}/" for v in VOWELS]
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, matrix.max()), aspect="auto")
    ax.set(xticks=indices, xticklabels=names, yticks=indices, yticklabels=names,
           xlabel="Nhãn dự đoán", ylabel="Nhãn thật")
    off_diag = matrix.copy()
    np.fill_diagonal(off_diag, 0)
    for (i, j), count in np.ndenumerate(matrix):
        text_color = "white" if count > 0.55 * matrix.max() else INK
        if i == j and count and count == matrix.diagonal().max():
            ax.add_patch(Rectangle((j - 0.49, i - 0.49), 0.98, 0.98,
                                   facecolor=HIGHLIGHT, edgecolor="#946b00", lw=2))
            text_color = INK
        elif i != j and count and count == off_diag.max():
            ax.add_patch(Rectangle((j - 0.47, i - 0.47), 0.94, 0.94,
                                   fill=False, edgecolor=ORANGE, lw=3))
        ax.text(j, i, str(count), ha="center", va="center", fontsize=14,
                color=text_color, fontweight="bold" if i == j else "normal")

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
    legend = [Patch(facecolor=HIGHLIGHT, edgecolor="#946b00", linewidth=2,
                     label="Đúng nhiều nhất")]
    if off_diag.max():
        legend.append(Patch(facecolor="none", edgecolor=ORANGE, linewidth=2,
                            label="Cặp nhầm nhiều nhất"))
    fig.legend(handles=legend, loc="outside lower center", ncol=2, frameon=False)
    save_plot(fig, path)


def plot_vowel_accuracy(matrix: np.ndarray, k: int, path: Path) -> None:
    """Tỷ lệ nhận đúng trên số file có nhãn thật của từng nguyên âm."""
    totals = matrix.sum(axis=1)
    correct = matrix.diagonal()
    percentages = 100 * np.divide(correct, totals, out=np.zeros(len(VOWELS)),
                                  where=totals > 0)
    fig, ax = plt.subplots(figsize=(10, 5.8), layout="constrained")
    colors = [HIGHLIGHT if total and value == percentages.max() else SLATE
              for total, value in zip(totals, percentages)]
    bars = ax.bar(range(len(VOWELS)), percentages, color=colors, width=0.6)
    for bar, value, count, total in zip(bars, percentages, correct, totals):
        label = f"{vn(value)}%\n{count}/{total} file đúng" if total else "Chưa có dữ liệu"
        ax.text(bar.get_x() + bar.get_width() / 2, value + 2, label,
                 ha="center", va="bottom", fontweight="bold")
    ax.set(xticks=range(len(VOWELS)), xticklabels=[f"/{v}/" for v in VOWELS],
           ylim=(0, 118), yticks=range(0, 101, 20), xlabel="Nhãn nguyên âm thật",
           ylabel="Tỷ lệ nhận đúng (%)")
    ax.set_title(f"Độ chính xác theo từng nguyên âm · K = {k}", loc="left")
    ax.grid(axis="y", alpha=0.2)
    summary = (f"Tổng cộng · {vn(100 * correct.sum() / totals.sum())}% · "
               f"{correct.sum()}/{totals.sum()} file đúng"
               if totals.sum() else "Chưa có dữ liệu kiểm thử")
    fig.supxlabel(summary, fontsize=13, fontweight="bold")
    save_plot(fig, path)


def plot_results(out, example, vectors, evaluation, total, frames_a, centers_a,
                 *, segmentation_dataset="kiểm thử"):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "figure.titlesize": 16, "axes.titlesize": 15,
                         "axes.titleweight": "bold", "axes.titlepad": 12,
                         "text.color": INK, "axes.labelcolor": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.axisbelow": True})
    plot_segmentation(example, out / "01_phan_doan.png", dataset=segmentation_dataset)
    plot_vectors(vectors, out / "02_vector_mfcc.png")
    plot_accuracy(evaluation.correct, total, evaluation.best_k, out / "03_do_chinh_xac.png")
    plot_confusion(evaluation.confusion, evaluation.best_k, out / "04_ma_tran_nham_lan.png")
    plot_clusters(frames_a, centers_a, out / "05_cum_kmeans.png")
    plot_vowel_accuracy(evaluation.confusion, evaluation.best_k,
                         out / "06_do_chinh_xac_tung_nguyen_am.png")

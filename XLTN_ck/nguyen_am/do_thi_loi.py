"""Hình giải thích các khoảng cách mà bộ nhận dạng thực sự sử dụng."""

from io import BytesIO

from .do_thi import INK, ORANGE, TEAL, save_plot, vn
from .cau_hinh import N_MFCC, SAMPLE_RATE
from matplotlib import pyplot as plt
import numpy as np


def plot_error_distances(cases, k, path):
    fig, ax = plt.subplots(figsize=(9, max(3.7, 1.6 + 0.8 * len(cases))),
                           layout="constrained")
    ax.set_title(f"Khoảng cách ở các file nhận sai · K = {k}", loc="left")
    if cases:
        y = np.arange(len(cases))
        labels = []
        for i, case in enumerate(cases):
            m = case.match
            labels.append(f"{m.recording.file}   /{m.recording.vowel}/ → /{m.predicted}/")
            for idx, shift, color, label in [(case.true_idx, -0.17, TEAL, "Nhãn thật"),
                                            (case.predicted_idx, 0.17, ORANGE, "Nhãn dự đoán")]:
                d = m.distances[idx]
                ax.barh(i + shift, d, height=0.28, color=color, label=label if i == 0 else None)
                ax.annotate(vn(d), (d, i + shift), xytext=(4, 0), textcoords="offset points",
                            va="center", fontsize=10)
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.margins(x=0.16, y=0.08)
        ax.set_xlabel("Khoảng cách đến tâm gần nhất của mỗi nhãn")
        ax.grid(axis="x", alpha=0.15)
        fig.legend(loc="outside lower center", ncol=2, frameon=False)
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "Tất cả file kiểm thử được nhận dạng đúng.", ha="center")
    save_plot(fig, path)


def case_image(case):
    match = case.match
    item, seg = match.recording, match.recording.segment
    t, p = case.true_idx, case.predicted_idx
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 7.4), layout="constrained")
    wave, compare, coefficients, frames = axes.flat
    fig.suptitle(f"{item.file}   ·   Nhãn thật /{item.vowel}/   →   Dự đoán /{match.predicted}/",
                 fontsize=17, fontweight="bold")
    for ax in axes.flat:
        ax.grid(axis="y", alpha=0.15)
    wave.set_title("Đoạn âm thanh được đưa vào MFCC", loc="left", fontsize=13)
    wave.axvspan(seg.start / SAMPLE_RATE, seg.end / SAMPLE_RATE,
                 color="#deeee9", label="Vùng phát âm")
    wave.axvspan(seg.stable_start / SAMPLE_RATE, seg.stable_end / SAMPLE_RATE,
                 color="#85cbb9", label="1/3 giữa")
    wave.plot(np.arange(len(item.audio)) / SAMPLE_RATE, item.audio, color=INK, lw=0.65)
    wave.set(xlabel="Thời gian (s)", ylabel="Biên độ", xlim=(0, len(item.audio) / SAMPLE_RATE))
    wave.legend(fontsize=9, ncol=2, loc="upper right")

    compare.set_title("File sai và file đúng gần tâm nào hơn?", loc="left", fontsize=13)
    samples = [match] if case.peer is None else [match, case.peer]
    groups = np.arange(len(samples))
    for idx, shift, color, label in [(t, -0.17, TEAL, item.vowel),
                                     (p, 0.17, ORANGE, match.predicted)]:
        bars = compare.barh(groups + shift, [m.distances[idx] for m in samples],
                            height=0.29, color=color)
        compare.bar_label(bars, labels=[f"/{label}/  {vn(m.distances[idx])}" for m in samples],
                          padding=3, fontsize=9)
    names = [f"File sai\n{item.file}"]
    if case.peer:
        names.append(f"File đúng\n{case.peer.recording.file}")
    compare.set_yticks(groups, names, fontsize=9)
    compare.invert_yaxis()
    compare.margins(x=0.25, y=0.18)
    compare.grid(axis="y", visible=False)
    compare.set_xlabel("Khoảng cách Euclidean đến tâm gần nhất của nhãn")

    toward_pred = f"Gần /{match.predicted}/ hơn"
    toward_true = f"Gần /{item.vowel}/ hơn"
    coefficients.set_title("Hệ số nào nghiêng về mỗi nhãn?", loc="left", fontsize=13)
    indices = np.arange(N_MFCC)
    delta = case.coefficients
    coefficients.bar(indices, np.maximum(delta, 0), color=ORANGE, label=toward_pred)
    coefficients.bar(indices, np.minimum(delta, 0), color=TEAL, label=toward_true)
    coefficients.axhline(0, color=INK, lw=0.8)
    coefficients.set(xticks=indices, xticklabels=[f"C{i}" for i in indices],
                     ylabel="Chênh lệch khoảng cách bình phương")
    coefficients.tick_params(axis="x", labelsize=9)
    coefficients.legend(fontsize=9, ncol=2, loc="best")

    frames.set_title("Từng khung gần tâm nào hơn?", loc="left", fontsize=13)
    x = np.arange(1, len(case.frames) + 1)
    frames.axhline(0, color=INK, lw=0.8)
    frames.plot(x, case.frames, color=INK, lw=1.4)
    frames.scatter(x, case.frames, color=np.where(case.frames > 0, ORANGE, TEAL), zorder=3)
    frames.axhline(delta.sum(), color=ORANGE, ls="--")
    frames.set(xlabel="Thứ tự khung (nét đứt ứng với vector trung bình)",
               ylabel="Chênh lệch khoảng cách bình phương")
    frames.set_xticks(x[::max(1, (len(x) + 12) // 13)])

    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=145, facecolor="white")
    plt.close(fig)
    return buf.getvalue()

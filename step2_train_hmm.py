"""
BƯỚC 2: Huấn luyện 5 HMM (mỗi nguyên âm 1 HMM) bằng EM (Baum-Welch) và
trực quan hoá sự hội tụ của hàm mục tiêu log-likelihood qua các vòng lặp.

Đầu ra (outputs/):
  - step2_em_convergence_mfcc{N}_s{S}_m{M}.png : log-likelihood / khung theo
    vòng lặp EM cho 5 nguyên âm
  - step2_em_convergence_compare.png          : so sánh hội tụ giữa các cấu hình
  - step2_state_means_2d.png                  : các nguyên âm và tâm GMM của
    từng trạng thái HMM chiếu lên không gian 2D (LDA)
Chạy:  python step2_train_hmm.py [N_MFCC nStates nMixes]
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

import config
from data_utils import load_train
from features import extract_dataset
from hmm_model import train_vowel_models

COLORS = dict(a="tab:red", e="tab:orange", i="tab:green", o="tab:blue", u="tab:purple")


def train(n_mfcc, n_states, n_mix):
    train = load_train()
    feats = extract_dataset(train, n_mfcc, "train")
    labels = [s.label for s in train]
    models = train_vowel_models(feats, labels, n_states, n_mix)
    n_frames = {v: sum(len(f) for f, l in zip(feats, labels) if l == v)
                for v in config.VOWELS}
    return models, feats, labels, n_frames


def plot_convergence(models, n_frames, tag):
    fig, axes = plt.subplots(1, 5, figsize=(20, 3.8))
    for ax, v in zip(axes, config.VOWELS):
        h = np.array(models[v].monitor_.history)
        ax.plot(np.arange(1, len(h) + 1), h, "o-", ms=3, color=COLORS[v])
        ax.set_title(f"HMM /{v}/ - hội tụ sau {len(h)} vòng")
        ax.set_xlabel("Vòng lặp EM")
        ax.grid(alpha=0.3)
        print(f"  /{v}/: {len(h):3d} vòng, logL: {h[0]:.1f} -> {h[-1]:.1f}")
    axes[0].set_ylabel("Log-likelihood tập huấn luyện")
    fig.suptitle(f"Sự hội tụ của thuật toán EM (Baum-Welch) - {tag}")
    fig.tight_layout()
    out = config.OUTPUT_DIR / f"step2_em_convergence_{tag}.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def plot_compare(configs):
    fig, axes = plt.subplots(1, 5, figsize=(20, 3.8), sharey=False)
    for (n_mfcc, s, m) in configs:
        models, _, _, n_frames = train(n_mfcc, s, m)
        for ax, v in zip(axes, config.VOWELS):
            h = np.array(models[v].monitor_.history) / n_frames[v]
            ax.plot(np.arange(1, len(h) + 1), h, label=f"MFCC{n_mfcc}-S{s}-M{m}")
    for ax, v in zip(axes, config.VOWELS):
        ax.set_title(f"/{v}/")
        ax.set_xlabel("Vòng lặp EM")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Log-likelihood / khung")
    axes[-1].legend(fontsize=8)
    fig.suptitle("So sánh hội tụ EM giữa các cấu hình (chuẩn hoá theo số khung)")
    fig.tight_layout()
    out = config.OUTPUT_DIR / "step2_em_convergence_compare.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def plot_state_means_2d(models, feats, labels, tag):
    """Chiếu các khung MFCC và tâm Gauss của mỗi trạng thái lên 2D bằng LDA."""
    X = np.vstack(feats)
    y = np.concatenate([[l] * len(f) for f, l in zip(feats, labels)])
    lda = LinearDiscriminantAnalysis(n_components=2).fit(X, y)
    Z = lda.transform(X)

    fig, ax = plt.subplots(figsize=(8, 7))
    rng = np.random.default_rng(0)
    idx = rng.choice(len(Z), size=min(4000, len(Z)), replace=False)
    for v in config.VOWELS:
        sel = idx[y[idx] == v]
        ax.scatter(Z[sel, 0], Z[sel, 1], s=4, alpha=0.25, color=COLORS[v])
    for v in config.VOWELS:
        mod = models[v]
        mu = mod.means_.reshape(-1, X.shape[1])               # (S*M, D)
        zm = lda.transform(mu).reshape(mod.n_components, mod.n_mix, 2)
        w = mod.weights_
        centers = (zm * w[..., None]).sum(1)                   # tâm mỗi trạng thái
        ax.plot(centers[:, 0], centers[:, 1], "-", color=COLORS[v], lw=2)
        for s, c in enumerate(centers):
            ax.scatter(*c, s=160, color=COLORS[v], edgecolor="k", zorder=3)
            ax.annotate(str(s), c, ha="center", va="center", fontsize=8,
                        color="w", weight="bold", zorder=4)
        ax.scatter([], [], color=COLORS[v], label=f"/{v}/")
    ax.set_xlabel("LD1")
    ax.set_ylabel("LD2")
    ax.legend()
    ax.set_title(f"Khung MFCC (chấm nhỏ) và tâm các trạng thái HMM (số = chỉ số "
                 f"trạng thái)\n{tag}, chiếu 2D bằng LDA")
    fig.tight_layout()
    out = config.OUTPUT_DIR / "step2_state_means_2d.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def main():
    if len(sys.argv) == 4:
        n_mfcc, n_states, n_mix = map(int, sys.argv[1:])
    else:
        n_mfcc, n_states, n_mix = 39, 4, 3   # mô hình tối ưu (best_params.json)
    tag = f"mfcc{n_mfcc}_s{n_states}_m{n_mix}"

    print(f"Huấn luyện 5 HMM với N_MFCC={n_mfcc}, nStates={n_states}, nMixes={n_mix}")
    models, feats, labels, n_frames = train(n_mfcc, n_states, n_mix)
    print("Đã lưu:", plot_convergence(models, n_frames, tag))
    print("Đã lưu:", plot_state_means_2d(models, feats, labels, tag))

    print("\nSo sánh hội tụ giữa một số cấu hình ...")
    # cùng N_MFCC=39 để log-likelihood so sánh được với nhau
    print("Đã lưu:", plot_compare([(39, 3, 1), (39, 4, 2), (39, 5, 3)]))


if __name__ == "__main__":
    main()

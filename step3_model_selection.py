"""
BƯỚC 3: Lựa chọn mô hình bằng k-fold Cross-Validation trên TẬP HUẤN LUYỆN.

- Khảo sát 3 x 3 x 3 = 27 bộ siêu tham số {N_MFCC, nStates, nMixes}.
- Chia fold THEO NGƯỜI NÓI (GroupKFold): người nói ở fold validation không
  xuất hiện trong fold huấn luyện -> đánh giá đúng tính "không phụ thuộc người
  nói". Tập test KHÔNG được dùng ở bước này.
- Độ chính xác của mỗi bộ = (tổng số mẫu validation đúng) / (tổng số mẫu).

Đầu ra (outputs/):
  - step3_cv_results.csv      : bảng kết quả đầy đủ (mean, std theo fold)
  - step3_cv_table.md         : bảng dạng markdown để dán vào báo cáo
  - step3_cv_heatmap.png      : heatmap độ chính xác theo nStates x nMixes
                                cho từng N_MFCC
  - best_params.json          : bộ siêu tham số tốt nhất
Chạy:  python step3_model_selection.py
"""
import itertools
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold

import config
from data_utils import load_train
from features import extract_dataset
from hmm_model import predict_many, train_vowel_models


def run_fold(n_mfcc, n_states, n_mix, fold, tr_idx, va_idx, feats, labels):
    f_tr = [feats[i] for i in tr_idx]
    l_tr = [labels[i] for i in tr_idx]
    models = train_vowel_models(f_tr, l_tr, n_states, n_mix)
    pred = predict_many(models, [feats[i] for i in va_idx])
    n_correct = sum(p == labels[i] for p, i in zip(pred, va_idx))
    return dict(N_MFCC=n_mfcc, nStates=n_states, nMixes=n_mix, fold=fold,
                correct=n_correct, total=len(va_idx))


def main():
    train = load_train()
    labels = [s.label for s in train]
    groups = [s.speaker for s in train]
    feats_by_dim = {n: extract_dataset(train, n, "train") for n in config.N_MFCC_LIST}

    gkf = GroupKFold(n_splits=config.N_FOLDS)
    folds = list(gkf.split(np.zeros(len(train)), labels, groups))
    print(f"{config.N_FOLDS}-fold CV theo người nói, mỗi fold validation có "
          f"{[len(set(np.array(groups)[v])) for _, v in folds]} người")

    grid = list(itertools.product(config.N_MFCC_LIST, config.N_STATES_LIST,
                                  config.N_MIXES_LIST))
    tasks = [(n, s, m, k, tr, va) for (n, s, m) in grid
             for k, (tr, va) in enumerate(folds)]
    print(f"{len(grid)} bộ siêu tham số x {len(folds)} fold = {len(tasks)} lần huấn luyện")

    t0 = time.time()
    rows = Parallel(n_jobs=-1, verbose=5)(
        delayed(run_fold)(n, s, m, k, tr, va, feats_by_dim[n], labels)
        for (n, s, m, k, tr, va) in tasks)
    print(f"Xong sau {time.time() - t0:.0f}s")

    df = pd.DataFrame(rows)
    df["acc"] = 100 * df.correct / df.total
    res = (df.groupby(["N_MFCC", "nStates", "nMixes"])
             .agg(correct=("correct", "sum"), total=("total", "sum"),
                  fold_std=("acc", "std"))
             .reset_index())
    res["accuracy"] = 100 * res.correct / res.total
    res = res.sort_values(["accuracy", "N_MFCC", "nStates", "nMixes"],
                          ascending=[False, True, True, True]).reset_index(drop=True)
    res.to_csv(config.OUTPUT_DIR / "step3_cv_results.csv", index=False)
    df.to_csv(config.OUTPUT_DIR / "step3_cv_per_fold.csv", index=False)

    # Bảng markdown: hàng = (N_MFCC, nStates), cột = nMixes
    piv = res.pivot_table(index=["N_MFCC", "nStates"], columns="nMixes",
                          values="accuracy")
    piv.columns = [f"nMixes={c}" for c in piv.columns]
    (config.OUTPUT_DIR / "step3_cv_table.md").write_text(
        piv.round(2).to_markdown(), encoding="utf-8")
    print("\nĐộ chính xác CV (%):")
    print(piv.round(2))

    # Heatmap
    fig, axes = plt.subplots(1, len(config.N_MFCC_LIST), figsize=(15, 4.2))
    vmin, vmax = res.accuracy.min(), res.accuracy.max()
    for ax, n in zip(axes, config.N_MFCC_LIST):
        h = res[res.N_MFCC == n].pivot(index="nStates", columns="nMixes",
                                       values="accuracy")
        sns.heatmap(h, annot=True, fmt=".1f", cmap="YlGn", vmin=vmin, vmax=vmax,
                    ax=ax, cbar=ax is axes[-1])
        ax.set_title(f"N_MFCC = {n}")
    fig.suptitle(f"Độ chính xác {config.N_FOLDS}-fold CV (%) trên tập huấn luyện")
    fig.tight_layout()
    fig.savefig(config.OUTPUT_DIR / "step3_cv_heatmap.png", dpi=120)
    plt.close(fig)

    best = res.iloc[0]
    best_params = dict(N_MFCC=int(best.N_MFCC), nStates=int(best.nStates),
                       nMixes=int(best.nMixes), cv_accuracy=round(float(best.accuracy), 2))
    (config.OUTPUT_DIR / "best_params.json").write_text(json.dumps(best_params, indent=2))
    print("\nTop 5 bộ siêu tham số:")
    print(res.head().round(2).to_string(index=False))
    print("\nMô hình tối ưu:", best_params)


if __name__ == "__main__":
    main()

"""
BƯỚC 4: Huấn luyện lại (re-train) mô hình tối ưu trên TOÀN BỘ tập huấn luyện,
sau đó kiểm thử trên tập test.

Đầu ra (outputs/ và models/):
  - step4_test_predictions.csv : nhãn đúng, nhãn dự đoán, Đúng/Sai, điểm
                                 log-likelihood với 5 HMM của từng file test
  - step4_confusion_matrix.png : ma trận nhầm lẫn (highlight nguyên âm nhận
                                 dạng đúng nhiều nhất / bị nhầm nhiều nhất)
  - step4_confusion_matrix.csv
  - step4_summary.json         : độ chính xác tổng hợp và theo từng nguyên âm
  - models/best_hmm.pkl        : 5 HMM của mô hình tối ưu
Chạy:  python step4_final_test.py   (đọc outputs/best_params.json của bước 3)
"""
import json
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from sklearn.metrics import confusion_matrix

import config
from data_utils import load_test, load_train
from features import extract_dataset
from hmm_model import score_all, train_vowel_models


def load_best_params():
    p = config.OUTPUT_DIR / "best_params.json"
    if not p.exists():
        raise SystemExit("Chưa có best_params.json - hãy chạy step3_model_selection.py trước")
    return json.loads(p.read_text())


def plot_confusion(cm, acc, params):
    V = [f"/{v}/" for v in config.VOWELS]
    diag = np.diag(cm)
    errors = cm.sum(1) - diag                    # số lần mỗi nguyên âm bị nhận sai
    best_ids = np.flatnonzero(diag == diag.max())  # nhận dạng đúng nhiều nhất (có thể đồng hạng)
    worst_i = int(np.argmax(errors))             # bị nhận dạng sai nhiều nhất
    off = cm.copy()
    np.fill_diagonal(off, -1)
    conf_i, conf_j = np.unravel_index(np.argmax(off), off.shape)  # cặp nhầm nhiều nhất

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.imshow(cm, cmap="Blues")
    for i in range(len(V)):
        for j in range(len(V)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    best_names = ", ".join(V[i] for i in best_ids)
    for k, i in enumerate(best_ids):
        ax.add_patch(Rectangle((i - .5, i - .5), 1, 1, fill=False, ec="limegreen", lw=4,
                               label=f"Đúng nhiều nhất: {best_names} ({diag.max()} lần)"
                               if k == 0 else None))
    if errors[worst_i] > 0:
        ax.add_patch(Rectangle((-.5, worst_i - .5), len(V), 1, fill=False,
                               ec="red", lw=3, ls="--",
                               label=f"Bị nhận sai nhiều nhất: {V[worst_i]} "
                                     f"({errors[worst_i]} lần)"))
        if off[conf_i, conf_j] > 0:
            ax.add_patch(Rectangle((conf_j - .5, conf_i - .5), 1, 1, fill=False,
                                   ec="red", lw=4,
                                   label=f"Cặp nhầm nhiều nhất: {V[conf_i]} → {V[conf_j]}"))
    ax.set_xticks(range(len(V)), V)
    ax.set_yticks(range(len(V)), V)
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn đúng")
    ax.set_title(f"Ma trận nhầm lẫn trên tập test - độ chính xác {acc:.2f}%\n"
                 f"N_MFCC={params['N_MFCC']}, nStates={params['nStates']}, "
                 f"nMixes={params['nMixes']}")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=9)
    fig.tight_layout()
    out = config.OUTPUT_DIR / "step4_confusion_matrix.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out, best_names, V[worst_i]


def main():
    params = load_best_params()
    n_mfcc, n_states, n_mix = params["N_MFCC"], params["nStates"], params["nMixes"]
    print("Mô hình tối ưu (từ bước 3):", params)

    # 1) Re-train trên toàn bộ tập huấn luyện
    train, test = load_train(), load_test()
    f_tr = extract_dataset(train, n_mfcc, "train")
    models = train_vowel_models(f_tr, [s.label for s in train], n_states, n_mix)
    (config.MODEL_DIR / "best_hmm.pkl").write_bytes(
        pickle.dumps(dict(params=params, models=models)))
    print("Đã huấn luyện lại trên", len(train), "file và lưu models/best_hmm.pkl")

    # 2) Kiểm thử
    f_te = extract_dataset(test, n_mfcc, "test")
    rows = []
    for s, x in zip(test, f_te):
        sc = score_all(models, x)
        pred = max(sc, key=sc.get)
        rows.append(dict(file=s.name, speaker=s.speaker, true=s.label, pred=pred,
                         result="Đúng" if pred == s.label else "Sai",
                         **{f"logL_{v}": round(sc[v], 2) for v in config.VOWELS}))
    df = pd.DataFrame(rows)
    df.to_csv(config.OUTPUT_DIR / "step4_test_predictions.csv", index=False,
              encoding="utf-8-sig")

    acc = 100 * (df.true == df.pred).mean()
    cm = confusion_matrix(df.true, df.pred, labels=config.VOWELS)
    pd.DataFrame(cm, index=[f"/{v}/" for v in config.VOWELS],
                 columns=[f"/{v}/" for v in config.VOWELS]).to_csv(
        config.OUTPUT_DIR / "step4_confusion_matrix.csv", encoding="utf-8-sig")
    out, best_v, worst_v = plot_confusion(cm, acc, params)

    per_vowel = {v: round(float(100 * cm[i, i] / cm[i].sum()), 2)
                 for i, v in enumerate(config.VOWELS)}
    summary = dict(params=params, test_accuracy=round(float(acc), 2),
                   n_correct=int((df.true == df.pred).sum()), n_test=len(df),
                   per_vowel_accuracy=per_vowel,
                   most_correct=best_v, most_misrecognized=worst_v)
    (config.OUTPUT_DIR / "step4_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nKết quả từng file test:")
    print(df[["file", "true", "pred", "result"]].to_string(index=False))
    print("\nMa trận nhầm lẫn (hàng = nhãn đúng, cột = dự đoán):")
    print(pd.DataFrame(cm, index=config.VOWELS, columns=config.VOWELS))
    print(f"\nĐộ chính xác tổng hợp trên tập test: {acc:.2f}% "
          f"({summary['n_correct']}/{summary['n_test']})")
    print("Theo nguyên âm:", per_vowel)
    print("Đã lưu:", out)


if __name__ == "__main__":
    main()

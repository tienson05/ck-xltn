"""
BƯỚC 5: Trực quan hoá chuỗi trạng thái tối ưu (thuật toán Viterbi) mà mô hình
dùng để nhận dạng trên 5 mẫu ngẫu nhiên của tập kiểm thử.

Với mỗi mẫu, hình gồm 3 cột:
  (1) Dạng sóng đoạn nguyên âm, tô màu theo trạng thái HMM mà Viterbi gán cho
      từng khung (của HMM thắng cuộc).
  (2) Chuỗi trạng thái tối ưu q*_1..q*_T theo khung + ảnh MFCC phía sau.
  (3) log P(O | HMM_v) với cả 5 HMM -> HMM có giá trị lớn nhất là kết quả.

Đầu ra: outputs/step5_viterbi_5_samples.png, outputs/step5_viterbi_paths.csv
Chạy:  python step5_viterbi.py [seed]
"""
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from data_utils import load_test
from features import add_deltas, load_wav, mfcc_static
from segmentation import segment_vowel

STATE_COLORS = plt.cm.tab10.colors


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else config.RANDOM_STATE
    p = config.MODEL_DIR / "best_hmm.pkl"
    if not p.exists():
        raise SystemExit("Chưa có models/best_hmm.pkl - hãy chạy step4_final_test.py trước")
    saved = pickle.loads(p.read_bytes())
    models, params = saved["models"], saved["params"]
    n_mfcc = params["N_MFCC"]

    test = load_test()
    rng = np.random.default_rng(seed)
    picks = [test[i] for i in rng.choice(len(test), size=5, replace=False)]

    fig, axes = plt.subplots(5, 3, figsize=(18, 17),
                             gridspec_kw=dict(width_ratios=[2.2, 2.2, 1]))
    rows = []
    for r, s in enumerate(picks):
        y = load_wav(s.path)
        a, b, _ = segment_vowel(y)
        seg = y[a:b]
        x = add_deltas(mfcc_static(seg), n_mfcc)

        scores = {v: m.score(x) for v, m in models.items()}
        pred = max(scores, key=scores.get)
        logp, path = models[pred].decode(x, algorithm="viterbi")
        n_states = models[pred].n_components
        rows.append(dict(file=s.name, true=s.label, pred=pred,
                         viterbi_logprob=round(logp, 2),
                         state_path=" ".join(map(str, path))))

        # (1) dạng sóng tô màu theo trạng thái
        ax = axes[r, 0]
        t = np.arange(len(seg)) / config.SR
        ax.plot(t, seg, color="0.6", lw=0.4)
        for k, st in enumerate(path):
            t0 = k * config.HOP_LEN / config.SR
            ax.axvspan(t0, t0 + config.HOP_LEN / config.SR,
                       color=STATE_COLORS[st], alpha=0.35, lw=0)
        ok = "ĐÚNG" if pred == s.label else "SAI"
        ax.set_title(f"{s.name}: nhãn /{s.label}/ → dự đoán /{pred}/ ({ok})",
                     color="green" if ok == "ĐÚNG" else "red")
        ax.set_ylabel("Biên độ")
        if r == 4:
            ax.set_xlabel("Thời gian trong đoạn nguyên âm (s)")

        # (2) chuỗi trạng thái Viterbi trên nền MFCC
        ax = axes[r, 1]
        xs = (x - x.mean(0)) / (x.std(0) + 1e-8)
        ax.imshow(xs.T, aspect="auto", origin="lower", cmap="Greys", alpha=0.45,
                  extent=[-0.5, len(x) - 0.5, -0.5, n_states - 0.5])
        ax.step(np.arange(len(path)), path, where="mid", color="k", lw=2)
        ax.scatter(np.arange(len(path)), path, c=[STATE_COLORS[q] for q in path],
                   s=30, zorder=3, edgecolor="k", lw=0.4)
        ax.set_yticks(range(n_states))
        ax.set_ylabel("Trạng thái")
        ax.set_title(f"Chuỗi trạng thái Viterbi của HMM /{pred}/ "
                     f"(log P* = {logp:.1f})")
        if r == 4:
            ax.set_xlabel("Chỉ số khung (10 ms)")

        # (3) điểm log-likelihood với 5 HMM
        ax = axes[r, 2]
        vals = np.array([scores[v] for v in config.VOWELS])
        colors = ["tab:green" if v == pred else "tab:gray" for v in config.VOWELS]
        ax.barh([f"/{v}/" for v in config.VOWELS], vals - vals.min() + 1, color=colors)
        for k, v in enumerate(vals):
            ax.text(0.5, k, f"{v:.0f}", va="center", fontsize=9)
        ax.invert_yaxis()
        ax.set_title("log P(O | HMM) (dịch gốc)")
        ax.set_xticks([])

    handles = [plt.Rectangle((0, 0), 1, 1, color=STATE_COLORS[i], alpha=0.6)
               for i in range(params["nStates"])]
    fig.legend(handles, [f"Trạng thái {i}" for i in range(params["nStates"])],
               loc="upper center", ncol=params["nStates"], bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(f"Chuỗi trạng thái tối ưu (Viterbi) trên 5 mẫu test ngẫu nhiên - "
                 f"N_MFCC={n_mfcc}, nStates={params['nStates']}, nMixes={params['nMixes']}",
                 y=1.01, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    out = config.OUTPUT_DIR / "step5_viterbi_5_samples.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)

    df = pd.DataFrame(rows)
    df.to_csv(config.OUTPUT_DIR / "step5_viterbi_paths.csv", index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))
    print("Đã lưu:", out)


if __name__ == "__main__":
    main()

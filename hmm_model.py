"""
Mô hình GMM-HMM trái-phải (left-to-right) cho mỗi nguyên âm.

- Mỗi nguyên âm có 1 HMM riêng, huấn luyện chỉ trên dữ liệu của nguyên âm đó
  bằng thuật toán EM (Baum-Welch) của thư viện hmmlearn.
- Hàm mật độ output của mỗi trạng thái là GMM gồm nMixes thành phần Gauss với
  ma trận hiệp phương sai đường chéo (diag).
- Topology trái-phải: chỉ cho phép ở lại trạng thái hiện tại hoặc sang trạng
  thái kế tiếp; luôn bắt đầu ở trạng thái 0.
- Khởi tạo bằng phân đoạn đều (uniform segmentation, giống HTK): mỗi chuỗi
  quan sát được chia đều thành nStates đoạn; các khung thuộc đoạn thứ s dùng
  để khởi tạo GMM của trạng thái s (K-means với nMixes cụm).
- Nhận dạng: tính log P(O | HMM_v) với cả 5 HMM, chọn nguyên âm có giá trị
  lớn nhất.
"""
import warnings

import numpy as np
from hmmlearn.hmm import GMMHMM
from sklearn.cluster import KMeans

import config

warnings.filterwarnings("ignore", category=RuntimeWarning)


def left_to_right_params(n_states: int, p_stay: float = 0.6):
    startprob = np.zeros(n_states)
    startprob[0] = 1.0
    transmat = np.zeros((n_states, n_states))
    for i in range(n_states - 1):
        transmat[i, i] = p_stay
        transmat[i, i + 1] = 1 - p_stay
    transmat[-1, -1] = 1.0
    return startprob, transmat


class LeftRightGMMHMM(GMMHMM):
    """GMMHMM trái-phải, khởi tạo bằng phân đoạn đều."""

    def _init(self, X, lengths=None):
        super()._init(X, lengths)          # để hmmlearn tạo đủ các thuộc tính
        nc, nm, nf = self.n_components, self.n_mix, self.n_features

        self.startprob_, self.transmat_ = left_to_right_params(nc)

        # Phân đoạn đều từng chuỗi -> gom khung theo trạng thái
        if lengths is None:
            lengths = [len(X)]
        per_state = [[] for _ in range(nc)]
        pos = 0
        for L in lengths:
            seq = X[pos:pos + L]
            pos += L
            bounds = np.linspace(0, L, nc + 1).astype(int)
            for s in range(nc):
                per_state[s].append(seq[bounds[s]:max(bounds[s + 1], bounds[s] + 1)])

        var_floor = 1e-2 * np.var(X, axis=0) + self.min_covar
        means = np.zeros((nc, nm, nf))
        covars = np.zeros((nc, nm, nf))
        weights = np.zeros((nc, nm))
        for s in range(nc):
            Xs = np.vstack(per_state[s])
            if nm == 1 or len(Xs) < nm * 2:
                labels = np.zeros(len(Xs), dtype=int)
                centers = np.repeat(Xs.mean(0, keepdims=True), nm, axis=0)
            else:
                km = KMeans(n_clusters=nm, n_init=5, random_state=self.random_state)
                labels = km.fit_predict(Xs)
                centers = km.cluster_centers_
            for m in range(nm):
                Xm = Xs[labels == m] if np.any(labels == m) else Xs
                means[s, m] = centers[m]
                covars[s, m] = np.maximum(Xm.var(0), var_floor)
                weights[s, m] = max(len(Xm), 1)
            weights[s] /= weights[s].sum()
        self.means_, self.covars_, self.weights_ = means, covars, weights


def build_model(n_states: int, n_mix: int, n_iter: int = config.N_ITER,
                random_state: int = config.RANDOM_STATE) -> LeftRightGMMHMM:
    return LeftRightGMMHMM(
        n_components=n_states, n_mix=n_mix,
        covariance_type=config.COVARIANCE_TYPE,
        n_iter=n_iter, tol=config.TOL,
        params="stmcw", init_params="stmcw",
        random_state=random_state,
    )


def train_vowel_models(feats, labels, n_states: int, n_mix: int, **kw):
    """Huấn luyện 5 HMM (mỗi nguyên âm 1 mô hình).

    feats  : list các mảng (T_i, D)
    labels : list nhãn tương ứng
    Trả về dict {vowel: model}; log-likelihood qua từng vòng EM nằm ở
    model.monitor_.history.
    """
    models = {}
    for v in config.VOWELS:
        seqs = [f for f, l in zip(feats, labels) if l == v]
        X = np.vstack(seqs)
        lengths = [len(s) for s in seqs]
        m = build_model(n_states, n_mix, **kw)
        m.fit(X, lengths)
        models[v] = m
    return models


def score_all(models, x: np.ndarray) -> dict:
    """log P(O | HMM_v) của chuỗi x với từng nguyên âm."""
    return {v: m.score(x) for v, m in models.items()}


def predict(models, x: np.ndarray) -> str:
    scores = score_all(models, x)
    return max(scores, key=scores.get)


def predict_many(models, feats) -> list[str]:
    return [predict(models, x) for x in feats]

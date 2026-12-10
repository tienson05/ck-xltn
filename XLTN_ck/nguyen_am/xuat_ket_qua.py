"""Xuất bảng CSV, hình PNG và báo cáo Markdown."""

import csv
from pathlib import Path

import numpy as np

from .cau_hinh import N_MFCC, SAMPLE_RATE, SEGMENTATION_SPEAKER, VOWELS
from .danh_gia import Evaluation
from .do_thi import plot_results, plot_vowel_projection, vn


def write_csv(path: Path, header, rows) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def write_report(out, train, test, correct, best_k, matrix, example,
                 *, example_dataset="kiểm thử") -> None:
    total = len(test)
    seg = example.segment
    diag = matrix.diagonal()
    off_diag = matrix.copy()
    np.fill_diagonal(off_diag, 0)
    errors = off_diag.sum(axis=1)
    best_labels = ", ".join(f"/{v}/" for v, n in zip(VOWELS, diag) if n == diag.max())
    winners = ", ".join(str(k) for k in correct if correct[k] == correct[best_k])
    median_c2 = {v: np.median([r.mfcc[:, 2].mean() for r in train if r.vowel == v])
                 for v in ("a", "u")}

    lines = [
        "# Kết quả nhận dạng năm nguyên âm bằng MFCC",
        "",
        f"Tập huấn luyện gồm {len(train)} file của {len({r.speaker for r in train})} người. "
        f"Tập kiểm thử gồm {total} file của {len({r.speaker for r in test})} người khác.",
        "",
        "## Từ tín hiệu đến vector MFCC",
        "",
        f"Hình phân đoạn minh họa người nói `{example.speaker}` thuộc tập {example_dataset}. "
        "Cùng quy trình được áp dụng cho cả tập huấn luyện và tập kiểm thử.",
        "",
        f"Với file {example_dataset} `{example.file}`, vùng nguyên âm nằm từ "
        f"{vn(seg.start / SAMPLE_RATE, 3)} đến {vn(seg.end / SAMPLE_RATE, 3)} s. "
        f"Một phần ba giữa nằm từ {vn(seg.stable_start / SAMPLE_RATE, 3)} đến "
        f"{vn(seg.stable_end / SAMPLE_RATE, 3)} s và cho {len(example.mfcc)} khung MFCC.",
        "",
        "![Dạng sóng, năng lượng và vùng ổn định](hinh/01_phan_doan.png)",
        "",
        "| Nguyên âm | File huấn luyện | Vector khung đưa vào K-means |",
        "|---|---:|---:|",
    ]
    for vowel in VOWELS:
        samples = [r for r in train if r.vowel == vowel]
        lines.append(f"| /{vowel}/ | {len(samples)} | {sum(len(r.mfcc) for r in samples)} |")
    lines += [
        "",
        "Hình sau biểu diễn trung bình từng file rồi trung bình theo người nói. "
        "Khi phân cụm, mỗi khung trong cột cuối của bảng trên đóng góp một vector 13 chiều.",
        "",
        "![Năm vector MFCC trên cùng hệ trục](hinh/02_vector_mfcc.png)",
        "",
        f"Với K = {best_k}, màu mỗi điểm dưới đây là cụm của một khung /a/ trong tập "
        "huấn luyện. Dấu X là tâm cụm. Các điểm có thể chồng lên nhau khi chỉ nhìn C1 và C2.",
        "",
        "![Các khung và tâm cụm của nguyên âm a](hinh/05_cum_kmeans.png)",
        "",
        "## Năm nguyên âm có tách nhau trên hai hệ số MFCC?",
        "",
        f"Ô trái có {len(train)} vector file huấn luyện và {len(VOWELS)*best_k} tâm học từ các khung "
        f"ổn định. Ô phải có {total} vector file kiểm thử. Mỗi điểm nhỏ là một file, màu và ký hiệu "
        "chỉ nhãn thật. Hai ô dùng cùng tỷ lệ trục C1 và C2.",
        "",
        "![Phân bố năm nguyên âm theo C1 và C2 trên hai tập](hinh/07_nguyen_am_c1_c2.png)",
        "",
        f"Trong tập huấn luyện, trung vị C2 của /a/ là {vn(median_c2['a'], 1)} và của /u/ là "
        f"{vn(median_c2['u'], 1)}. Các điểm khác nhãn ở gần nhau có C1 và C2 tương tự. "
        "Vòng tròn đánh số chỉ lỗi của bộ nhận dạng khi so khớp đủ 13 hệ số.",
        "",
        "## Độ chính xác trên tập kiểm thử",
        "",
        "| N_MFCC | K | Số tâm | Đúng | Sai | Độ chính xác |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for k, n in correct.items():
        lines.append(f"| {N_MFCC} | {k} | {len(VOWELS)*k} | {n} | {total-n} | "
                     f"{vn(100*n/total)}% |")
    lines += [
        "",
        f"Giá trị K đạt mức cao nhất là **{winners}**, đúng **{correct[best_k]}/{total}** "
        f"file (**{vn(100*correct[best_k]/total)}%**). Ma trận bên dưới dùng K = {best_k}.",
        "",
        "![So sánh độ chính xác theo K](hinh/03_do_chinh_xac.png)",
        "",
        f"## Phân tích nhầm lẫn ở K = {best_k}",
        "",
        "Hàng là nhãn thật, cột là nhãn dự đoán. Đơn vị trong mỗi ô là số file.",
        "",
        "![Ma trận nhầm lẫn và số lỗi theo nguyên âm](hinh/04_ma_tran_nham_lan.png)",
        "",
        "Màu vàng đánh dấu các ô nhận đúng nhiều nhất. Hình dưới biểu diễn tỷ lệ nhận đúng "
        "trên số file có nhãn thật của từng nguyên âm, kèm số file đúng trên tổng số file.",
        "",
        "![Độ chính xác theo từng nguyên âm](hinh/06_do_chinh_xac_tung_nguyen_am.png)",
        "",
        f"- Nhận dạng đúng nhiều nhất gồm **{best_labels}**, đạt {diag.max()} file mỗi nguyên âm.",
    ]
    if off_diag.max():
        worst_labels = ", ".join(f"/{v}/" for v, n in zip(VOWELS, errors) if n == errors.max())
        pairs = ", ".join(f"/{VOWELS[i]}/ → /{VOWELS[j]}/"
                          for i, j in np.argwhere(off_diag == off_diag.max()))
        lines += [f"- Nguyên âm thật có nhiều lỗi nhất gồm **{worst_labels}**, "
                  f"sai {errors.max()} file mỗi nguyên âm.",
                  f"- Cặp nhầm nhiều nhất (thật → dự đoán) là **{pairs}**, "
                  f"{off_diag.max()} file mỗi cặp."]
    else:
        lines.append("- Tất cả các file kiểm thử đều được nhận dạng đúng.")
    lines += ["", "Đối chiếu từng dự đoán trong [bảng kết quả từng file](bang/du_doan.csv)."]
    (out / "bao_cao.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_results(out: Path, train, test, vectors, evaluation: Evaluation, frames_a, models):
    tables = out / "bang"
    figures = out / "hinh"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    header = ["file", "nhan_that"]
    for k in evaluation.correct:
        header.extend([f"du_doan_K{k}", f"ket_qua_K{k}"])
    rows = []
    for i, item in enumerate(test):
        row = [item.file, item.vowel]
        for k in evaluation.correct:
            label = evaluation.predictions[k][i]
            row.extend([label, "Đúng" if label == item.vowel else "Sai"])
        rows.append(row)
    write_csv(tables / "du_doan.csv", header, rows)
    write_csv(tables / "do_chinh_xac.csv",
              ["N_MFCC", "K", "so_tam", "dung", "sai", "tong_file", "do_chinh_xac_pct"],
              [(N_MFCC, k, len(VOWELS)*k, n, len(test)-n, len(test), f"{100*n/len(test):.2f}")
               for k, n in evaluation.correct.items()])
    write_csv(tables / "ma_tran_nham_lan.csv", ["nhan_that/du_doan", *VOWELS],
              [[v, *row] for v, row in zip(VOWELS, evaluation.confusion)])
    write_csv(tables / "vector_mfcc.csv", ["nguyen_am", *[f"C{i}" for i in range(N_MFCC)]],
              [[v, *vectors[v]] for v in VOWELS])

    segmentation_examples = [r for r in train if r.speaker == SEGMENTATION_SPEAKER]
    if not segmentation_examples:
        # Dữ liệu tùy chọn có thể dùng các mã người nói khác bộ mặc định.
        segmentation_examples = [r for r in train if r.speaker == train[0].speaker]
    segmentation_examples.sort(key=lambda r: VOWELS.index(r.vowel))
    example = segmentation_examples[0]
    best_centers = models[evaluation.best_k]
    centers_a = best_centers[VOWELS.index("a")]
    plot_results(figures, segmentation_examples, vectors, evaluation, len(test), frames_a,
                 centers_a, segmentation_dataset="huấn luyện")
    projection = figures / "07_nguyen_am_c1_c2.png"
    plot_vowel_projection(train, test, best_centers, evaluation.predictions[evaluation.best_k], projection)
    write_report(out, train, test, evaluation.correct, evaluation.best_k, evaluation.confusion,
                 example, example_dataset="huấn luyện")

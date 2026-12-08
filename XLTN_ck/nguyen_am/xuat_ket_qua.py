"""Xuất bảng CSV, hình PNG và báo cáo Markdown."""

import csv
from pathlib import Path

import numpy as np

from .cau_hinh import N_MFCC, SAMPLE_RATE, VOWELS
from .bao_cao_loi import write_error_report
from .danh_gia import Evaluation
from .do_thi import plot_results, vn
from .do_thi_loi import plot_error_distances
from .phan_tich_loi import analyze


def write_csv(path: Path, header, rows) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def write_report(out, train, test, correct, best_k, matrix, example) -> None:
    total = len(test)
    seg = example.segment
    diag = matrix.diagonal()
    off_diag = matrix.copy()
    np.fill_diagonal(off_diag, 0)
    errors = off_diag.sum(axis=1)
    best_labels = ", ".join(f"/{v}/" for v, n in zip(VOWELS, diag) if n == diag.max())
    winners = ", ".join(str(k) for k in correct if correct[k] == correct[best_k])

    lines = [
        "# Kết quả nhận dạng năm nguyên âm bằng MFCC",
        "",
        f"Tập huấn luyện gồm {len(train)} file của {len({r.speaker for r in train})} người. "
        f"Tập kiểm thử gồm {total} file của {len({r.speaker for r in test})} người khác.",
        "",
        "Để nghe file nhận sai, nghe một file cùng nguyên âm nhận đúng và xem hệ số MFCC "
        "nào ảnh hưởng đến quyết định, mở [báo cáo phân tích lỗi](phan_tich_loi.html).",
        "",
        "## Từ tín hiệu đến vector MFCC",
        "",
        f"Với file kiểm thử `{example.file}`, vùng nguyên âm nằm từ "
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
    lines += ["", "![Khoảng cách đến tâm của nhãn thật và nhãn dự đoán](hinh/06_khoang_cach_loi.png)",
              "", "So sánh từng nhãn trong [bảng khoảng cách](bang/khoang_cach.csv). "
              "Đối chiếu từng dự đoán trong [bảng kết quả từng file](bang/du_doan.csv)."]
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

    example = test[0]
    centers_a = models[evaluation.best_k][VOWELS.index("a")]
    plot_results(figures, example, vectors, evaluation, len(test), frames_a, centers_a)
    cases, distances = analyze(test, models, evaluation)
    write_csv(tables / "khoang_cach.csv",
              ["file", "K", "nhan_that", "du_doan", "ket_qua", *[f"d_{v}" for v in VOWELS]],
              distances)
    plot_error_distances(cases, evaluation.best_k, figures / "06_khoang_cach_loi.png")
    write_error_report(out, test, evaluation, cases, distances)
    write_report(out, train, test, evaluation.correct, evaluation.best_k, evaluation.confusion, example)

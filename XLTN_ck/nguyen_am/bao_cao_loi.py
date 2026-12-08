"""Báo cáo ngoại tuyến kèm WAV gốc, đồ thị và kết quả đối chiếu từng lỗi."""

from base64 import b64encode
from html import escape
from pathlib import Path
from string import Template

import numpy as np

from .cau_hinh import HOP, SAMPLE_RATE, VOWELS
from .do_thi import vn
from .do_thi_loi import case_image


def data_url(content, mime):
    return f"data:{mime};base64,{b64encode(content).decode('ascii')}"


def audio_player(match, title):
    if not match.recording.wav_bytes:
        return ""
    file = escape(match.recording.file)
    src = data_url(match.recording.wav_bytes, "audio/wav")
    return (f'<div><strong>{title}</strong> · {file}<br>'
            f'<audio controls preload="none" aria-label="{title} {file}" src="{src}"></audio></div>')


def k_table(test, evaluation, anchors):
    ks = list(evaluation.predictions)
    head = "".join(f"<th>K = {k}</th>" for k in ks)
    rows = []
    for i, item in enumerate(test):
        labels = [evaluation.predictions[k][i] for k in ks]
        if all(label == item.vowel for label in labels):
            continue
        file = escape(item.file)
        if item.file in anchors:
            file = f'<a href="#{anchors[item.file]}">{file}</a>'
        cells = []
        for label in labels:
            right = label == item.vowel
            style, verdict = ("right", "Đúng") if right else ("wrong", "Sai")
            cells.append(f'<td class="{style}">/{label}/ · {verdict}</td>')
        rows.append(f"<tr><th>{file}</th><td>/{item.vowel}/</td>{''.join(cells)}</tr>")
    if not rows:
        return "<p>Tất cả file đều đúng ở cả bốn cấu hình.</p>"
    return (f"<p>Bảng gồm {len(rows)} file sai ít nhất một lần. Mỗi ô ghi nhãn dự đoán. "
            f"{len(test) - len(rows)} file còn lại đúng ở cả bốn cấu hình.</p>"
            f'<div class="scroll"><table><thead><tr><th>File kiểm thử</th><th>Nhãn thật</th>'
            f"{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>")


def distance_table(distance_rows):
    head = "".join(f"<th>Đến /{v}/</th>" for v in VOWELS)
    body = []
    for _, k, true, predicted, verdict, *distances in distance_rows:
        cells = []
        for label, distance in zip(VOWELS, distances):
            value = vn(distance)
            cells.append(f"<td><b>{value}</b></td>" if label == predicted else f"<td>{value}</td>")
        style = "right" if predicted == true else "wrong"
        body.append(f'<tr><th>K = {k}</th>{"".join(cells)}'
                    f'<td class="{style}">/{predicted}/ · {verdict}</td></tr>')
    return (f'<div class="scroll"><table><caption>Cùng vector file, thay số tâm trong mỗi nhãn. '
            f'Giá trị nhỏ nhất mỗi hàng được in đậm.</caption><thead><tr><th>Cấu hình</th>{head}'
            f'<th>Dự đoán</th></tr></thead><tbody>{"".join(body)}</tbody></table></div>')


def case_section(case, anchor, number, distance_rows):
    m = case.match
    item, t, p = m.recording, case.true_idx, case.predicted_idx
    file = escape(item.file)
    true, pred = item.vowel, m.predicted
    dt, dp = m.distances[[t, p]]
    lead = (f"Trong năm nhãn, <b>/{pred}/ có tâm gần nhất ({vn(dp)})</b>. "
            f"Tâm gần nhất của /{true}/ cách file {vn(dt)}. "
            f"Chênh lệch giữa hai khoảng cách là <b>{vn(dt-dp)}</b>.")
    audio = audio_player(m, "File nhận sai")
    peer_note = ""
    if case.peer is not None:
        peer = case.peer
        audio += audio_player(peer, "File đối chứng nhận đúng")
        peer_note = (f"<p>Với {escape(peer.recording.file)}, tâm /{true}/ cách {vn(peer.distances[t])} "
                     f"và tâm /{pred}/ cách {vn(peer.distances[p])}. File đối chứng là bản kiểm thử "
                     f"gần file sai nhất theo vector MFCC trung bình trong số các file /{true}/ nhận đúng.</p>")
    top = int(np.argmax(case.coefficients))
    opposing = int(np.argmin(case.coefficients))
    feature_note = (f"C{top} của file bằng {vn(m.vector[top])}. Cùng hệ số này ở tâm /{pred}/ "
                    f"bằng {vn(m.nearest_centers[p, top])} và ở tâm /{true}/ bằng "
                    f"{vn(m.nearest_centers[t, top])}.")
    if case.coefficients[top] > 0:
        feature_note += f" C{top} nghiêng về /{pred}/ mạnh nhất."
    if case.peer is not None:
        feature_note += f" File đối chứng cùng nhãn thật có C{top} bằng {vn(case.peer.vector[top])}."
    if case.coefficients[opposing] < 0:
        feature_note += f" C{opposing} nghiêng về /{true}/ mạnh nhất."
    feature_note += (f" Tổng trên 13 hệ số bằng {vn(case.coefficients.sum())} "
                     f"(khoảng cách bình phương tới /{true}/ trừ khoảng cách bình phương tới /{pred}/).")
    shifts = [f"/{label}/" if label is not None else "không đủ đoạn hợp lệ" for label in case.shifted]
    ms = round(1000 * HOP / SAMPLE_RATE)
    shift_note = (f"Dời cửa sổ trích MFCC sớm {ms} ms → <b>{shifts[0]}</b>. "
                  f"Vị trí gốc → <b>/{pred}/</b>. Dời muộn {ms} ms → <b>{shifts[1]}</b>. "
                  "Cả ba phép đo dùng cùng độ dài cửa sổ và cùng bộ tâm.")
    if case.shifted == (pred, pred):
        shift_note += " Cả hai lần dời đều lặp lại lỗi ban đầu."
    image = data_url(case_image(case), "image/png")
    frame_count = int(np.count_nonzero(case.frames > 0))
    return f"""
<section id="{anchor}" class="case">
  <h2>{file} · /{true}/ → /{pred}/</h2>
  <p class="lead">{lead}</p>
  <div class="audio">{audio}</div>{peer_note}
  <figure><img src="{image}" alt="Dạng sóng, khoảng cách, đóng góp của 13 hệ số và chênh lệch từng khung cho {file}">
  <figcaption><a class="download" href="{image}" download="loi_{number:02}_{true}_sang_{pred}.png">Lưu hình PNG để trình chiếu</a></figcaption></figure>
  <p><b>Đọc hai đồ thị dưới.</b> Hai tâm được cố định theo vector trung bình của file.
  Giá trị dương nghiêng về /{pred}/, giá trị âm nghiêng về /{true}/.
  Có {frame_count}/{len(case.frames)} khung gần tâm /{pred}/ hơn tâm /{true}/.
  Nhãn cuối cùng được tính từ vector trung bình của toàn bộ các khung.</p>
  <p>{feature_note}</p>
  {distance_table(distance_rows)}
  <p><b>Vị trí đoạn cắt có làm đổi nhãn?</b> {shift_note}</p>
  <a href="#so-sanh">Về bảng so sánh K</a>
</section>"""


def write_error_report(out: Path, test, evaluation, cases, distance_rows):
    best = evaluation.best_k
    anchors = {case.match.recording.file: f"file-{i}" for i, case in enumerate(cases, 1)}
    links = " ".join(f'<a href="#{anchor}">{escape(file)}</a>' for file, anchor in anchors.items())
    rows_by_file = {file: [] for file in anchors}
    for row in distance_rows:
        if row[0] in rows_by_file:
            rows_by_file[row[0]].append(row)
    sections = [case_section(case, anchors[case.match.recording.file], i,
                             rows_by_file[case.match.recording.file])
                for i, case in enumerate(cases, 1)]
    template = Template(Path(__file__).with_name("mau_phan_tich.html").read_text(encoding="utf-8"))
    page = template.substitute(k=best, correct=evaluation.correct[best], total=len(test),
                               mistakes=len(cases), links=links, table=k_table(test, evaluation, anchors),
                               sections="".join(sections))
    (out / "phan_tich_loi.html").write_text(page, encoding="utf-8")

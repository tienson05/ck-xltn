"""ReportLab figures for the evaluation outputs."""
from math import ceil, floor, log10

import numpy as np
from reportlab.graphics import renderSVG
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.graphics.widgets.markers import makeMarker
from reportlab.lib.colors import HexColor, white

INK = HexColor("#172e3b")
MUTED = HexColor("#425e6c")
GRID = HexColor("#d5e4e1")
CLASSES = [HexColor(color) for color in ("#00775e", "#2765b4", "#b44d18", "#8b459c", "#a77800")]


def canvas(title, subtitle, height=440):
    drawing = Drawing(850, height)
    drawing.add(Rect(0, 0, 850, height, fillColor=white, strokeColor=None))
    drawing.add(String(36, height - 35, title, fontName="Helvetica-Bold", fontSize=22, fillColor=INK))
    drawing.add(String(36, height - 58, subtitle, fontSize=13, fillColor=MUTED))
    return drawing


def tick_step(span):
    target = span / 5
    scale = 10 ** floor(log10(target))
    return next(step * scale for step in (1, 2, 5, 10) if step * scale >= target)


def put_plot(drawing, data, bounds, ranges, palette, x_format, y_format, markers=False):
    plot = LinePlot()
    plot.x, plot.y, plot.width, plot.height = bounds
    plot.data = [list(zip(map(float, x), map(float, y))) for x, y in data]
    plot.strokeColor = None
    for axis, (low, high), pattern in zip(
        (plot.xValueAxis, plot.yValueAxis), ranges, (x_format, y_format), strict=True
    ):
        axis.valueMin, axis.valueMax = low, high
        axis.valueStep = tick_step(high - low)
        axis.labelTextFormat = pattern
        axis.labels.fontSize = 11
        axis.labels.fillColor = MUTED
        axis.strokeColor = GRID
        axis.gridStrokeColor = GRID
        axis.visibleGrid = axis is plot.yValueAxis
    for index, color in enumerate(palette):
        line = plot.lines[index]
        line.strokeColor = color
        line.strokeWidth = 1.5
        if markers:
            line.strokeColor = None
            line.symbol = makeMarker("Circle")
            line.symbol.size = 7
            line.symbol.fillColor = color
            line.symbol.strokeColor = white
    drawing.add(plot)


def legend(drawing, vowels, y=18):
    for index, (vowel, color) in enumerate(zip(vowels, CLASSES, strict=True)):
        x = 280 + 63 * index
        drawing.add(Line(x, y + 4, x + 18, y + 4, strokeColor=color, strokeWidth=3))
        drawing.add(String(x + 23, y, f"/{vowel}/", fontSize=13, fillColor=INK))


def spectra(output, templates, rate, vowels, normalization):
    for size, values in templates.items():
        half = size // 2 + 1
        frequency = np.arange(half) * rate / size
        peaks = values[:, :half]
        drawing = canvas(
            f"Five mean vowel spectra | N_FFT = {size}",
            f"One-sided display, {normalization.upper()} per recording, amplitudes in arbitrary units",
        )
        maximum = float(peaks.max())
        step = tick_step(maximum)
        put_plot(drawing, [(frequency, row) for row in peaks], (76, 85, 720, 262),
                 ((0, rate / 2), (0, ceil(maximum / step) * step)),
                 CLASSES, "%.0f", "%.3f")
        drawing.add(String(436, 53, "Frequency (Hz)", textAnchor="middle", fontSize=13, fillColor=MUTED))
        legend(drawing, vowels)
        renderSVG.drawToFile(drawing, str(output / f"spectra_{size}.svg"))


def scatter(output, vectors, truth, size, rate, vowels):
    bins = np.rint(np.array([500, 1500]) * size / rate).astype(int)
    frequencies = bins * rate / size
    x, y = vectors[:, bins].T
    drawing = canvas(
        f"Test recordings in two FFT dimensions | N_FFT = {size}",
        "Dots are recordings. Axes show spectral magnitude in two fixed frequency bins.",
    )
    data = [(x[truth == index], y[truth == index]) for index in range(len(vowels))]
    ranges = tuple((0.0, max(float(series.max()) * 1.07, 1e-6)) for series in (x, y))
    put_plot(drawing, data, (76, 85, 720, 262), ranges, CLASSES, "%.3f", "%.3f", markers=True)
    drawing.add(String(76, 358, f"Bin {bins[1]} ({frequencies[1]:.1f} Hz)", fontSize=13, fillColor=MUTED))
    drawing.add(String(436, 53, f"Bin {bins[0]} ({frequencies[0]:.1f} Hz)",
                       textAnchor="middle", fontSize=13, fillColor=MUTED))
    legend(drawing, vowels)
    renderSVG.drawToFile(drawing, str(output / "test_features_2d.svg"))


def confusion(output, matrix, size, vowels):
    drawing = canvas(f"Confusion matrix | N_FFT = {size}",
                     "Rows: actual vowel. Columns: predicted vowel. Values: file counts.")
    cell = 56
    left, bottom = 235, 38
    for index, vowel in enumerate(vowels):
        drawing.add(String(left + cell * (index + 0.5), bottom + 5 * cell + 12, f"/{vowel}/",
                           textAnchor="middle", fontSize=15, fillColor=INK))
        drawing.add(String(left - 16, bottom + cell * (4.5 - index) - 6, f"/{vowel}/",
                           textAnchor="end", fontSize=15, fillColor=INK))
    error_counts = matrix.sum(axis=1) - matrix.diagonal()
    correct_max = matrix.diagonal().max()
    error_max = error_counts.max()
    for row in range(len(vowels)):
        for col in range(len(vowels)):
            count = int(matrix[row, col])
            x, y = left + col * cell, bottom + (4 - row) * cell
            dark = row == col and count == correct_max
            highlight = row != col and count > 0 and error_counts[row] == error_max
            color = (HexColor("#006b60") if dark else HexColor("#fff0d4") if highlight
                     else HexColor("#e0f3eb") if row == col else white)
            drawing.add(Rect(x, y, cell, cell, strokeColor=GRID, fillColor=color))
            drawing.add(String(x + cell / 2, y + cell / 2 - 7, str(count),
                               textAnchor="middle", fontSize=17, fillColor=white if dark else INK))
    drawing.add(String(544, 258, "Dark green: most correct", fontSize=13, fillColor=MUTED))
    drawing.add(String(544, 232, "Amber: errors of the most misclassified vowel",
                       fontSize=13, fillColor=MUTED))
    drawing.add(String(544, 184, f"Correct: {matrix.trace()} / {matrix.sum()}", fontSize=15, fillColor=INK))
    renderSVG.drawToFile(drawing, str(output / "confusion_matrix.svg"))


def segmentation(output, signal, region, rate, source):
    drawing = canvas("Vowel segmentation", f"{source} | waveform and short-time RMS", height=520)
    duration = len(signal) / rate
    lower, upper = 0.0, duration
    left, width = 76, 720
    y_levels = (295, 85)
    plot_height = 121
    for y in y_levels:
        for start, end, color in (
            (region.start, region.end, "#eaf1fb"),
            (region.stable_start, region.stable_end, "#d0eee4"),
        ):
            x = left + width * start / len(signal)
            span = width * (end - start) / len(signal)
            drawing.add(Rect(x, y, span, plot_height, strokeColor=None, fillColor=HexColor(color)))

    # Render extrema in each short block to preserve transients in the preview.
    blocks = np.array_split(signal, min(700, len(signal)))
    start_indices = np.r_[0, np.cumsum([len(block) for block in blocks[:-1]])]
    centers = (start_indices + np.array([len(block) for block in blocks]) / 2) / rate
    extrema = np.array([(block.min(), block.max()) for block in blocks]).ravel()
    magnitude = max(float(np.abs(extrema).max()), 0.01)
    put_plot(drawing, [(np.repeat(centers, 2), extrema)],
             (left, y_levels[0], width, plot_height),
             ((lower, upper), (-magnitude, magnitude)), [CLASSES[1]], "%.2f", "%.2f")
    rms_centers = (region.starts + rate * 0.0125) / rate
    put_plot(drawing, [(rms_centers, region.rms), ([lower, upper], [region.threshold] * 2)],
             (left, y_levels[1], width, plot_height),
             ((lower, upper), (0, float(region.rms.max()) * 1.10)),
             [CLASSES[0], CLASSES[2]], "%.2f", "%.2f")
    drawing.add(String(76, 427, "Waveform (relative amplitude)", fontSize=13, fillColor=MUTED))
    drawing.add(String(76, 218, "RMS (relative amplitude)", fontSize=13, fillColor=MUTED))
    drawing.add(String(436, 50, "Time (s)", textAnchor="middle", fontSize=13, fillColor=MUTED))
    drawing.add(String(76, 19, "Blue area: vowel     Green area: stable middle third     Orange line: RMS threshold",
                       fontSize=13, fillColor=MUTED))
    renderSVG.drawToFile(drawing, str(output))

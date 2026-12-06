import argparse
import csv
import hashlib
import random
import re
import struct
import wave
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from docx import Document


FILENAME_PATTERN = re.compile(r"([A-T])(\d{2})$")
LABEL_PATTERN = re.compile(r"VC(\d{3})", flags=re.IGNORECASE)
EXPECTED_SPEAKERS = set("ABCDEFGHIJKLMNOPQRST")
EXPECTED_WORD_NUMBERS = set(range(1, 53))


def load_labels(document_path):
    labels = {}
    issues = []
    for table in Document(document_path).tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            for index, cell in enumerate(cells):
                match = LABEL_PATTERN.fullmatch(cell)
                if match:
                    value = next(
                        (
                            text
                            for text in cells[index + 1:]
                            if text and not LABEL_PATTERN.fullmatch(text)
                        ),
                        None,
                    )
                    label_id = f"VC{int(match.group(1)):03d}"
                    if value is None:
                        issues.append(
                            {
                                "issue_type": "missing_label_text",
                                "file": str(document_path),
                                "details": f"TextLabels has no text for {label_id}",
                            }
                        )
                        continue
                    if label_id in labels:
                        issue_type = (
                            "conflicting_label_id"
                            if labels[label_id] != value
                            else "duplicate_label_id"
                        )
                        issues.append(
                            {
                                "issue_type": issue_type,
                                "file": str(document_path),
                                "details": f"{label_id} occurs more than once in TextLabels",
                            }
                        )
                        continue
                    labels[label_id] = value
                    if int(match.group(1)) not in EXPECTED_WORD_NUMBERS:
                        issues.append(
                            {
                                "issue_type": "unexpected_label_id",
                                "file": str(document_path),
                                "details": f"Label ID {label_id} is outside VC001-VC052",
                            }
                        )
                elif cell.upper().startswith("VC"):
                    issues.append(
                        {
                            "issue_type": "invalid_label_id",
                            "file": str(document_path),
                            "details": f"Unrecognized label code: {cell}",
                        }
                    )
    return dict(sorted(labels.items())), issues


def decode_pcm(raw, sample_width):
    if sample_width == 1:
        values = np.frombuffer(raw, dtype=np.uint8).astype(np.int16) - 128
    elif sample_width == 2:
        values = np.frombuffer(raw, dtype="<i2")
    elif sample_width == 3:
        bytes_view = np.frombuffer(raw, dtype=np.uint8)
        if bytes_view.size % 3:
            raise ValueError("PCM byte count is not aligned to 24-bit samples")
        triples = bytes_view.reshape(-1, 3).astype(np.int32)
        values = triples[:, 0] | (triples[:, 1] << 8) | (triples[:, 2] << 16)
        values = np.where(values & 0x800000, values - 0x1000000, values)
    elif sample_width == 4:
        values = np.frombuffer(raw, dtype="<i4")
    else:
        raise ValueError(f"Unsupported PCM sample width: {sample_width} bytes")
    return values


def inspect_wav(path):
    with wave.open(str(path), "rb") as audio:
        channels = audio.getnchannels()
        sample_width = audio.getsampwidth()
        sample_rate = audio.getframerate()
        frame_count = audio.getnframes()
        compression = audio.getcomptype()
        raw = audio.readframes(frame_count)

    if compression != "NONE":
        raise ValueError(f"Unsupported WAV compression: {compression}")
    values = decode_pcm(raw, sample_width)
    if channels < 1 or frame_count < 1 or sample_rate < 1:
        raise ValueError("WAV has invalid channel, frame, or sample-rate metadata")
    if values.size != frame_count * channels:
        raise ValueError(
            f"Expected {frame_count * channels} samples, found {values.size}"
        )

    max_value = float(1 << (sample_width * 8 - 1))
    normalized = values.astype(np.float64) / max_value
    duration = frame_count / sample_rate
    return {
        "sample_rate_hz": sample_rate,
        "channels": channels,
        "sample_width_bytes": sample_width,
        "frame_count": frame_count,
        "duration_seconds": duration,
        "peak_amplitude": float(np.max(np.abs(normalized))),
        "rms_amplitude": float(np.sqrt(np.mean(np.square(normalized)))),
        "full_scale_sample_count": int(
            np.count_nonzero(np.abs(values.astype(np.int64)) >= max_value)
        ),
        "samples": normalized.reshape(frame_count, channels),
    }


def scan_dataset(train_dir, labels, label_issues):
    root = Path(train_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Training directory does not exist: {root}")

    speaker_dirs = sorted(path for path in root.iterdir() if path.is_dir())
    wav_files = sorted(
        (path for path in root.rglob("*") if path.is_file() and path.suffix.lower() == ".wav"),
        key=lambda path: str(path).casefold(),
    )
    issues = list(label_issues)
    records = []
    duplicate_contents = defaultdict(list)
    seen_names = defaultdict(list)
    present_pairs = set()

    for path in wav_files:
        relative_path = path.relative_to(root)
        speaker = path.parent.name
        match = FILENAME_PATTERN.fullmatch(path.stem)
        if not match:
            issues.append(
                {
                    "issue_type": "invalid_filename",
                    "file": str(relative_path),
                    "details": "Expected a speaker letter followed by a word number, e.g. A01.wav",
                }
            )
            filename_speaker = ""
            word_number = None
            label_id = ""
        else:
            filename_speaker = match.group(1).upper()
            word_number = int(match.group(2))
            label_id = f"VC{word_number:03d}"
            present_pairs.add((speaker, word_number))
            if filename_speaker != speaker:
                issues.append(
                    {
                        "issue_type": "speaker_folder_mismatch",
                        "file": str(relative_path),
                        "details": f"Filename speaker {filename_speaker} does not match folder {speaker}",
                    }
                )
            if label_id not in labels:
                issues.append(
                    {
                        "issue_type": "missing_label",
                        "file": str(relative_path),
                        "details": f"No TextLabels entry for {label_id}",
                    }
                )

        seen_names[path.name.casefold()].append(str(relative_path))
        try:
            info = inspect_wav(path)
            content_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            duplicate_contents[content_hash].append(str(relative_path))
            if info["full_scale_sample_count"]:
                issues.append(
                    {
                        "issue_type": "full_scale_samples",
                        "file": str(relative_path),
                        "details": (
                            f"{info['full_scale_sample_count']} samples hit the PCM "
                            "full-scale rail; possible clipping"
                        ),
                    }
                )
            records.append(
                {
                    "file": str(relative_path),
                    "speaker_folder": speaker,
                    "speaker_from_filename": filename_speaker,
                    "word_number": word_number if word_number is not None else "",
                    "label_id": label_id,
                    "label": labels.get(label_id, ""),
                    "sample_rate_hz": info["sample_rate_hz"],
                    "channels": info["channels"],
                    "sample_width_bytes": info["sample_width_bytes"],
                    "frame_count": info["frame_count"],
                    "duration_seconds": info["duration_seconds"],
                    "peak_amplitude": info["peak_amplitude"],
                    "rms_amplitude": info["rms_amplitude"],
                    "full_scale_sample_count": info["full_scale_sample_count"],
                }
            )
        except (OSError, EOFError, struct.error, wave.Error, ValueError) as error:
            issues.append(
                {
                    "issue_type": "wav_read_error",
                    "file": str(relative_path),
                    "details": str(error),
                }
            )

    for name, paths in seen_names.items():
        if len(paths) > 1:
            issues.append(
                {
                    "issue_type": "duplicate_filename",
                    "file": "; ".join(paths),
                    "details": f"Filename {name} appears {len(paths)} times",
                }
            )
    for digest, paths in duplicate_contents.items():
        if len(paths) > 1:
            issues.append(
                {
                    "issue_type": "duplicate_content",
                    "file": "; ".join(paths),
                    "details": f"Identical file content SHA-256: {digest}",
                }
            )

    numbered_labels = {
        int(label_id[2:]) for label_id in labels if re.fullmatch(r"VC\d{3}", label_id)
    }
    for number in sorted(EXPECTED_WORD_NUMBERS - numbered_labels):
        issues.append(
            {
                "issue_type": "missing_label_id",
                "file": "",
                "details": f"Missing TextLabels entry VC{number:03d}",
            }
        )
    actual_speakers = {path.name for path in speaker_dirs}
    for speaker in sorted(EXPECTED_SPEAKERS - actual_speakers):
        issues.append(
            {
                "issue_type": "missing_speaker_directory",
                "file": speaker,
                "details": f"Expected speaker directory {speaker}",
            }
        )
    for speaker_dir in speaker_dirs:
        if speaker_dir.name not in EXPECTED_SPEAKERS:
            issues.append(
                {
                    "issue_type": "unexpected_speaker_directory",
                    "file": speaker_dir.name,
                    "details": "Speaker directory is outside A-T",
                }
            )
        for number in sorted(EXPECTED_WORD_NUMBERS):
            if (speaker_dir.name, number) not in present_pairs:
                issues.append(
                    {
                        "issue_type": "missing_recording",
                        "file": f"{speaker_dir.name}/{speaker_dir.name}{number:02d}.wav",
                        "details": f"Expected recording for speaker {speaker_dir.name}, word {number:03d}",
                    }
                )

    for path in sorted(
        (item for item in root.rglob("*") if item.is_file() and item.suffix.lower() != ".wav"),
        key=lambda item: str(item).casefold(),
    ):
        issues.append(
            {
                "issue_type": "non_wav_file",
                "file": str(path.relative_to(root)),
                "details": "Non-WAV file found inside a speaker data directory",
            }
        )

    return speaker_dirs, wav_files, records, issues


def write_csv(path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_examples(root, records, labels, output_dir, sample_count, seed):
    if sample_count <= 0 or not records:
        return []

    generator = random.Random(seed)
    selected = generator.sample(records, min(sample_count, len(records)))
    output_dir.mkdir(parents=True, exist_ok=True)
    created = []
    for record in selected:
        path = root / Path(record["file"])
        info = inspect_wav(path)
        samples = info["samples"]
        mono = samples.mean(axis=1)
        sample_rate = info["sample_rate_hz"]
        time_axis = np.arange(len(mono)) / sample_rate
        label = labels.get(record["label_id"], "unknown")

        figure, axes = plt.subplots(2, 1, figsize=(11, 6), constrained_layout=True)
        axes[0].plot(time_axis, mono, linewidth=0.6)
        axes[0].set(
            title=f"{path.name} — {record['label_id']} {label}",
            xlabel="Time (s)",
            ylabel="Amplitude (normalized)",
        )
        axes[0].grid(alpha=0.2)

        nfft = min(1024, max(64, 2 ** int(np.floor(np.log2(max(64, len(mono)))))))
        axes[1].specgram(
            mono,
            NFFT=nfft,
            Fs=sample_rate,
            noverlap=nfft * 3 // 4,
            cmap="magma",
            scale="dB",
        )
        axes[1].set(
            xlabel="Time (s)",
            ylabel="Frequency (Hz)",
            ylim=(0, sample_rate / 2),
        )
        figure_path = output_dir / f"{path.parent.name}_{path.stem}.png"
        figure.savefig(figure_path, dpi=150)
        plt.close(figure)
        created.append(figure_path)
    return created


def main():
    parser = argparse.ArgumentParser(
        description="Inspect training WAV files and TextLabels; does not train a recognizer."
    )
    parser.add_argument(
        "--train-dir",
        default="Dataset_Train/Dataset_NhanDangTuRoiRac/train",
        help="Directory containing speaker subdirectories",
    )
    parser.add_argument(
        "--labels",
        default="Dataset_Train/Dataset_NhanDangTuRoiRac/TextLabels.docx",
        help="TextLabels DOCX file",
    )
    parser.add_argument("--output-dir", default="outputs/reports/data_survey")
    parser.add_argument("--plot-samples", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.plot_samples < 0:
        parser.error("--plot-samples cannot be negative")

    labels, label_issues = load_labels(args.labels)
    speaker_dirs, wav_files, records, issues = scan_dataset(
        args.train_dir, labels, label_issues
    )
    root = Path(args.train_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    label_rows = [
        {"label_id": label_id, "label": label}
        for label_id, label in labels.items()
    ]
    write_csv(output_dir / "labels.csv", ("label_id", "label"), label_rows)

    wav_fields = (
        "file",
        "speaker_folder",
        "speaker_from_filename",
        "word_number",
        "label_id",
        "label",
        "sample_rate_hz",
        "channels",
        "sample_width_bytes",
        "frame_count",
        "duration_seconds",
        "peak_amplitude",
        "rms_amplitude",
        "full_scale_sample_count",
    )
    write_csv(output_dir / "wav_files.csv", wav_fields, records)

    records_by_speaker = defaultdict(list)
    for record in records:
        records_by_speaker[record["speaker_folder"]].append(record)
    speaker_rows = []
    for speaker_dir in speaker_dirs:
        speaker_records = records_by_speaker[speaker_dir.name]
        durations = [row["duration_seconds"] for row in speaker_records]
        rates = Counter(row["sample_rate_hz"] for row in speaker_records)
        channels = Counter(row["channels"] for row in speaker_records)
        speaker_rows.append(
            {
                "speaker": speaker_dir.name,
                "wav_count": sum(
                    1
                    for path in wav_files
                    if path.parent == speaker_dir and path.suffix.lower() == ".wav"
                ),
                "readable_wav_count": len(speaker_records),
                "sample_rates_hz": "; ".join(
                    f"{rate}:{count}" for rate, count in sorted(rates.items())
                ),
                "channel_counts": "; ".join(
                    f"{channel}:{count}" for channel, count in sorted(channels.items())
                ),
                "duration_min_seconds": min(durations) if durations else "",
                "duration_mean_seconds": float(np.mean(durations)) if durations else "",
                "duration_max_seconds": max(durations) if durations else "",
            }
        )
    speaker_fields = (
        "speaker",
        "wav_count",
        "readable_wav_count",
        "sample_rates_hz",
        "channel_counts",
        "duration_min_seconds",
        "duration_mean_seconds",
        "duration_max_seconds",
    )
    write_csv(output_dir / "speakers.csv", speaker_fields, speaker_rows)
    write_csv(
        output_dir / "issues.csv",
        ("issue_type", "file", "details"),
        issues,
    )

    plot_paths = plot_examples(
        root,
        records,
        labels,
        output_dir / "plots",
        args.plot_samples,
        args.seed,
    )
    durations = [row["duration_seconds"] for row in records]
    rates = Counter(row["sample_rate_hz"] for row in records)
    channels = Counter(row["channels"] for row in records)
    widths = Counter(row["sample_width_bytes"] for row in records)
    peaks = [row["peak_amplitude"] for row in records]
    rms_values = [row["rms_amplitude"] for row in records]
    full_scale_total = sum(row["full_scale_sample_count"] for row in records)
    full_scale_files = sum(row["full_scale_sample_count"] > 0 for row in records)
    counts = [row["wav_count"] for row in speaker_rows]
    invalid_mapping_issues = {
        "invalid_label_id",
        "missing_label_text",
        "duplicate_label_id",
        "conflicting_label_id",
        "unexpected_label_id",
        "missing_label_id",
        "missing_label",
        "invalid_filename",
        "speaker_folder_mismatch",
    }
    mapping_ok = (
        len(labels) == len(EXPECTED_WORD_NUMBERS)
        and all(
            record["label_id"] in labels
            and record["speaker_folder"] == record["speaker_from_filename"]
            for record in records
        )
        and not any(issue["issue_type"] in invalid_mapping_issues for issue in issues)
    )

    summary = [
        "DATASET SURVEY",
        "==============",
        f"Training directory: {root}",
        f"TextLabels file: {args.labels}",
        f"Speaker directories: {len(speaker_dirs)}",
        f"Speakers: {', '.join(path.name for path in speaker_dirs)}",
        f"TextLabels entries: {len(labels)}",
        f"Discovered WAV files: {len(wav_files)}",
        f"Readable WAV files: {len(records)}",
        f"WAV read errors: {sum(issue['issue_type'] == 'wav_read_error' for issue in issues)}",
        f"Filename/label mapping valid for readable files: {mapping_ok}",
        f"Expected recordings absent: {sum(issue['issue_type'] == 'missing_recording' for issue in issues)}",
        f"Duplicate filenames: {sum(issue['issue_type'] == 'duplicate_filename' for issue in issues)}",
        f"Duplicate file contents: {sum(issue['issue_type'] == 'duplicate_content' for issue in issues)}",
        f"Other issues: {sum(issue['issue_type'] not in {'wav_read_error', 'missing_recording', 'duplicate_filename', 'duplicate_content'} for issue in issues)}",
        f"Files per speaker (min/median/max): {min(counts) if counts else 0}/{float(np.median(counts)) if counts else 0:g}/{max(counts) if counts else 0}",
        f"Sample rates (Hz, count): {dict(sorted(rates.items()))}",
        f"Channel counts (count): {dict(sorted(channels.items()))}",
        f"Sample widths (bytes, count): {dict(sorted(widths.items()))}",
        f"Duration seconds (min/median/max): {min(durations):.4f}/{float(np.median(durations)):.4f}/{max(durations):.4f}" if durations else "Duration seconds: n/a",
        f"Normalized peak amplitude (min/median/max): {min(peaks):.6f}/{float(np.median(peaks)):.6f}/{max(peaks):.6f}" if peaks else "Normalized peak amplitude: n/a",
        f"Normalized RMS amplitude (min/median/max): {min(rms_values):.6f}/{float(np.median(rms_values)):.6f}/{max(rms_values):.6f}" if rms_values else "Normalized RMS amplitude: n/a",
        f"Potential clipping: {full_scale_total} full-scale samples in {full_scale_files} WAV file(s)",
        "Filename rule checked: <speaker-letter><word-number>.wav; trailing number N maps to VC{N:03d}.",
        f"Waveform/spectrogram examples: {len(plot_paths)}",
        "",
        "Detailed files: wav_files.csv, speakers.csv, labels.csv, issues.csv",
    ]
    with (output_dir / "summary.txt").open("w", encoding="utf-8") as output:
        output.write("\n".join(summary) + "\n")

    print("\n".join(summary))
    print(f"Reports and plots saved under: {output_dir}")


if __name__ == "__main__":
    main()

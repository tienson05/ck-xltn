"""Đọc WAV từ thư mục hoặc ZIP và chuẩn bị đặc trưng của mỗi bản ghi."""

import io
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import soundfile as sf

from .cau_hinh import SAMPLE_RATE, VOWELS
from .mfcc import extract_mfcc
from .phan_doan import Segment, segment_vowel


@dataclass
class Recording:
    file: str
    speaker: str
    vowel: str
    audio: np.ndarray
    segment: Segment
    mfcc: np.ndarray
    wav_bytes: bytes = b""


def wav_entries(source: Path):
    """Đọc trực tiếp từ ZIP hoặc thư mục, theo thứ tự cố định."""
    if source.is_dir():
        for path in sorted(source.rglob("*")):
            if path.is_file() and path.suffix.lower() == ".wav":
                yield path.relative_to(source).as_posix(), path.read_bytes()
    elif source.is_file() and source.suffix.lower() == ".zip":
        with ZipFile(source) as archive:
            for name in sorted(archive.namelist()):
                if name.lower().endswith(".wav") and "__MACOSX/" not in name:
                    yield name, archive.read(name)
    else:
        raise ValueError(f"Không tìm thấy thư mục hoặc ZIP dữ liệu: {source}")


def read_dataset(source: Path, *, keep_wav: bool = False) -> list[Recording]:
    recordings = []
    labels_by_speaker = {}
    for name, data in wav_entries(source):
        path = PurePosixPath(name)
        speaker, vowel = path.parent.name, path.stem.lower()
        if not speaker or vowel not in VOWELS:
            raise ValueError(f"Cần đường dẫn dạng <người nói>/<nguyên âm>.wav: {name}")
        labels = labels_by_speaker.setdefault(speaker, set())
        if vowel in labels:
            raise ValueError(f"Trùng bản ghi /{vowel}/ của người nói {speaker}.")
        labels.add(vowel)
        audio, sr = sf.read(io.BytesIO(data), dtype="float64")
        if sr != SAMPLE_RATE or audio.ndim != 1:
            raise ValueError(f"{name}: cần WAV mono {SAMPLE_RATE} Hz.")
        if not len(audio) or not np.isfinite(audio).all():
            raise ValueError(f"{name}: tín hiệu rỗng hoặc có mẫu không hữu hạn.")
        audio -= audio.mean()
        try:
            segment = segment_vowel(audio)
            frames = extract_mfcc(audio, segment)
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error
        recordings.append(Recording(f"{speaker}/{path.name}", speaker, vowel,
                                    audio, segment, frames, data if keep_wav else b""))
    if not recordings:
        raise ValueError(f"Không tìm thấy file WAV trong {source}")
    for speaker, labels in labels_by_speaker.items():
        missing = set(VOWELS) - labels
        if missing:
            raise ValueError(f"Người nói {speaker} thiếu các nguyên âm: {sorted(missing)}")
    return recordings

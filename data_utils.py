"""
Đọc danh sách file của tập huấn luyện / kiểm thử.

Cấu trúc dataset:
    NguyenAmHuanLuyen-16k/<mã người nói>/{a,e,i,o,u}.wav
    NguyenAmKiemThu-16k/<mã người nói>/{a,e,i,o,u}.wav
Nhãn nguyên âm lấy từ tên file, mã người nói lấy từ tên thư mục.
"""
from dataclasses import dataclass
from pathlib import Path

import config


@dataclass
class Sample:
    path: Path
    label: str      # 'a', 'e', 'i', 'o', 'u'
    speaker: str    # vd: '01MDA'

    @property
    def name(self) -> str:
        return f"{self.speaker}/{self.path.name}"


def list_samples(split_dir: Path) -> list[Sample]:
    samples = []
    for spk_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        for wav in sorted(spk_dir.glob("*.wav")):
            label = wav.stem.lower()
            if label in config.VOWELS:
                samples.append(Sample(wav, label, spk_dir.name))
    return samples


def load_train() -> list[Sample]:
    return list_samples(config.TRAIN_DIR)


def load_test() -> list[Sample]:
    return list_samples(config.TEST_DIR)


if __name__ == "__main__":
    tr, te = load_train(), load_test()
    print(f"Dataset: {config.DATA_DIR}")
    for name, s in (("Train", tr), ("Test", te)):
        spk = sorted({x.speaker for x in s})
        print(f"{name}: {len(spk)} người nói, {len(s)} file")
        for v in config.VOWELS:
            print(f"   /{v}/: {sum(x.label == v for x in s)} file")

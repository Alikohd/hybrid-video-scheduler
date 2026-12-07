"""Генерация тестового пакета видео: разные разрешения и длительности, случайный порядок.

    python -m tools.gen_videos --out samples
"""
import argparse
import random
import subprocess
from pathlib import Path

from hvs.video import synthetic_clip_cmd

# ширина, высота, битрейт в кбит/с
PROFILES = [(640, 360, 1500), (1280, 720, 4000), (1920, 1080, 8000)]
DURATIONS_S = [5, 10, 15, 20]
FPS = 25


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("samples"))
    parser.add_argument("--copies", type=int, default=2, help="повторов каждой комбинации")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    combos = [(p, d) for p in PROFILES for d in DURATIONS_S] * args.copies
    random.Random(args.seed).shuffle(combos)
    args.out.mkdir(parents=True, exist_ok=True)
    width = len(str(len(combos)))
    for i, ((w, h, kbps), dur) in enumerate(combos, 1):
        path = args.out / f"{i:0{width}d}_{h}p_{dur}s.mp4"
        if not path.exists():
            subprocess.run(synthetic_clip_cmd(path, w, h, FPS, dur, kbps), check=True)
        print(f"{path.name:22} {path.stat().st_size / 1e6:6.1f} МБ")


if __name__ == "__main__":
    main()

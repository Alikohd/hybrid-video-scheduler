import json
import subprocess
import zipfile
from pathlib import Path

from . import video
from .operations import DETECT, FRAMES, TRANSCODE


def split(src: Path, out_dir: Path, stem: str, segment_s: float) -> list[tuple[Path, video.VideoMeta, float]]:
    # возвращает сегменты по порядку с метаданными и смещением начала сегмента от начала видео
    pattern = out_dir / f"{stem}_seg_%03d{src.suffix}"
    subprocess.run(video.segment_cmd(src, pattern, segment_s), check=True, capture_output=True, text=True)
    parts, offset = [], 0.0
    for path in sorted(out_dir.glob(f"{stem}_seg_*{src.suffix}")):
        meta = video.probe(path)
        parts.append((path, meta, offset))
        offset += meta.duration_s
    return parts


def merge(operation: str, parts: list[tuple[Path, float]], dst: Path) -> None:
    # parts — результаты сегментов по порядку и смещения сегментов от начала видео
    if operation == TRANSCODE:
        listing = dst.with_suffix(".txt")
        listing.write_text("".join(f"file '{path}'\n" for path, _ in parts))
        try:
            subprocess.run(video.concat_cmd(listing, dst), check=True, capture_output=True, text=True)
        finally:
            listing.unlink(missing_ok=True)
    elif operation == FRAMES:
        with zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as out:
            number = 0
            for path, _ in parts:
                with zipfile.ZipFile(path) as z:
                    for name in sorted(z.namelist()):
                        number += 1
                        out.writestr(f"{number:05d}.jpg", z.read(name))
    elif operation == DETECT:
        frames, sample_fps = [], None
        for path, offset in parts:
            data = json.loads(path.read_text())
            sample_fps = data["sample_fps"]
            frames += [frame | {"t": round(frame["t"] + offset, 2)} for frame in data["frames"]]
        dst.write_text(json.dumps({"sample_fps": sample_fps, "frames": frames}, ensure_ascii=False))
    else:
        raise ValueError(f"операция {operation} не собирается из сегментов")

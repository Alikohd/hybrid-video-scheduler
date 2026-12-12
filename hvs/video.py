import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

X264_PRESET = "fast"
X264_CRF = "23"


class ProbeError(Exception):
    pass


@dataclass(frozen=True)
class VideoMeta:
    codec: str
    width: int
    height: int
    fps: float
    duration_s: float
    bitrate: int

    @property
    def work_mpx(self) -> float:
        return self.width * self.height * self.fps * self.duration_s / 1e6


def probe(path: Path) -> VideoMeta:
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,avg_frame_rate:format=duration,bit_rate",
        "-of", "json", str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise ProbeError(res.stderr.strip() or "ffprobe завершился с ошибкой")
    data = json.loads(res.stdout)
    if not data.get("streams"):
        raise ProbeError("в файле нет видеопотока")
    stream, fmt = data["streams"][0], data.get("format", {})
    try:
        return VideoMeta(
            codec=stream["codec_name"],
            width=int(stream["width"]),
            height=int(stream["height"]),
            fps=float(Fraction(stream["avg_frame_rate"])),
            duration_s=float(fmt["duration"]),
            bitrate=int(fmt.get("bit_rate", 0)),
        )
    except (KeyError, ValueError, ZeroDivisionError) as e:
        raise ProbeError(f"неполные метаданные: {e}") from e


def transcode_cmd(src: Path, dst: Path, height: int | None = None) -> list[str]:
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src)]
    if height:
        cmd += ["-vf", f"scale=-2:{height}"]
    cmd += ["-c:v", "libx264", "-preset", X264_PRESET, "-crf", X264_CRF,
            "-c:a", "aac", "-movflags", "+faststart", str(dst)]
    return cmd


def frames_cmd(src: Path, out_dir: Path, fps: float) -> list[str]:
    return ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
            "-vf", f"fps={fps}", "-q:v", "3", str(out_dir / "%05d.jpg")]


def segment_cmd(src: Path, pattern: Path, segment_s: float) -> list[str]:
    # видео режется по ключевым кадрам без перекодирования
    return ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src), "-map", "0", "-c", "copy",
            "-f", "segment", "-segment_time", str(segment_s), "-reset_timestamps", "1", str(pattern)]


def concat_cmd(list_file: Path, dst: Path) -> list[str]:
    return ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0",
            "-i", str(list_file), "-c", "copy", "-movflags", "+faststart", str(dst)]


def synthetic_clip_cmd(dst: Path, width: int, height: int, fps: int,
                       duration_s: float, bitrate_kbps: int, gop: int | None = None) -> list[str]:
    return [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"testsrc2=size={width}x{height}:rate={fps}",
        "-vf", "noise=alls=12:allf=t", "-t", str(duration_s),
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-b:v", f"{bitrate_kbps}k", "-maxrate", f"{bitrate_kbps}k", "-bufsize", f"{2 * bitrate_kbps}k",
        *(["-g", str(gop)] if gop else []), str(dst),
    ]

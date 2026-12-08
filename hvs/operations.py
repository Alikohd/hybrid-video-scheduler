from dataclasses import dataclass

from .video import VideoMeta

TRANSCODE, FRAMES, DETECT = "transcode_h264", "extract_frames", "detect_objects"


@dataclass(frozen=True)
class Operation:
    name: str
    output_ratio: float  # размер результата относительно исходного файла
    suffix: str
    media_type: str
    default_fps: float | None = None  # частота выбираемых кадров
    per_frame: bool = False  # объём работы — число обрабатываемых кадров, а не мегапиксели

    @property
    def unit(self) -> str:
        return "кадр" if self.per_frame else "Мпикс"

    def work(self, meta: VideoMeta, params: dict) -> float:
        if self.per_frame:
            return meta.duration_s * params.get("fps", self.default_fps)
        return meta.work_mpx


OPERATIONS = {op.name: op for op in (
    # перекодирование и извлечение кадров требуют декодирования каждого кадра,
    # поэтому их объём работы пропорционален числу пикселей видео
    Operation(TRANSCODE, output_ratio=1.2, suffix=".mp4", media_type="video/mp4"),
    Operation(FRAMES, output_ratio=0.18, suffix=".zip", media_type="application/zip", default_fps=1),
    # детекция обрабатывает выбранные кадры, приведённые к размеру входа модели
    Operation(DETECT, output_ratio=0.0, suffix=".json", media_type="application/json",
              default_fps=5, per_frame=True),
)}

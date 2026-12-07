import subprocess
from pathlib import Path

import numpy as np
import onnxruntime as ort

# классы COCO, которые попадают в результат: люди и транспорт
CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
STRIDES = (8, 16, 32)
PAD_VALUE = 114


class Detector:
    def __init__(self, model_path: Path, threads: int = 1):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name, self.size = inp.name, inp.shape[2]
        grids, strides = [], []
        for s in STRIDES:
            n = self.size // s
            ys, xs = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
            grids.append(np.stack((xs, ys), axis=-1).reshape(-1, 2))
            strides.append(np.full((n * n, 1), s))
        self.grids, self.strides = np.concatenate(grids), np.concatenate(strides)
        # первый запуск сети заметно медленнее последующих, он не должен попадать в калибровку
        self.detect(np.full((self.size, self.size, 3), PAD_VALUE, np.uint8), 1.0)

    def frames(self, path: Path, sample_fps: float):
        # ffmpeg выбирает кадры с заданной частотой и вписывает их в квадрат входа модели,
        # как это делает предобработка YOLOX: масштаб с сохранением пропорций, поле справа и снизу
        s = self.size
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path),
               "-vf", f"fps={sample_fps},scale={s}:{s}:force_original_aspect_ratio=decrease,"
                      f"pad={s}:{s}:0:0:color=0x{PAD_VALUE:02x}{PAD_VALUE:02x}{PAD_VALUE:02x}",
               "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
        frame_bytes = s * s * 3
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
            while len(chunk := proc.stdout.read(frame_bytes)) == frame_bytes:
                yield np.frombuffer(chunk, np.uint8).reshape(s, s, 3)
            err = proc.stderr.read().decode(errors="replace").strip()
        if proc.returncode:
            raise RuntimeError(f"ffmpeg: {err[-300:]}")

    def detect(self, frame: np.ndarray, ratio: float, score_thr: float = 0.4,
               iou_thr: float = 0.45) -> list[dict]:
        x = np.ascontiguousarray(frame.transpose(2, 0, 1)[None], dtype=np.float32)
        out = self.session.run(None, {self.input_name: x})[0][0]
        xy = (out[:, :2] + self.grids) * self.strides
        wh = np.exp(out[:, 2:4]) * self.strides
        scores = out[:, 4:5] * out[:, 5:]
        cls = scores.argmax(1)
        score = scores[np.arange(len(cls)), cls]
        keep = (score > score_thr) & np.isin(cls, list(CLASSES))
        boxes = (np.concatenate((xy - wh / 2, xy + wh / 2), axis=1) / ratio)[keep]
        cls, score = cls[keep], score[keep]
        # NMS отдельно по каждому классу: рамки разных классов разносятся сдвигом
        chosen = nms(boxes + cls[:, None] * 10_000, score, iou_thr)
        return [{"class": CLASSES[int(cls[i])], "score": round(float(score[i]), 3),
                 "box": [round(float(v), 1) for v in boxes[i]]} for i in chosen]

    def run(self, path: Path, width: int, height: int, sample_fps: float) -> dict:
        ratio = min(self.size / width, self.size / height)
        result = [{"t": round(i / sample_fps, 2), "objects": self.detect(frame, ratio)}
                  for i, frame in enumerate(self.frames(path, sample_fps))]
        return {"sample_fps": sample_fps, "frames": result}


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i, rest = order[0], order[1:]
        keep.append(int(i))
        w = np.clip(np.minimum(boxes[i, 2], boxes[rest, 2]) - np.maximum(boxes[i, 0], boxes[rest, 0]), 0, None)
        h = np.clip(np.minimum(boxes[i, 3], boxes[rest, 3]) - np.maximum(boxes[i, 1], boxes[rest, 1]), 0, None)
        inter = w * h
        order = rest[inter / (area[i] + area[rest] - inter) <= iou_thr]
    return keep

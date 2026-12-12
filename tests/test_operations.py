import zipfile

import numpy as np
import pytest

from hvs import worker
from hvs.detect import nms
from hvs.operations import DETECT, FRAMES, OPERATIONS, TRANSCODE
from hvs.video import VideoMeta

META_1080P = VideoMeta(codec="h264", width=1920, height=1080, fps=25, duration_s=20, bitrate=8_000_000)


def test_work_is_measured_in_operation_units():
    assert OPERATIONS[TRANSCODE].work(META_1080P, {}) == pytest.approx(1036.8)
    assert OPERATIONS[FRAMES].work(META_1080P, {"fps": 1}) == pytest.approx(1036.8)
    assert OPERATIONS[DETECT].work(META_1080P, {}) == pytest.approx(20 * OPERATIONS[DETECT].default_fps)
    assert OPERATIONS[DETECT].work(META_1080P, {"fps": 2}) == pytest.approx(40)


def test_extract_frames_packs_jpegs_into_zip(clip, tmp_path):
    dst = tmp_path / "out.zip"
    worker.extract_frames(clip, dst, fps=1)
    with zipfile.ZipFile(dst) as z:
        names = z.namelist()
    assert len(names) == 2 and all(n.endswith(".jpg") for n in names)
    assert not dst.with_suffix("").exists()


def test_nms_keeps_best_of_overlapping_boxes():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=float)
    scores = np.array([0.6, 0.9, 0.5])
    assert nms(boxes, scores, iou_thr=0.45) == [1, 2]

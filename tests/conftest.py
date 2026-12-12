import subprocess

import pytest

from hvs import video


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "clip.mp4"
    subprocess.run(video.synthetic_clip_cmd(path, 64, 48, 25, 2, 200), check=True)
    return path


@pytest.fixture
def long_clip(tmp_path):
    # 6 с с ключевым кадром каждую секунду, чтобы его можно было разрезать на сегменты по 2 с
    path = tmp_path / "long.mp4"
    subprocess.run(video.synthetic_clip_cmd(path, 64, 48, 25, 6, 200, gop=25), check=True)
    return path

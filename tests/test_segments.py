import json
import zipfile

import pytest

from hvs import segments, video
from hvs.operations import DETECT, FRAMES, TRANSCODE


def test_split_cuts_video_at_keyframes(long_clip, tmp_path):
    parts = segments.split(long_clip, tmp_path, "j1", segment_s=2)
    assert len(parts) == 3
    assert [round(offset) for _, _, offset in parts] == [0, 2, 4]
    assert sum(meta.duration_s for _, meta, _ in parts) == pytest.approx(6, abs=0.1)


def test_transcoded_segments_are_joined_without_reencoding(long_clip, tmp_path):
    parts = segments.split(long_clip, tmp_path, "j1", segment_s=2)
    dst = tmp_path / "joined.mp4"
    segments.merge(TRANSCODE, [(path, offset) for path, _, offset in parts], dst)
    assert video.probe(dst).duration_s == pytest.approx(6, abs=0.1)


def test_frames_of_segments_are_renumbered(tmp_path):
    parts = []
    for i in range(2):
        path = tmp_path / f"part{i}.zip"
        with zipfile.ZipFile(path, "w") as z:
            for name in ("00001.jpg", "00002.jpg"):
                z.writestr(name, f"{i}-{name}")
        parts.append((path, 2.0 * i))
    segments.merge(FRAMES, parts, tmp_path / "all.zip")
    with zipfile.ZipFile(tmp_path / "all.zip") as z:
        assert z.namelist() == ["00001.jpg", "00002.jpg", "00003.jpg", "00004.jpg"]
        assert z.read("00003.jpg") == b"1-00001.jpg"


def test_detections_of_segments_are_shifted_by_segment_offset(tmp_path):
    parts = []
    for i in range(2):
        path = tmp_path / f"part{i}.json"
        path.write_text(json.dumps({"sample_fps": 2, "frames": [{"t": 0.0, "objects": []},
                                                                  {"t": 0.5, "objects": []}]}))
        parts.append((path, 2.0 * i))
    segments.merge(DETECT, parts, tmp_path / "all.json")
    merged = json.loads((tmp_path / "all.json").read_text())
    assert [f["t"] for f in merged["frames"]] == [0.0, 0.5, 2.0, 2.5]

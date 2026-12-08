import time

import pytest
from fastapi.testclient import TestClient

from hvs import server, video
from hvs.operations import DETECT, FRAMES, TRANSCODE


def post_job(client, clip, **data):
    with clip.open("rb") as f:
        return client.post("/jobs", files={"file": ("clip.mp4", f, "video/mp4")}, data=data)


def wait_state(client, job_id, state, timeout_s=5.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        job = client.get(f"/jobs/{job_id}").json()
        if job["state"] == state:
            return job
        time.sleep(0.1)
    raise AssertionError(f"задание не перешло в {state}: {job['state']}")


def test_job_with_operation_goes_through_lifecycle(tmp_path, clip, monkeypatch):
    monkeypatch.setattr(server, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(server, "STRATEGY", "ect")
    with TestClient(server.app) as client:
        assert post_job(client, clip, operation="blur").status_code == 422

        transcode = post_job(client, clip).json()
        assert transcode["operation"] == TRANSCODE
        assert transcode["work"] == pytest.approx(transcode["work_mpx"])
        detect = post_job(client, clip, operation=DETECT, fps="2").json()
        assert detect["state"] == "QUEUED" and detect["work"] == pytest.approx(2 * detect["duration_s"])

        perf = {TRANSCODE: 50.0, FRAMES: 400.0, DETECT: 20.0}
        node = {"id": "edge-1", "zone": "edge", "cpus": 1, "perf": perf,
                "latency_ms": 5, "down_mbps": 100, "up_mbps": 100}
        assert client.post("/nodes/register", json=node).status_code == 200
        wait_state(client, detect["id"], "ASSIGNED")

        running = client.post("/nodes/edge-1/next").json()
        assert running["id"] == transcode["id"] and running["state"] == "RUNNING"
        # ответ потерялся, узел спрашивает снова и получает то же задание
        assert client.post("/nodes/edge-1/next").json()["id"] == transcode["id"]
        client.post(f"/jobs/{transcode['id']}/fail", json={"node_id": "edge-1", "error": "проверка"})

        # после возврата перекодирования в очередь первым на узле выполняется детекция
        running = client.post("/nodes/edge-1/next").json()
        assert running["id"] == detect["id"]
        timings = {"node_id": "edge-1", "transfer_in_s": 0.1, "processing_s": 0.2, "transfer_out_s": 0.0}
        assert client.post(f"/jobs/{detect['id']}/result", json=timings).status_code == 409  # результата ещё нет
        r = client.put(f"/jobs/{detect['id']}/output", params={"node_id": "edge-1"}, content=b'{"frames": []}')
        assert r.status_code == 204
        assert client.post(f"/jobs/{detect['id']}/result", json=timings).json()["state"] == "DONE"

        updated = client.get("/nodes").json()[0]["perf"]
        observed = detect["work"] / 0.2
        assert updated[DETECT] == pytest.approx((perf[DETECT] + observed) / 2)
        assert updated[TRANSCODE] == perf[TRANSCODE]
        result = client.get(f"/jobs/{detect['id']}/result")
        assert result.headers["content-type"].startswith("application/json")
        assert DETECT in client.get("/stats").json()["processing_estimate_error_by_op"]


def test_heartbeat_updates_link_and_keeps_its_history(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "DATA_DIR", tmp_path / "data")
    with TestClient(server.app) as client:
        assert len(client.get("/probe", params={"size": 1000}).content) == 1000
        assert client.post("/probe", content=b"x" * 1000).status_code == 204
        node = {"id": "cloud-1", "zone": "cloud", "cpus": 4, "perf": {TRANSCODE: 40.0},
                "latency_ms": 40, "down_mbps": 100, "up_mbps": 100}
        client.post("/nodes/register", json=node)
        assert client.post("/nodes/cloud-1/heartbeat").status_code == 204  # без измерений тоже можно
        client.post("/nodes/cloud-1/heartbeat", json={"latency_ms": 38.5, "up_mbps": 20.0})
        cloud = client.get("/nodes").json()[0]
        assert (cloud["latency_ms"], cloud["down_mbps"], cloud["up_mbps"]) == (38.5, 100, 20.0)
        history = client.get("/nodes/cloud-1/link").json()
        assert [h["up_mbps"] for h in history] == [100, 20.0]


def test_long_video_is_split_processed_by_segments_and_joined(tmp_path, long_clip, monkeypatch):
    monkeypatch.setattr(server, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(server, "SEGMENT_S", 2.0)
    monkeypatch.setattr(server, "SEGMENT_MIN_S", 3.0)
    with TestClient(server.app) as client:
        parent = post_job(client, long_clip).json()
        assert parent["state"] == "SPLIT"
        node = {"id": "edge-1", "zone": "edge", "cpus": 1, "perf": {TRANSCODE: 50.0},
                "latency_ms": 5, "down_mbps": 100, "up_mbps": 100}
        client.post("/nodes/register", json=node)
        segments = [j for j in client.get("/jobs").json() if j["parent_id"] == parent["id"]]
        assert [s["segment_index"] for s in segments] == [0, 1, 2]

        for segment in segments:
            wait_state(client, segment["id"], "ASSIGNED")
            job = client.post("/nodes/edge-1/next").json()
            # в качестве результата перекодирования узел возвращает сам сегмент
            content = client.get(f"/jobs/{job['id']}/input").content
            client.put(f"/jobs/{job['id']}/output", params={"node_id": "edge-1"}, content=content)
            client.post(f"/jobs/{job['id']}/result", json={"node_id": "edge-1", "transfer_in_s": 0.1,
                                                           "processing_s": 0.2, "transfer_out_s": 0.1})

        assert client.get(f"/jobs/{parent['id']}").json()["state"] == "DONE"
        joined = tmp_path / "joined.mp4"
        joined.write_bytes(client.get(f"/jobs/{parent['id']}/result").content)
        assert video.probe(joined).duration_s == pytest.approx(6, abs=0.1)
        stats = client.get("/stats").json()
        assert (stats["jobs"], stats["segments"], stats["nodes"]["edge-1"]["jobs"]) == (1, 3, 3)


def test_node_gets_next_job_while_holding_one_and_lost_response_is_repeated(tmp_path, clip, monkeypatch):
    monkeypatch.setattr(server, "DATA_DIR", tmp_path / "data")
    with TestClient(server.app) as client:
        node = {"id": "edge-1", "zone": "edge", "cpus": 1, "perf": {TRANSCODE: 50.0},
                "latency_ms": 5, "down_mbps": 100, "up_mbps": 100}
        assert client.post("/nodes/register", json=node).json()["pipeline"] is True
        first, second = (post_job(client, clip).json() for _ in range(2))
        wait_state(client, second["id"], "ASSIGNED")
        assert client.post("/nodes/edge-1/next").json()["id"] == first["id"]
        # ответ потерялся: узел ничего не держит, и ему снова отдаётся то же задание
        assert client.post("/nodes/edge-1/next").json()["id"] == first["id"]
        # конвейер: узел уже выполняет первое задание и забирает следующее
        assert client.post("/nodes/edge-1/next", params={"held": [first["id"]]}).json()["id"] == second["id"]


def test_auto_split_cuts_long_video_when_it_shortens_the_queue(tmp_path, long_clip, monkeypatch):
    monkeypatch.setattr(server, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(server, "SEGMENT_S", 2.0)
    monkeypatch.setattr(server, "SEGMENT_MIN_S", 3.0)
    monkeypatch.setattr(server, "SEGMENT_AUTO", True)
    with TestClient(server.app) as client:
        for i in range(3):
            client.post("/nodes/register", json={"id": f"edge-{i}", "zone": "edge", "cpus": 1,
                                                 "perf": {TRANSCODE: 1.0}, "latency_ms": 5,
                                                 "down_mbps": 100, "up_mbps": 100})
        parent = post_job(client, long_clip).json()
        assert parent["state"] == "QUEUED" and parent["split_pending"] == 1
        wait_state(client, parent["id"], "SPLIT")
        assert len([j for j in client.get("/jobs").json() if j["parent_id"] == parent["id"]]) == 3


def test_auto_split_keeps_video_whole_and_drops_cut_segments(tmp_path, long_clip, monkeypatch):
    monkeypatch.setattr(server, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(server, "SEGMENT_S", 2.0)
    monkeypatch.setattr(server, "SEGMENT_MIN_S", 3.0)
    monkeypatch.setattr(server, "SEGMENT_AUTO", True)
    monkeypatch.setattr(server, "SPLIT_GAIN", 0.99)
    with TestClient(server.app) as client:
        client.post("/nodes/register", json={"id": "edge-0", "zone": "edge", "cpus": 1, "perf": {TRANSCODE: 1.0},
                                             "latency_ms": 5, "down_mbps": 100, "up_mbps": 100})
        parent = post_job(client, long_clip).json()
        assert wait_state(client, parent["id"], "ASSIGNED")["split_pending"] == 0
        assert not list((tmp_path / "data" / "input").glob(f"{parent['id']}_seg_*"))


def test_prefetched_job_is_processed_after_the_previous_one(monkeypatch):
    monkeypatch.setattr(server, "PIPELINE", True)
    held = {"state": "RUNNING", "started_at": 60.0, "est_download_s": 1.0, "est_processing_s": 20.0}
    # файл загружен давно, но обрабатываться он начал, только когда процессор освободился в момент 98 с
    cpu, link = server.backlog([held], 100.0, cpu_released=98.0)
    assert (cpu, link) == (pytest.approx(18.0), 0.0)
    assert server.backlog([held], 100.0)[0] == 0.0

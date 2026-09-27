import logging
import os
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import httpx

from . import video

SERVER = os.getenv("HVS_SERVER", "http://localhost:8000")
NODE_ID = os.getenv("HVS_NODE_ID", socket.gethostname())
ZONE = os.getenv("HVS_ZONE", "edge")
BANDWIDTH_MBPS = float(os.getenv("HVS_BANDWIDTH_MBPS", "100"))
LATENCY_MS = float(os.getenv("HVS_LATENCY_MS", "5"))
HEARTBEAT_S = 2.0
POLL_S = 0.3
WORK_DIR = Path(tempfile.gettempdir()) / "hvs-worker"

log = logging.getLogger("hvs.worker")


def cpu_limit() -> float:
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            return int(quota) / int(period)
    except (OSError, ValueError):
        pass
    return float(os.cpu_count() or 1)


def emulate_link(nbytes: int, elapsed: float) -> None:
    time.sleep(max(0.0, LATENCY_MS / 1000 + nbytes * 8 / (BANDWIDTH_MBPS * 1e6) - elapsed))


def calibrate() -> float:
    width, height, fps, duration = 1280, 720, 25, 3
    clip, out = WORK_DIR / "calib.mp4", WORK_DIR / "calib_out.mp4"
    subprocess.run(video.synthetic_clip_cmd(clip, width, height, fps, duration, 4000), check=True)
    started = time.monotonic()
    subprocess.run(video.transcode_cmd(clip, out), check=True)
    return width * height * fps * duration / 1e6 / (time.monotonic() - started)


def register(client: httpx.Client, perf: float) -> None:
    payload = {"id": NODE_ID, "zone": ZONE, "cpus": cpu_limit(), "perf": perf,
               "bandwidth_mbps": BANDWIDTH_MBPS, "latency_ms": LATENCY_MS}
    while True:
        try:
            client.post("/nodes/register", json=payload).raise_for_status()
            log.info("узел %s зарегистрирован: %s", NODE_ID, payload)
            return
        except httpx.HTTPError as e:
            log.warning("сервер недоступен (%s), повтор через 2 с", e)
            time.sleep(2)


def heartbeat_loop(perf: float) -> None:
    with httpx.Client(base_url=SERVER, timeout=10) as client:
        while True:
            try:
                if client.post(f"/nodes/{NODE_ID}/heartbeat").status_code == 404:
                    register(client, perf)
            except httpx.HTTPError as e:
                log.warning("heartbeat не доставлен: %s", e)
            time.sleep(HEARTBEAT_S)


def run_job(client: httpx.Client, job: dict) -> None:
    job_id = job["id"]
    src = WORK_DIR / f"{job_id}_in{Path(job['filename']).suffix}"
    dst = WORK_DIR / f"{job_id}_out.mp4"
    log.info("задание %s: %s", job_id, job["filename"])
    try:
        started = time.monotonic()
        with client.stream("GET", f"/jobs/{job_id}/input") as r:
            r.raise_for_status()
            with src.open("wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
        emulate_link(src.stat().st_size, time.monotonic() - started)
        transfer_in = time.monotonic() - started

        started = time.monotonic()
        subprocess.run(video.transcode_cmd(src, dst, job["params"].get("height")),
                       check=True, capture_output=True, text=True)
        processing = time.monotonic() - started

        started = time.monotonic()
        emulate_link(dst.stat().st_size, 0.0)
        transfer_out = time.monotonic() - started
        with dst.open("rb") as f:
            r = client.post(
                f"/jobs/{job_id}/result",
                data={"node_id": NODE_ID, "transfer_in_s": transfer_in,
                      "processing_s": processing, "transfer_out_s": transfer_out},
                files={"file": (dst.name, f, "video/mp4")},
            )
        if r.status_code == 409:
            log.warning("задание %s уже снято с узла, результат отброшен", job_id)
        else:
            r.raise_for_status()
            log.info("задание %s выполнено: передача %.1f с, обработка %.1f с, возврат %.1f с",
                     job_id, transfer_in, processing, transfer_out)
    except subprocess.CalledProcessError as e:
        report_failure(client, job_id, f"ffmpeg: {(e.stderr or '').strip()[-300:]}")
    except (httpx.HTTPError, OSError) as e:
        report_failure(client, job_id, str(e))
    finally:
        src.unlink(missing_ok=True)
        dst.unlink(missing_ok=True)


def report_failure(client: httpx.Client, job_id: str, error: str) -> None:
    log.error("задание %s: %s", job_id, error)
    try:
        client.post(f"/jobs/{job_id}/fail", json={"node_id": NODE_ID, "error": error})
    except httpx.HTTPError as e:
        log.error("не удалось сообщить об ошибке: %s", e)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s {NODE_ID} %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    perf = calibrate()
    log.info("калибровка: %.1f Мпикс/с при %.2g ядра", perf, cpu_limit())
    with httpx.Client(base_url=SERVER, timeout=120) as client:
        register(client, perf)
        threading.Thread(target=heartbeat_loop, args=(perf,), daemon=True).start()
        while True:
            try:
                r = client.post(f"/nodes/{NODE_ID}/next")
                if r.status_code == 404:
                    register(client, perf)
                    continue
                r.raise_for_status()
            except httpx.HTTPError as e:
                log.warning("не удалось получить задание: %s", e)
                time.sleep(2)
                continue
            if r.status_code == 204:
                time.sleep(POLL_S)
            else:
                run_job(client, r.json())


if __name__ == "__main__":
    main()

import json
import logging
import os
import queue
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import zipfile
from pathlib import Path

import httpx

from . import video
from .detect import Detector
from .link import LinkEstimate
from .operations import DETECT, FRAMES, OPERATIONS, TRANSCODE

SERVER = os.getenv("HVS_SERVER", "http://localhost:8000")
NODE_ID = os.getenv("HVS_NODE_ID", socket.gethostname())
ZONE = os.getenv("HVS_ZONE", "edge")
# параметры эмулируемого канала задаются только узлам стенда из контейнеров на одной машине,
# у узла с реальным каналом их нет, и передачи идут как есть
EMULATE_LINK = "HVS_BANDWIDTH_MBPS" in os.environ
BANDWIDTH_MBPS = float(os.getenv("HVS_BANDWIDTH_MBPS", "0"))
LATENCY_MS = float(os.getenv("HVS_LATENCY_MS", "0"))
DETECT_MODEL = Path(os.getenv("HVS_DETECT_MODEL", "/models/yolox_s.onnx"))
HEARTBEAT_S = 2.0
POLL_S = 0.3
PROBE_BYTES = 8 * 1024 * 1024
PROBE_COUNT = 3
WORK_DIR = Path(tempfile.gettempdir()) / "hvs-worker"

log = logging.getLogger("hvs.worker")
detector: Detector
link = LinkEstimate()
# задания, полученные узлом и ещё не завершённые; при конвейере их два: одно обрабатывается,
# файл следующего загружается; без конвейера — одно, и стадии идут строго по очереди
held: set[str] = set()
held_lock = threading.Lock()
depth = 1


def cpu_limit() -> float:
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            return int(quota) / int(period)
    except (OSError, ValueError):
        pass
    return float(os.cpu_count() or 1)


def retrying(request, *args, attempts: int = 3, **kwargs):
    # кратковременный обрыв соединения на реальном канале не должен срывать задание:
    # запросы агента повторяемы (выдача задания, передача результата и завершение идемпотентны)
    for attempt in range(1, attempts + 1):
        try:
            return request(*args, **kwargs)
        except httpx.TransportError as e:
            if attempt == attempts:
                raise
            log.warning("обрыв соединения (%s), повтор %d", e, attempt)
            time.sleep(1)


def download(client: httpx.Client, url: str, dst: Path) -> None:
    with client.stream("GET", url) as r:
        r.raise_for_status()
        with dst.open("wb") as f:
            for chunk in r.iter_bytes():
                f.write(chunk)


def emulate_link(nbytes: int, elapsed: float) -> None:
    if EMULATE_LINK:
        time.sleep(max(0.0, LATENCY_MS / 1000 + nbytes * 8 / (BANDWIDTH_MBPS * 1e6) - elapsed))


def probe_link(client: httpx.Client) -> None:
    # при каждой регистрации оценки канала начинаются заново с пробных передач,
    # дальше они уточняются по сигналам доступности и передачам файлов заданий
    link.reset()
    for _ in range(3):
        started = time.monotonic()
        client.get("/probe", params={"size": 0}).raise_for_status()
        emulate_link(0, time.monotonic() - started)
        link.add_rtt(time.monotonic() - started)
    # первая передача после простоя соединения идёт с медленным стартом TCP и занижает скорость
    # в несколько раз, поэтому она только прогревает соединение и в оценку не входит
    for i in range(PROBE_COUNT + 1):
        started = time.monotonic()
        r = client.get("/probe", params={"size": PROBE_BYTES})
        r.raise_for_status()
        emulate_link(len(r.content), time.monotonic() - started)
        if i:
            link.add_download(len(r.content), time.monotonic() - started)
    payload = os.urandom(PROBE_BYTES)
    for i in range(PROBE_COUNT + 1):
        started = time.monotonic()
        client.post("/probe", content=payload).raise_for_status()
        emulate_link(PROBE_BYTES, time.monotonic() - started)
        if i:
            link.add_upload(PROBE_BYTES, time.monotonic() - started)


def extract_frames(src: Path, dst: Path, fps: float) -> None:
    frames_dir = dst.with_suffix("")
    frames_dir.mkdir(exist_ok=True)
    try:
        subprocess.run(video.frames_cmd(src, frames_dir, fps), check=True, capture_output=True, text=True)
        # JPEG уже сжат, поэтому кадры складываются в архив без повторного сжатия
        with zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as z:
            for frame in sorted(frames_dir.iterdir()):
                z.write(frame, frame.name)
    finally:
        shutil.rmtree(frames_dir, ignore_errors=True)


def process(job: dict, src: Path, dst: Path) -> None:
    op, params = job["operation"], job["params"]
    if op == TRANSCODE:
        subprocess.run(video.transcode_cmd(src, dst, params.get("height")),
                       check=True, capture_output=True, text=True)
    elif op == FRAMES:
        extract_frames(src, dst, params.get("fps", OPERATIONS[FRAMES].default_fps))
    elif op == DETECT:
        result = detector.run(src, job["width"], job["height"], params.get("fps", OPERATIONS[DETECT].default_fps))
        dst.write_text(json.dumps(result, ensure_ascii=False))
    else:
        raise ValueError(f"узел не выполняет операцию {op}")


def calibrate() -> tuple[dict[str, float], dict[str, float]]:
    # каждая операция с параметрами по умолчанию выполняется на коротком и длинном клипе:
    # по разнице времён находится производительность, по короткому клипу — затраты на запуск
    width, height, fps = 1280, 720, 25
    clips = []
    for duration in (1, 4):
        clip = WORK_DIR / f"calib_{duration}s.mp4"
        subprocess.run(video.synthetic_clip_cmd(clip, width, height, fps, duration, 4000), check=True)
        clips.append((clip, video.probe(clip)))
    perf, overhead = {}, {}
    for name, op in OPERATIONS.items():
        points = []
        for clip, meta in clips:
            dst = WORK_DIR / f"calib_out{op.suffix}"
            started = time.monotonic()
            process({"operation": name, "params": {}, "width": width, "height": height}, clip, dst)
            points.append((op.work(meta, {}), time.monotonic() - started))
            dst.unlink(missing_ok=True)
        (w1, t1), (w2, t2) = points
        if t2 > t1:
            perf[name] = (w2 - w1) / (t2 - t1)
            overhead[name] = max(0.0, t1 - w1 / perf[name])
        else:  # разброс замеров больше разницы: считаем без затрат на запуск
            perf[name], overhead[name] = w2 / t2, 0.0
    return perf, overhead


def register(client: httpx.Client, calibration: tuple[dict, dict]) -> None:
    perf, overhead = calibration
    while True:
        try:
            probe_link(client)
            payload = {"id": NODE_ID, "zone": ZONE, "cpus": cpu_limit(), "perf": perf,
                       "overhead_s": overhead} | link.report()
            r = client.post("/nodes/register", json=payload)
            r.raise_for_status()
            global depth
            depth = 2 if r.json().get("pipeline") else 1
            log.info("узел %s зарегистрирован, конвейер %s: %s", NODE_ID, "включён" if depth > 1 else "выключен",
                     payload)
            return
        except httpx.HTTPError as e:
            log.warning("сервер недоступен (%s), повтор через 2 с", e)
            time.sleep(2)


def heartbeat_loop(calibration: tuple[dict, dict]) -> None:
    with httpx.Client(base_url=SERVER, timeout=10) as client:
        while True:
            try:
                started = time.monotonic()
                r = client.post(f"/nodes/{NODE_ID}/heartbeat", json=link.report())
                emulate_link(0, time.monotonic() - started)
                link.add_rtt(time.monotonic() - started)
                if r.status_code == 404:
                    register(client, calibration)
            except httpx.HTTPError as e:
                log.warning("heartbeat не доставлен: %s", e)
            time.sleep(HEARTBEAT_S)


def release_held(job_id: str) -> None:
    with held_lock:
        held.discard(job_id)


def fetch_loop(client: httpx.Client, calibration: tuple[dict, dict], ready: queue.Queue) -> None:
    # первая стадия: получить следующее задание, как только узел может его принять, и загрузить файл
    while True:
        with held_lock:
            busy = sorted(held)
        if len(busy) >= depth:
            time.sleep(POLL_S)
            continue
        try:
            r = retrying(client.post, f"/nodes/{NODE_ID}/next", params={"held": busy})
            if r.status_code == 404:
                register(client, calibration)
                continue
            r.raise_for_status()
        except httpx.HTTPError as e:
            log.warning("не удалось получить задание: %s", e)
            time.sleep(2)
            continue
        if r.status_code == 204:
            time.sleep(POLL_S)
            continue
        job = r.json()
        with held_lock:
            held.add(job["id"])
        src = WORK_DIR / f"{job['id']}_in{Path(job['filename']).suffix}"
        log.info("задание %s: %s, %s", job["id"], job["filename"], job["operation"])
        try:
            started = time.monotonic()
            retrying(download, client, f"/jobs/{job['id']}/input", src)
            emulate_link(src.stat().st_size, time.monotonic() - started)
            transfer_in = time.monotonic() - started
            link.add_download(src.stat().st_size, transfer_in)
        except (httpx.HTTPError, OSError) as e:
            src.unlink(missing_ok=True)
            report_failure(client, job["id"], str(e))
            continue
        ready.put((job, src, transfer_in))


def process_loop(client: httpx.Client, ready: queue.Queue, done: queue.Queue) -> None:
    # вторая стадия: обработка; пока она идёт, первая стадия уже загружает следующее задание
    while True:
        job, src, transfer_in = ready.get()
        dst = WORK_DIR / f"{job['id']}_out{OPERATIONS[job['operation']].suffix}"
        try:
            started = time.monotonic()
            process(job, src, dst)
            processing = time.monotonic() - started
        except subprocess.CalledProcessError as e:
            dst.unlink(missing_ok=True)
            report_failure(client, job["id"], f"ffmpeg: {(e.stderr or '').strip()[-300:]}")
            continue
        except (OSError, RuntimeError, ValueError) as e:
            dst.unlink(missing_ok=True)
            report_failure(client, job["id"], str(e))
            continue
        finally:
            src.unlink(missing_ok=True)
        done.put((job, dst, transfer_in, processing))


def upload_loop(client: httpx.Client, done: queue.Queue) -> None:
    # третья стадия: возврат результата и завершение задания
    while True:
        job, dst, transfer_in, processing = done.get()
        job_id = job["id"]
        try:
            started = time.monotonic()
            r = retrying(client.put, f"/jobs/{job_id}/output", params={"node_id": NODE_ID},
                         content=dst.read_bytes(), headers={"Content-Type": OPERATIONS[job["operation"]].media_type})
            if r.status_code in (404, 409):
                log.warning("задание %s уже снято с узла, результат отброшен", job_id)
                continue
            r.raise_for_status()
            emulate_link(dst.stat().st_size, time.monotonic() - started)
            transfer_out = time.monotonic() - started
            link.add_upload(dst.stat().st_size, transfer_out)
            r = retrying(client.post, f"/jobs/{job_id}/result",
                         json={"node_id": NODE_ID, "transfer_in_s": transfer_in,
                               "processing_s": processing, "transfer_out_s": transfer_out})
            if r.status_code in (404, 409):
                log.warning("задание %s уже снято с узла, результат отброшен", job_id)
                continue
            r.raise_for_status()
            log.info("задание %s выполнено: передача %.1f с, обработка %.1f с, возврат %.1f с, канал %s",
                     job_id, transfer_in, processing, transfer_out, link.report())
        except (httpx.HTTPError, OSError) as e:
            report_failure(client, job_id, str(e))
        finally:
            dst.unlink(missing_ok=True)
            release_held(job_id)


def report_failure(client: httpx.Client, job_id: str, error: str) -> None:
    log.error("задание %s: %s", job_id, error)
    try:
        client.post(f"/jobs/{job_id}/fail", json={"node_id": NODE_ID, "error": error})
    except httpx.HTTPError as e:
        log.error("не удалось сообщить об ошибке: %s", e)
    release_held(job_id)


def main() -> None:
    global detector
    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s {NODE_ID} %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    detector = Detector(DETECT_MODEL, threads=max(1, round(cpu_limit())))
    calibration = calibrate()
    log.info("калибровка при %.2g ядра: производительность %s, затраты на запуск %s", cpu_limit(),
             *({k: round(v, 2) for k, v in d.items()} for d in calibration))
    # у каждой стадии своё соединение: запросы одной стадии не ждут окончания передачи файла другой
    clients = [httpx.Client(base_url=SERVER, timeout=120) for _ in range(3)]
    register(clients[0], calibration)
    threading.Thread(target=heartbeat_loop, args=(calibration,), daemon=True).start()
    ready, done = queue.Queue(maxsize=1), queue.Queue(maxsize=1)
    threading.Thread(target=fetch_loop, args=(clients[0], calibration, ready), daemon=True).start()
    threading.Thread(target=upload_loop, args=(clients[2], done), daemon=True).start()
    process_loop(clients[1], ready, done)


if __name__ == "__main__":
    main()

import asyncio
import logging
import os
import shutil
import subprocess
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, RedirectResponse, Response
from pydantic import BaseModel, Field

from . import metrics, scheduler, segments, video
from .models import JobState
from .operations import OPERATIONS, TRANSCODE
from .storage import Storage

DATA_DIR = Path(os.getenv("HVS_DATA_DIR", "/data"))
STRATEGY = os.getenv("HVS_STRATEGY", "ect")
QUEUE_DEPTH = int(os.getenv("HVS_QUEUE_DEPTH", "2"))
HEARTBEAT_TIMEOUT_S = float(os.getenv("HVS_HEARTBEAT_TIMEOUT_S", "10"))
MAX_ATTEMPTS = int(os.getenv("HVS_MAX_ATTEMPTS", "3"))
ADAPTIVE = os.getenv("HVS_ADAPTIVE", "1") == "1"
ADAPT_ALPHA = float(os.getenv("HVS_ADAPT_ALPHA", "0.5"))
# учитывать ли измеренные узлами параметры канала или оставить заявленные при регистрации
ADAPT_LINK = os.getenv("HVS_ADAPT_LINK", "1") == "1"
# длинные видео режутся на сегменты примерно такой длительности, 0 — не резать
SEGMENT_S = float(os.getenv("HVS_SEGMENT_S", "0"))
SEGMENT_MIN_S = float(os.getenv("HVS_SEGMENT_MIN_S", str(2 * SEGMENT_S)))
TICK_S = 0.5
PROBE_MAX_BYTES = 16 * 1024 * 1024

log = logging.getLogger("hvs.server")
db: Storage
paused = False
released_at: float | None = None
merge_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global db
    for sub in ("input", "output"):
        (DATA_DIR / sub).mkdir(parents=True, exist_ok=True)
    db = Storage(DATA_DIR / "hvs.sqlite3")
    task = asyncio.create_task(scheduling_loop(scheduler.make_strategy(STRATEGY)))
    log.warning("стратегия распределения: %s, глубина очереди узла: %d", STRATEGY, QUEUE_DEPTH)
    yield
    task.cancel()


app = FastAPI(
    title="Hybrid Video Scheduler",
    description="Приём, распределение и отслеживание заданий пакетной обработки видео "
                "в гибридной облачно-туманной среде",
    lifespan=lifespan,
)


def node_views(now: float) -> list[scheduler.NodeView]:
    views = []
    for node in db.list_nodes(alive_only=True):
        active = db.active_jobs_of(node["id"])
        backlog = 0.0
        for job in active:
            total = (job["est_transfer_s"] or 0.0) + (job["est_processing_s"] or 0.0)
            if job["state"] == JobState.RUNNING.value:
                total = max(0.0, total - (now - job["started_at"]))
            backlog += total
        views.append(scheduler.NodeView(
            id=node["id"], zone=node["zone"], perf=node["perf"], latency_ms=node["latency_ms"],
            down_mbps=node["down_mbps"], up_mbps=node["up_mbps"], backlog_s=backlog, active_jobs=len(active),
            overhead_s=node["overhead_s"],
        ))
    return views


def release(job: dict, reason: str, error: str | None = None) -> dict:
    if job["state"] == JobState.RUNNING.value and job["attempts"] >= MAX_ATTEMPTS:
        failed = db.transition(job["id"], JobState.FAILED, note=reason, error=error)
        if job["parent_id"]:
            with merge_lock:
                if db.get_job(job["parent_id"])["state"] == JobState.SPLIT.value:
                    db.transition(job["parent_id"], JobState.FAILED, error=error,
                                  note=f"сегмент {job['segment_index']} не выполнен")
        return failed
    return db.transition(job["id"], JobState.QUEUED, note=reason, error=error,
                         node_id=None, est_transfer_s=None, est_processing_s=None)


def schedule_tick(strategy) -> None:
    now = time.time()
    for node_id in db.expire_nodes(now - HEARTBEAT_TIMEOUT_S):
        log.warning("узел %s не отвечает, его задания возвращаются в очередь", node_id)
        for job in db.active_jobs_of(node_id):
            release(job, f"узел {node_id} недоступен")
    if paused:
        return

    queued = db.list_jobs(JobState.QUEUED)
    if not queued:
        return
    jobs = [scheduler.JobView(j["id"], j["size_bytes"], j["work_mpx"], j["operation"], j["work"]) for j in queued]
    for a in scheduler.plan(jobs, node_views(now), strategy, QUEUE_DEPTH):
        db.transition(
            a.job_id, JobState.ASSIGNED, node_id=a.node_id,
            est_transfer_s=a.estimate.transfer_s, est_processing_s=a.estimate.processing_s,
            note=f"{strategy.name}: ожидаемое завершение через {a.expected_finish_s:.1f} с",
        )


async def scheduling_loop(strategy) -> None:
    while True:
        try:
            await asyncio.to_thread(schedule_tick, strategy)
        except Exception:
            log.exception("ошибка такта планирования")
        await asyncio.sleep(TICK_S)


def get_job_or_404(job_id: str) -> dict:
    job = db.get_job(job_id)
    if job is None:
        raise HTTPException(404, "задание не найдено")
    return job


@app.get("/", include_in_schema=False)
def index():
    return RedirectResponse("/docs")


@app.post("/jobs", status_code=201, tags=["Задания"], summary="Поставить видеофайл на обработку")
def create_job(file: UploadFile = File(...),
               operation: str = Form(TRANSCODE, description=f"операция: {', '.join(OPERATIONS)}"),
               height: int | None = Form(None, description="высота кадра результата перекодирования, пиксели"),
               fps: float | None = Form(None, gt=0, description="частота выбираемых кадров для извлечения "
                                                                 "кадров и детекции, кадр/с")):
    if operation not in OPERATIONS:
        raise HTTPException(422, f"неизвестная операция {operation!r}")
    job_id = uuid.uuid4().hex[:12]
    path = DATA_DIR / "input" / f"{job_id}{Path(file.filename or '').suffix}"
    with path.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    params = {"operation": operation} | ({"height": height} if height else {}) | ({"fps": fps} if fps else {})
    job = db.add_job(job_id, file.filename or path.name, str(path), path.stat().st_size, params)
    try:
        meta = video.probe(path)
    except video.ProbeError as e:
        return db.transition(job_id, JobState.FAILED, note="метаданные не извлечены", error=str(e))
    if SEGMENT_S and meta.duration_s > SEGMENT_MIN_S:
        try:
            return split_job(job, path, meta)
        except (subprocess.CalledProcessError, video.ProbeError) as e:
            log.warning("видео %s не разрезано на сегменты: %s", job_id, e)
    return db.transition(job_id, JobState.QUEUED, note="метаданные извлечены", **meta_fields(meta, params))


def meta_fields(meta: video.VideoMeta, params: dict) -> dict:
    return {"codec": meta.codec, "width": meta.width, "height": meta.height, "fps": meta.fps,
            "duration_s": meta.duration_s, "bitrate": meta.bitrate, "work_mpx": meta.work_mpx,
            "work": OPERATIONS[params["operation"]].work(meta, params)}


def split_job(job: dict, path: Path, meta: video.VideoMeta) -> dict:
    # сегменты становятся обычными заданиями и распределяются по узлам независимо друг от друга
    parts = segments.split(path, DATA_DIR / "input", job["id"], SEGMENT_S)
    params = job["params"]
    db.transition(job["id"], JobState.SPLIT, note=f"разбито на {len(parts)} сегментов", **meta_fields(meta, params))
    stem = Path(job["filename"]).stem
    for i, (seg_path, seg_meta, offset) in enumerate(parts):
        seg_id = f"{job['id']}-{i:02d}"
        db.add_job(seg_id, f"{stem}_{i:02d}{path.suffix}", str(seg_path), seg_path.stat().st_size, params,
                   parent_id=job["id"], segment_index=i, segment_offset_s=offset)
        db.transition(seg_id, JobState.QUEUED, note="метаданные извлечены", **meta_fields(seg_meta, params))
    return db.get_job(job["id"])


def finish_parent(parent_id: str) -> None:
    with merge_lock:
        parent = db.get_job(parent_id)
        parts = db.segments(parent_id)
        if parent["state"] != JobState.SPLIT.value or any(p["state"] != JobState.DONE.value for p in parts):
            return
        out = output_path(parent)
        segments.merge(parent["operation"], [(Path(p["output_path"]), p["segment_offset_s"]) for p in parts], out)
        db.transition(parent_id, JobState.DONE, output_path=str(out),
                      note=f"результат собран из {len(parts)} сегментов")


@app.get("/jobs", tags=["Задания"], summary="Список заданий")
def list_jobs(state: JobState | None = None):
    return db.list_jobs(state)


@app.get("/jobs/{job_id}", tags=["Задания"], summary="Состояние задания")
def get_job(job_id: str):
    return get_job_or_404(job_id)


@app.get("/jobs/{job_id}/events", tags=["Задания"], summary="Журнал жизненного цикла задания")
def job_events(job_id: str):
    get_job_or_404(job_id)
    return db.events(job_id)


@app.get("/jobs/{job_id}/input", tags=["Узлы"], summary="Исходный файл задания (для узла)")
def job_input(job_id: str):
    return FileResponse(get_job_or_404(job_id)["input_path"])


def output_path(job: dict) -> Path:
    return DATA_DIR / "output" / f"{job['id']}{OPERATIONS[job['operation']].suffix}"


def running_on(job_id: str, node_id: str) -> dict:
    job = get_job_or_404(job_id)
    if job["state"] != JobState.RUNNING.value or job["node_id"] != node_id:
        raise HTTPException(409, "задание не выполняется на этом узле")
    return job


# результат передаётся отдельным запросом до завершения задания, чтобы узел знал,
# сколько фактически заняла его передача
@app.put("/jobs/{job_id}/output", status_code=204, tags=["Узлы"], summary="Передать результат обработки")
async def upload_output(job_id: str, request: Request, node_id: str = Query(...)):
    job = running_on(job_id, node_id)
    with output_path(job).open("wb") as f:
        async for chunk in request.stream():
            f.write(chunk)


class JobResult(BaseModel):
    node_id: str
    transfer_in_s: float
    processing_s: float
    transfer_out_s: float


@app.post("/jobs/{job_id}/result", tags=["Узлы"], summary="Завершить задание")
def complete_job(job_id: str, body: JobResult):
    job = running_on(job_id, body.node_id)
    out = output_path(job)
    if not out.exists():
        raise HTTPException(409, "результат не передан")
    job = db.transition(job_id, JobState.DONE, note="результат получен", output_path=str(out),
                        transfer_in_s=body.transfer_in_s, processing_s=body.processing_s,
                        transfer_out_s=body.transfer_out_s)
    if job["parent_id"]:
        finish_parent(job["parent_id"])
    op = job["operation"]
    if ADAPTIVE and body.processing_s > 0:
        node = db.get_node(body.node_id)
        if op in node["perf"]:
            observed = scheduler.observed_perf(job["work"], body.processing_s, node["overhead_s"].get(op, 0.0))
            db.set_node_perf(body.node_id, op, scheduler.updated_perf(node["perf"][op], observed, ADAPT_ALPHA))
    return job


class JobFailure(BaseModel):
    node_id: str
    error: str


@app.post("/jobs/{job_id}/fail", tags=["Узлы"], summary="Сообщить об ошибке выполнения")
def fail_job(job_id: str, body: JobFailure):
    job = get_job_or_404(job_id)
    if job["state"] != JobState.RUNNING.value or job["node_id"] != body.node_id:
        raise HTTPException(409, "задание не выполняется на этом узле")
    return release(job, f"ошибка на узле {body.node_id}", error=body.error)


@app.get("/jobs/{job_id}/result", tags=["Задания"], summary="Скачать результат")
def job_result(job_id: str):
    job = get_job_or_404(job_id)
    if job["state"] != JobState.DONE.value:
        raise HTTPException(409, "задание ещё не выполнено")
    op = OPERATIONS[job["operation"]]
    return FileResponse(job["output_path"], media_type=op.media_type, filename=f"{job_id}{op.suffix}")


class NodeRegistration(BaseModel):
    id: str
    zone: str = Field(description="edge — туманный узел, cloud — облачный")
    cpus: float
    perf: dict[str, float] = Field(description="производительность по результатам калибровки для каждой "
                                               "операции: Мпикс/с или кадр/с")
    overhead_s: dict[str, float] = Field(default_factory=dict, description="постоянные затраты на запуск "
                                                                           "каждой операции, с")
    latency_ms: float = Field(ge=0, description="задержка канала до узла (время отклика на запрос), мс")
    down_mbps: float = Field(gt=0, description="пропускная способность канала от сервера к узлу, Мбит/с")
    up_mbps: float = Field(gt=0, description="пропускная способность канала от узла к серверу, Мбит/с")


@app.post("/nodes/register", tags=["Узлы"], summary="Регистрация вычислительного узла")
def register_node(body: NodeRegistration):
    return db.register_node(body.id, body.zone, body.cpus, body.perf, body.overhead_s,
                            body.latency_ms, body.down_mbps, body.up_mbps)


class LinkReport(BaseModel):
    latency_ms: float | None = Field(None, ge=0)
    down_mbps: float | None = Field(None, gt=0)
    up_mbps: float | None = Field(None, gt=0)


@app.post("/nodes/{node_id}/heartbeat", status_code=204, tags=["Узлы"],
          summary="Сигнал доступности узла с измеренными параметрами канала")
def heartbeat(node_id: str, link: LinkReport | None = None):
    if not db.touch_node(node_id):
        raise HTTPException(404, "узел не зарегистрирован")
    if ADAPT_LINK and link:
        db.update_link(node_id, link.latency_ms, link.down_mbps, link.up_mbps)


@app.get("/nodes/{node_id}/link", tags=["Мониторинг"], summary="История измерений канала узла")
def node_link(node_id: str):
    if db.get_node(node_id) is None:
        raise HTTPException(404, "узел не зарегистрирован")
    return db.link_samples(node_id)


@app.get("/probe", tags=["Узлы"], summary="Пробная передача к узлу для оценки канала")
def probe_download(size: int = Query(0, ge=0, le=PROBE_MAX_BYTES)):
    return Response(os.urandom(size), media_type="application/octet-stream")


@app.post("/probe", status_code=204, tags=["Узлы"], summary="Пробная передача от узла для оценки канала")
async def probe_upload(request: Request):
    async for _ in request.stream():
        pass


@app.post("/nodes/{node_id}/next", tags=["Узлы"], summary="Получить следующее назначенное задание")
def next_job(node_id: str):
    if not db.touch_node(node_id):
        raise HTTPException(404, "узел не зарегистрирован")
    job = db.start_next_job(node_id)
    return job if job else Response(status_code=204)


@app.post("/scheduler/pause", status_code=204, tags=["Планирование"],
          summary="Приостановить распределение, чтобы поставить пакет в очередь целиком")
def pause_scheduling():
    global paused
    paused = True


@app.post("/scheduler/resume", status_code=204, tags=["Планирование"], summary="Возобновить распределение")
def resume_scheduling():
    global paused, released_at
    paused, released_at = False, time.time()


@app.get("/nodes", tags=["Мониторинг"], summary="Узлы и их загрузка")
def list_nodes():
    views = {v.id: v for v in node_views(time.time())}
    return [n | {"active_jobs": views[n["id"]].active_jobs if n["id"] in views else 0,
                 "backlog_s": views[n["id"]].backlog_s if n["id"] in views else 0.0}
            for n in db.list_nodes()]


@app.get("/stats", tags=["Мониторинг"], summary="Показатели обработки")
def stats():
    return {"strategy": STRATEGY} | metrics.summarize(db.list_jobs(), db.list_nodes(), start=released_at)

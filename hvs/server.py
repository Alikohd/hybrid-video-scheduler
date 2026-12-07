import asyncio
import logging
import os
import shutil
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, RedirectResponse, Response
from pydantic import BaseModel, Field

from . import metrics, scheduler, video
from .models import JobState
from .storage import Storage

DATA_DIR = Path(os.getenv("HVS_DATA_DIR", "/data"))
STRATEGY = os.getenv("HVS_STRATEGY", "ect")
QUEUE_DEPTH = int(os.getenv("HVS_QUEUE_DEPTH", "2"))
HEARTBEAT_TIMEOUT_S = float(os.getenv("HVS_HEARTBEAT_TIMEOUT_S", "10"))
MAX_ATTEMPTS = int(os.getenv("HVS_MAX_ATTEMPTS", "3"))
ADAPTIVE = os.getenv("HVS_ADAPTIVE", "1") == "1"
ADAPT_ALPHA = float(os.getenv("HVS_ADAPT_ALPHA", "0.5"))
TICK_S = 0.5

log = logging.getLogger("hvs.server")
db: Storage
paused = False
released_at: float | None = None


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
            id=node["id"], zone=node["zone"], perf=node["perf"], bandwidth_mbps=node["bandwidth_mbps"],
            latency_ms=node["latency_ms"], backlog_s=backlog, active_jobs=len(active),
        ))
    return views


def release(job: dict, reason: str, error: str | None = None) -> dict:
    if job["state"] == JobState.RUNNING.value and job["attempts"] >= MAX_ATTEMPTS:
        return db.transition(job["id"], JobState.FAILED, note=reason, error=error)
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
    jobs = [scheduler.JobView(j["id"], j["size_bytes"], j["work_mpx"]) for j in queued]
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
               height: int | None = Form(None, description="высота кадра результата, пиксели")):
    job_id = uuid.uuid4().hex[:12]
    path = DATA_DIR / "input" / f"{job_id}{Path(file.filename or '').suffix}"
    with path.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    params = {"operation": "transcode_h264"} | ({"height": height} if height else {})
    db.add_job(job_id, file.filename or path.name, str(path), path.stat().st_size, params)
    try:
        meta = video.probe(path)
    except video.ProbeError as e:
        return db.transition(job_id, JobState.FAILED, note="метаданные не извлечены", error=str(e))
    return db.transition(
        job_id, JobState.QUEUED, note="метаданные извлечены",
        codec=meta.codec, width=meta.width, height=meta.height, fps=meta.fps,
        duration_s=meta.duration_s, bitrate=meta.bitrate, work_mpx=meta.work_mpx,
    )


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


@app.post("/jobs/{job_id}/result", tags=["Узлы"], summary="Передать результат обработки")
def complete_job(job_id: str, file: UploadFile = File(...), node_id: str = Form(...),
                 transfer_in_s: float = Form(...), processing_s: float = Form(...),
                 transfer_out_s: float = Form(...)):
    job = get_job_or_404(job_id)
    if job["state"] != JobState.RUNNING.value or job["node_id"] != node_id:
        raise HTTPException(409, "задание не выполняется на этом узле")
    out = DATA_DIR / "output" / f"{job_id}.mp4"
    with out.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    job = db.transition(job_id, JobState.DONE, note="результат получен", output_path=str(out),
                        transfer_in_s=transfer_in_s, processing_s=processing_s, transfer_out_s=transfer_out_s)
    if ADAPTIVE and processing_s > 0:
        node = db.get_node(node_id)
        db.set_node_perf(node_id, scheduler.updated_perf(node["perf"], job["work_mpx"] / processing_s, ADAPT_ALPHA))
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
    return FileResponse(job["output_path"], media_type="video/mp4", filename=f"{job_id}.mp4")


class NodeRegistration(BaseModel):
    id: str
    zone: str = Field(description="edge — туманный узел, cloud — облачный")
    cpus: float
    perf: float = Field(gt=0, description="производительность по результатам калибровки, Мпикс/с")
    bandwidth_mbps: float = Field(gt=0, description="пропускная способность канала до узла, Мбит/с")
    latency_ms: float = Field(ge=0, description="задержка канала до узла, мс")


@app.post("/nodes/register", tags=["Узлы"], summary="Регистрация вычислительного узла")
def register_node(body: NodeRegistration):
    return db.register_node(body.id, body.zone, body.cpus, body.perf, body.bandwidth_mbps, body.latency_ms)


@app.post("/nodes/{node_id}/heartbeat", status_code=204, tags=["Узлы"], summary="Сигнал доступности узла")
def heartbeat(node_id: str):
    if not db.touch_node(node_id):
        raise HTTPException(404, "узел не зарегистрирован")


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

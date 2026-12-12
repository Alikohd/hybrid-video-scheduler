import json
import sqlite3
import threading
import time
from pathlib import Path

from .models import STATE_TIMESTAMPS, TRANSITIONS, InvalidTransition, JobState
from .operations import TRANSCODE

SCHEMA = """
CREATE TABLE IF NOT EXISTS nodes (
    id TEXT PRIMARY KEY,
    zone TEXT NOT NULL,
    cpus REAL,
    perf TEXT NOT NULL,
    perf_initial TEXT NOT NULL,
    overhead_s TEXT NOT NULL DEFAULT '{}',
    latency_ms REAL NOT NULL,
    down_mbps REAL NOT NULL,
    up_mbps REAL NOT NULL,
    registered_at REAL NOT NULL,
    last_seen REAL NOT NULL,
    alive INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    input_path TEXT NOT NULL,
    output_path TEXT,
    params TEXT NOT NULL DEFAULT '{}',
    operation TEXT NOT NULL DEFAULT 'transcode_h264',
    parent_id TEXT,
    segment_index INTEGER,
    segment_offset_s REAL,
    state TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    codec TEXT,
    width INTEGER,
    height INTEGER,
    fps REAL,
    duration_s REAL,
    bitrate INTEGER,
    work_mpx REAL,
    work REAL,
    node_id TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    est_transfer_s REAL,
    est_processing_s REAL,
    est_download_s REAL,
    transfer_in_s REAL,
    processing_s REAL,
    transfer_out_s REAL,
    error TEXT,
    split_pending INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    queued_at REAL,
    assigned_at REAL,
    started_at REAL,
    finished_at REAL
);
CREATE INDEX IF NOT EXISTS jobs_state ON jobs(state);
CREATE INDEX IF NOT EXISTS jobs_parent ON jobs(parent_id);
CREATE TABLE IF NOT EXISTS link_samples (
    node_id TEXT NOT NULL,
    ts REAL NOT NULL,
    latency_ms REAL,
    down_mbps REAL,
    up_mbps REAL
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    ts REAL NOT NULL,
    from_state TEXT,
    to_state TEXT NOT NULL,
    node_id TEXT,
    note TEXT
);
"""

ACTIVE_STATES = (JobState.ASSIGNED.value, JobState.RUNNING.value)


def _job(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    job = dict(row)
    job["params"] = json.loads(job["params"])
    return job


def _node(row: sqlite3.Row) -> dict:
    node = dict(row)
    for key in ("perf", "perf_initial", "overhead_s"):
        node[key] = json.loads(node[key])
    return node


class Storage:
    def __init__(self, path: Path):
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(SCHEMA)
        self._lock = threading.RLock()

    def _query(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def _execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._conn.execute(sql, params)

    def add_job(self, job_id: str, filename: str, input_path: str, size_bytes: int, params: dict,
                parent_id: str | None = None, segment_index: int | None = None,
                segment_offset_s: float | None = None) -> dict:
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT INTO jobs (id, filename, input_path, params, operation, parent_id, segment_index,"
                " segment_offset_s, state, size_bytes, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (job_id, filename, input_path, json.dumps(params), params.get("operation", TRANSCODE),
                 parent_id, segment_index, segment_offset_s, JobState.CREATED.value, size_bytes, now),
            )
            self._log(job_id, now, None, JobState.CREATED, None,
                      "файл принят" if parent_id is None else f"сегмент {segment_index} задания {parent_id}")
        return self.get_job(job_id)

    def segments(self, parent_id: str) -> list[dict]:
        rows = self._query("SELECT * FROM jobs WHERE parent_id = ? ORDER BY segment_index", (parent_id,))
        return [_job(r) for r in rows]

    def set_fields(self, job_id: str, **fields) -> None:
        # поля, не связанные со сменой состояния
        with self._lock:
            assignments = ", ".join(f"{name} = ?" for name in fields)
            self._conn.execute(f"UPDATE jobs SET {assignments} WHERE id = ?", (*fields.values(), job_id))

    def get_job(self, job_id: str) -> dict | None:
        rows = self._query("SELECT * FROM jobs WHERE id = ?", (job_id,))
        return _job(rows[0]) if rows else None

    def list_jobs(self, state: JobState | None = None) -> list[dict]:
        if state is None:
            rows = self._query("SELECT * FROM jobs ORDER BY created_at")
        else:
            rows = self._query("SELECT * FROM jobs WHERE state = ? ORDER BY queued_at, created_at", (state.value,))
        return [_job(r) for r in rows]

    def transition(self, job_id: str, to: JobState, note: str | None = None, **fields) -> dict:
        with self._lock:
            job = self.get_job(job_id)
            if job is None:
                raise KeyError(job_id)
            current = JobState(job["state"])
            if to not in TRANSITIONS[current]:
                raise InvalidTransition(f"{current.value} -> {to.value}")
            now = time.time()
            fields["state"] = to.value
            if to in STATE_TIMESTAMPS:
                fields[STATE_TIMESTAMPS[to]] = now
            assignments = ", ".join(f"{name} = ?" for name in fields)
            self._conn.execute(f"UPDATE jobs SET {assignments} WHERE id = ?", (*fields.values(), job_id))
            self._log(job_id, now, current, to, fields.get("node_id", job["node_id"]), note)
            return self.get_job(job_id)

    def start_next_job(self, node_id: str, held: set[str] = frozenset()) -> dict | None:
        with self._lock:
            # held — задания, которые узел уже получил и выполняет; если за ним числится ещё одно,
            # значит ответ на прошлый запрос потерялся в сети, и узлу отдаётся то же задание
            running = self._query("SELECT id FROM jobs WHERE node_id = ? AND state = ? ORDER BY started_at",
                                  (node_id, JobState.RUNNING.value))
            lost = [r["id"] for r in running if r["id"] not in held]
            if lost:
                return self.get_job(lost[0])
            rows = self._query(
                "SELECT id, attempts FROM jobs WHERE node_id = ? AND state = ? ORDER BY assigned_at LIMIT 1",
                (node_id, JobState.ASSIGNED.value),
            )
            if not rows:
                return None
            return self.transition(rows[0]["id"], JobState.RUNNING, attempts=rows[0]["attempts"] + 1)

    def events(self, job_id: str) -> list[dict]:
        rows = self._query("SELECT * FROM events WHERE job_id = ? ORDER BY id", (job_id,))
        return [dict(r) for r in rows]

    def cpu_released_at(self, node_id: str) -> float:
        # окончание обработки последнего выполненного узлом задания: его результат после этого ещё
        # передаётся, но процессор уже занят следующим заданием
        rows = self._query("SELECT MAX(finished_at - COALESCE(transfer_out_s, 0)) AS t FROM jobs"
                           " WHERE node_id = ? AND state = ?", (node_id, JobState.DONE.value))
        return rows[0]["t"] or 0.0

    def active_jobs_of(self, node_id: str) -> list[dict]:
        rows = self._query(
            f"SELECT * FROM jobs WHERE node_id = ? AND state IN ({', '.join('?' * len(ACTIVE_STATES))})",
            (node_id, *ACTIVE_STATES),
        )
        return [_job(r) for r in rows]

    def _log(self, job_id, ts, from_state, to_state, node_id, note):
        self._conn.execute(
            "INSERT INTO events (job_id, ts, from_state, to_state, node_id, note) VALUES (?, ?, ?, ?, ?, ?)",
            (job_id, ts, from_state.value if from_state else None, to_state.value, node_id, note),
        )

    def register_node(self, node_id: str, zone: str, cpus: float, perf: dict[str, float],
                      overhead_s: dict[str, float], latency_ms: float, down_mbps: float, up_mbps: float) -> dict:
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT INTO nodes (id, zone, cpus, perf, perf_initial, overhead_s, latency_ms, down_mbps, up_mbps,"
                " registered_at, last_seen, alive) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)"
                " ON CONFLICT(id) DO UPDATE SET zone = excluded.zone, cpus = excluded.cpus,"
                " perf = excluded.perf, perf_initial = excluded.perf_initial, overhead_s = excluded.overhead_s,"
                " latency_ms = excluded.latency_ms, down_mbps = excluded.down_mbps, up_mbps = excluded.up_mbps,"
                " registered_at = excluded.registered_at, last_seen = excluded.last_seen, alive = 1",
                (node_id, zone, cpus, json.dumps(perf), json.dumps(perf), json.dumps(overhead_s),
                 latency_ms, down_mbps, up_mbps, now, now),
            )
            self._log_link(node_id, now, latency_ms, down_mbps, up_mbps)
        return self.get_node(node_id)

    def update_link(self, node_id: str, latency_ms: float | None = None, down_mbps: float | None = None,
                    up_mbps: float | None = None) -> None:
        fields = {k: v for k, v in (("latency_ms", latency_ms), ("down_mbps", down_mbps), ("up_mbps", up_mbps))
                  if v is not None}
        if not fields:
            return
        with self._lock:
            assignments = ", ".join(f"{name} = ?" for name in fields)
            self._conn.execute(f"UPDATE nodes SET {assignments} WHERE id = ?", (*fields.values(), node_id))
            self._log_link(node_id, time.time(), latency_ms, down_mbps, up_mbps)

    def _log_link(self, node_id, ts, latency_ms, down_mbps, up_mbps):
        self._conn.execute("INSERT INTO link_samples (node_id, ts, latency_ms, down_mbps, up_mbps)"
                           " VALUES (?, ?, ?, ?, ?)", (node_id, ts, latency_ms, down_mbps, up_mbps))

    def link_samples(self, node_id: str) -> list[dict]:
        rows = self._query("SELECT ts, latency_ms, down_mbps, up_mbps FROM link_samples"
                           " WHERE node_id = ? ORDER BY ts", (node_id,))
        return [dict(r) for r in rows]

    def touch_node(self, node_id: str) -> bool:
        cur = self._execute("UPDATE nodes SET last_seen = ?, alive = 1 WHERE id = ?", (time.time(), node_id))
        return cur.rowcount > 0

    def get_node(self, node_id: str) -> dict | None:
        rows = self._query("SELECT * FROM nodes WHERE id = ?", (node_id,))
        return _node(rows[0]) if rows else None

    def list_nodes(self, alive_only: bool = False) -> list[dict]:
        sql = "SELECT * FROM nodes" + (" WHERE alive = 1" if alive_only else "") + " ORDER BY id"
        return [_node(r) for r in self._query(sql)]

    def set_node_perf(self, node_id: str, operation: str, value: float) -> None:
        with self._lock:
            perf = self.get_node(node_id)["perf"] | {operation: value}
            self._conn.execute("UPDATE nodes SET perf = ? WHERE id = ?", (json.dumps(perf), node_id))

    def expire_nodes(self, deadline: float) -> list[str]:
        with self._lock:
            ids = [r["id"] for r in self._query(
                "SELECT id FROM nodes WHERE alive = 1 AND last_seen < ?", (deadline,))]
            self._conn.executemany("UPDATE nodes SET alive = 0 WHERE id = ?", [(i,) for i in ids])
            return ids

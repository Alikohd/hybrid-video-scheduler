"""Сравнение стратегий распределения на тестовом пакете видео.

    python -m tools.experiment --samples samples108 --out results/heuristics_108 --repeats 3

Вариант — имя стратегии, к которому можно добавить параметры сервера: ect+HVS_ADAPT_LINK=0.
Прерванную серию можно продолжить той же командой: выполненные прогоны берутся из raw/.
"""
import argparse
import csv
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from statistics import mean, stdev

import httpx

from tools.submit import submit, wait

STRATEGIES = ["round_robin", "least_loaded", "ect", "min_min", "max_min", "heft"]


def compose(*args: str, env: dict | None = None) -> None:
    subprocess.run(["docker", "compose", *args], check=True, capture_output=True,
                   env={**os.environ, **(env or {})})


def wait_nodes(client: httpx.Client, count: int, timeout_s: float = 120) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            if len(client.get("/nodes").json()) >= count:
                return
        except (httpx.HTTPError, ValueError):  # сервер ещё запускается
            pass
        time.sleep(1)
    raise TimeoutError("узлы не зарегистрировались")


def variant_env(variant: str) -> dict:
    strategy, _, extra = variant.partition("+")
    return {"HVS_STRATEGY": strategy} | dict(kv.split("=", 1) for kv in extra.split(",") if kv)


def shape(dev: str, rate: str | None) -> None:
    # ограничение исходящего канала площадки: так моделируется ухудшение канала до облака
    cmd = ["tc", "qdisc", "replace", "dev", dev, "root", "tbf", "rate", rate, "burst", "64kb", "latency", "100ms"] \
        if rate else ["tc", "qdisc", "del", "dev", dev, "root"]
    subprocess.run(cmd, capture_output=True)


def run_once(variant: str, files: list[Path], args, log_path: Path) -> dict:
    compose("down", "-v")
    compose("up", "-d", env=variant_env(variant))
    timer = None
    try:
        with httpx.Client(base_url=args.server, timeout=120) as client:
            wait_nodes(client, args.nodes)
            # пакет ставится в очередь целиком и только потом отдаётся планировщику
            client.post("/scheduler/pause").raise_for_status()
            ids = submit(client, files, operations=args.operations)
            client.post("/scheduler/resume").raise_for_status()
            if args.shape_after is not None:
                timer = threading.Timer(args.shape_after, shape, (args.shape_dev, args.shape_rate))
                timer.start()
            wait(client, ids, timeout_s=args.timeout, verbose=False)
            nodes = client.get("/nodes").json()
            # вместе с поставленными заданиями сохраняются и сегменты длинных видео
            jobs = client.get("/jobs").json()
            return {"strategy": variant, "jobs": jobs, "nodes": nodes, "stats": client.get("/stats").json(),
                    "links": {n["id"]: client.get(f"/nodes/{n['id']}/link").json() for n in nodes}}
    finally:
        if timer is not None:
            timer.cancel()
            shape(args.shape_dev, None)
        logs = subprocess.run(["docker", "compose", "logs", "--no-color"], capture_output=True, text=True)
        log_path.write_text(logs.stdout + logs.stderr)


def is_valid(result: dict) -> bool:
    return (all(n["alive"] for n in result["nodes"])
            and all(j["state"] == "DONE" for j in result["jobs"])
            and all(j["attempts"] == 1 for j in result["jobs"] if j["node_id"]))


def row(strategy: str, repeat: int, stats: dict) -> dict:
    r = {"strategy": strategy, "repeat": repeat,
         "makespan_s": round(stats["makespan_s"], 2),
         "mean_turnaround_s": round(stats["mean_turnaround_s"], 2),
         "estimate_error": round(stats.get("processing_estimate_error", 0), 3)}
    by_op = stats.get("processing_estimate_error_by_op", {})
    if len(by_op) > 1:
        r |= {f"estimate_error_{op}": round(err, 3) for op, err in sorted(by_op.items())}
    for node, n in sorted(stats["nodes"].items()):
        r[f"{node}_jobs"] = n["jobs"]
        r[f"{node}_util"] = round(n["utilization"], 3)
        if len(by_op) > 1:
            r |= {f"{node}_{op}": count for op, count in sorted(n.get("jobs_by_op", {}).items())}
    return r


def save_summary(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def code_version() -> dict:
    def out(*cmd: str) -> str:
        return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
    return {"commit": out("git", "rev-parse", "--short", "HEAD"),
            "dirty": bool(out("git", "status", "--porcelain", "--untracked-files=no")),
            "image": out("docker", "image", "inspect", "hvs:local", "--format", "{{.Id}}")[:19]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", type=Path, default=Path("samples"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--strategies", nargs="+", default=STRATEGIES)
    parser.add_argument("--operations", nargs="+", help="операции, чередующиеся по файлам пакета")
    parser.add_argument("--nodes", type=int, default=3, help="сколько узлов дождаться перед постановкой пакета")
    parser.add_argument("--timeout", type=float, default=7200, help="предельная длительность прогона, с")
    parser.add_argument("--shape-after", type=float, help="через сколько секунд после постановки пакета "
                                                         "ограничить исходящий канал площадки (нужен tc и root)")
    parser.add_argument("--shape-rate", default="20mbit", help="пропускная способность после ограничения")
    parser.add_argument("--shape-dev", default="eth0", help="сетевой интерфейс площадки")
    parser.add_argument("--server", default="http://localhost:8000")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    files = sorted(args.samples.glob("*.mp4"))
    raw = args.out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    compose("build")
    version = code_version()
    print(f"пакет: {len(files)} видео из {args.samples}, версия: {version}", flush=True)

    rows = []
    for repeat in range(1, args.repeats + 1):
        for strategy in args.strategies:
            result = None
            for attempt in range(1, 4):
                name = f"{strategy}_{repeat}_try{attempt}"
                path = raw / f"{name}.json"
                if path.exists():
                    result = json.loads(path.read_text())
                else:
                    try:
                        result = run_once(strategy, files, args, raw / f"{name}.log")
                    except (TimeoutError, httpx.HTTPError) as e:
                        print(f"прогон {name} прерван: {e}", flush=True)
                        result = None
                        continue
                    result["version"] = version
                    path.write_text(json.dumps(result, ensure_ascii=False, indent=1))
                if is_valid(result):
                    break
                print(f"прогон {name} недействителен (сбой узла), повтор", flush=True)
            if result is None or not is_valid(result):
                print(f"прогон {strategy}_{repeat} пропущен: нет действительной попытки", flush=True)
                continue
            rows.append(row(strategy, repeat, result["stats"]))
            save_summary(args.out / "summary.csv", rows)
            print(time.strftime("%H:%M"), json.dumps(rows[-1], ensure_ascii=False), flush=True)
    compose("down", "-v")

    print(f"\n{'Стратегия':14} {'Время пакета, с':>18} {'Ср. время задания, с':>22}")
    for strategy in args.strategies:
        ms = [r["makespan_s"] for r in rows if r["strategy"] == strategy]
        ta = [r["mean_turnaround_s"] for r in rows if r["strategy"] == strategy]
        if not ms:
            continue
        sd = lambda xs: stdev(xs) if len(xs) > 1 else 0.0
        print(f"{strategy:14} {mean(ms):10.1f} ± {sd(ms):5.1f} {mean(ta):14.1f} ± {sd(ta):5.1f}")


if __name__ == "__main__":
    main()

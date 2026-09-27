"""Сравнение стратегий распределения на тестовом пакете видео.

    python -m tools.experiment --repeats 3
"""
import argparse
import csv
import json
import os
import subprocess
import time
from pathlib import Path
from statistics import mean, stdev

import httpx

from tools.submit import submit, wait

STRATEGIES = ["round_robin", "least_loaded", "ect"]
NODES = ["cloud-1", "edge-1", "edge-2"]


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


def run_once(strategy: str, files: list[Path], server: str, log_path: Path) -> dict:
    compose("down", "-v")
    compose("up", "-d", env={"HVS_STRATEGY": strategy})
    try:
        with httpx.Client(base_url=server, timeout=120) as client:
            wait_nodes(client, len(NODES))
            ids = submit(client, files)
            jobs = wait(client, ids, verbose=False)
            return {"strategy": strategy, "jobs": jobs,
                    "nodes": client.get("/nodes").json(), "stats": client.get("/stats").json()}
    finally:
        logs = subprocess.run(["docker", "compose", "logs", "--no-color"], capture_output=True, text=True)
        log_path.write_text(logs.stdout + logs.stderr)


def is_valid(result: dict) -> bool:
    return (all(n["alive"] for n in result["nodes"])
            and all(j["state"] == "DONE" and j["attempts"] == 1 for j in result["jobs"]))


def row(strategy: str, repeat: int, stats: dict) -> dict:
    r = {"strategy": strategy, "repeat": repeat,
         "makespan_s": round(stats["makespan_s"], 2),
         "mean_turnaround_s": round(stats["mean_turnaround_s"], 2),
         "estimate_error": round(stats.get("processing_estimate_error", 0), 3)}
    for node in NODES:
        n = stats["nodes"][node]
        r[f"{node}_jobs"] = n["jobs"]
        r[f"{node}_util"] = round(n["utilization"], 3)
    return r


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=Path("samples"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--strategies", nargs="+", default=STRATEGIES)
    parser.add_argument("--server", default="http://localhost:8000")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    files = sorted(args.samples.glob("*.mp4"))
    (args.out / "raw").mkdir(parents=True, exist_ok=True)
    rows = []
    for repeat in range(1, args.repeats + 1):
        for strategy in args.strategies:
            for attempt in range(1, 4):
                name = f"{strategy}_{repeat}_try{attempt}"
                result = run_once(strategy, files, args.server, args.out / "raw" / f"{name}.log")
                (args.out / "raw" / f"{name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
                if is_valid(result):
                    break
                print(f"прогон {name} недействителен (сбой узла), повтор", flush=True)
            rows.append(row(strategy, repeat, result["stats"]))
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    compose("down", "-v")

    with (args.out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'Стратегия':14} {'Время пакета, с':>18} {'Ср. время задания, с':>22}")
    for strategy in args.strategies:
        ms = [r["makespan_s"] for r in rows if r["strategy"] == strategy]
        ta = [r["mean_turnaround_s"] for r in rows if r["strategy"] == strategy]
        sd = lambda xs: stdev(xs) if len(xs) > 1 else 0.0
        print(f"{strategy:14} {mean(ms):10.1f} ± {sd(ms):5.1f} {mean(ta):14.1f} ± {sd(ta):5.1f}")


if __name__ == "__main__":
    main()

"""Постановка видеофайлов на обработку и отслеживание выполнения.

    python -m tools.submit samples/*.mp4 --wait
"""
import argparse
import time
from pathlib import Path

import httpx

TERMINAL = ("DONE", "FAILED")


def submit(client: httpx.Client, paths: list[Path], height: int | None = None,
           operations: list[str] | None = None) -> list[str]:
    ids = []
    for i, path in enumerate(paths):
        data = {"height": str(height)} if height else {}
        if operations:
            # если операций несколько, они чередуются по файлам пакета
            data["operation"] = operations[i % len(operations)]
        with path.open("rb") as f:
            r = client.post("/jobs", files={"file": (path.name, f, "video/mp4")}, data=data or None)
        r.raise_for_status()
        ids.append(r.json()["id"])
    return ids


def wait(client: httpx.Client, ids: list[str], timeout_s: float = 1800, verbose: bool = True) -> list[dict]:
    deadline = time.monotonic() + timeout_s
    wanted = set(ids)
    while True:
        jobs = [j for j in client.get("/jobs").json() if j["id"] in wanted]
        counts = {s: sum(j["state"] == s for j in jobs) for s in ("QUEUED", "ASSIGNED", "RUNNING", *TERMINAL)}
        if verbose:
            print("\r" + "  ".join(f"{s}: {n}" for s, n in counts.items()), end="", flush=True)
        if all(j["state"] in TERMINAL for j in jobs):
            if verbose:
                print()
            return jobs
        if time.monotonic() > deadline:
            raise TimeoutError("задания не завершились за отведённое время")
        time.sleep(1)


def print_table(jobs: list[dict]) -> None:
    print(f"{'Файл':22} {'Операция':15} {'Состояние':9} {'Узел':8} {'Мпикс':>7} "
          f"{'Передача':>9} {'Обработка':>10} {'Возврат':>8}")
    for j in jobs:
        cells = [f"{j[k]:.1f}" if j[k] is not None else "-"
                 for k in ("work_mpx", "transfer_in_s", "processing_s", "transfer_out_s")]
        print(f"{j['filename']:22} {j['operation']:15} {j['state']:9} {j['node_id'] or '-':8} "
              f"{cells[0]:>7} {cells[1]:>9} {cells[2]:>10} {cells[3]:>8}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--server", default="http://localhost:8000")
    parser.add_argument("--height", type=int, help="высота кадра результата")
    parser.add_argument("--operation", nargs="+", help="операция или несколько операций, чередующихся по файлам")
    parser.add_argument("--wait", action="store_true", help="дождаться завершения всех заданий")
    args = parser.parse_args()

    with httpx.Client(base_url=args.server, timeout=120) as client:
        ids = submit(client, args.files, args.height, args.operation)
        print(f"поставлено заданий: {len(ids)}")
        if args.wait:
            print_table(wait(client, ids))


if __name__ == "__main__":
    main()

from statistics import mean


def summarize(jobs: list[dict], nodes: list[dict], start: float | None = None) -> dict:
    # время пакета и заданий считается по поставленным заданиям, загрузка узлов и точность
    # прогноза — по тому, что выполнялось на узлах: обычным заданиям и сегментам длинных видео
    submitted = [j for j in jobs if not j.get("parent_id")]
    executed = [j for j in jobs if j["state"] == "DONE" and j["node_id"]]
    by_state: dict[str, int] = {}
    for job in submitted:
        by_state[job["state"]] = by_state.get(job["state"], 0) + 1
    result: dict = {"jobs": len(submitted), "segments": len(jobs) - len(submitted), "by_state": by_state}

    finished = [j for j in submitted if j["finished_at"]]
    if not finished:
        return result
    done = [j for j in finished if j["state"] == "DONE"]
    # время обработки пакета: от поступления первого задания (или снятия паузы, если пакет
    # ставился в очередь целиком) до завершения последнего
    if start is None:
        start = min(j["created_at"] for j in submitted)
    makespan = max(j["finished_at"] for j in finished) - start
    result["makespan_s"] = makespan
    if done:
        result["mean_turnaround_s"] = mean(j["finished_at"] - max(j["created_at"], start) for j in done)
        errors: dict[str, list[float]] = {}
        for j in executed:
            if j["est_processing_s"] and j["processing_s"]:
                errors.setdefault(j["operation"], []).append(
                    abs(j["est_processing_s"] - j["processing_s"]) / j["processing_s"])
        if errors:
            result["processing_estimate_error"] = mean(e for errs in errors.values() for e in errs)
            result["processing_estimate_error_by_op"] = {op: mean(errs) for op, errs in errors.items()}

    per_node = {n["id"]: {"zone": n["zone"], "perf_initial": n["perf_initial"], "perf": n["perf"],
                          "jobs": 0, "jobs_by_op": {}, "work_mpx": 0.0, "busy_s": 0.0, "processing_s": 0.0}
                for n in nodes}
    for job in executed:
        stats = per_node[job["node_id"]]
        stats["jobs"] += 1
        stats["jobs_by_op"][job["operation"]] = stats["jobs_by_op"].get(job["operation"], 0) + 1
        stats["work_mpx"] += job["work_mpx"]
        stats["busy_s"] += job["transfer_in_s"] + job["processing_s"] + job["transfer_out_s"]
        stats["processing_s"] += job["processing_s"]
    for stats in per_node.values():
        # при конвейерной загрузке передача и обработка перекрываются, поэтому загрузка узла по передачам
        # и обработке может превышать 1; загрузка процессора считается только по обработке
        stats["utilization"] = stats["busy_s"] / makespan if makespan else 0.0
        stats["cpu_utilization"] = stats["processing_s"] / makespan if makespan else 0.0
    result["nodes"] = per_node
    return result

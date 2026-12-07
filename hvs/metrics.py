from statistics import mean


def summarize(jobs: list[dict], nodes: list[dict], start: float | None = None) -> dict:
    by_state: dict[str, int] = {}
    for job in jobs:
        by_state[job["state"]] = by_state.get(job["state"], 0) + 1
    result: dict = {"jobs": len(jobs), "by_state": by_state}

    finished = [j for j in jobs if j["finished_at"]]
    if not finished:
        return result
    done = [j for j in finished if j["state"] == "DONE"]
    # время обработки пакета: от поступления первого задания (или снятия паузы, если пакет
    # ставился в очередь целиком) до завершения последнего
    if start is None:
        start = min(j["created_at"] for j in jobs)
    makespan = max(j["finished_at"] for j in finished) - start
    result["makespan_s"] = makespan
    if done:
        result["mean_turnaround_s"] = mean(j["finished_at"] - max(j["created_at"], start) for j in done)
        errors = [abs(j["est_processing_s"] - j["processing_s"]) / j["processing_s"]
                  for j in done if j["est_processing_s"] and j["processing_s"]]
        if errors:
            result["processing_estimate_error"] = mean(errors)

    per_node = {n["id"]: {"zone": n["zone"], "perf_initial": n["perf_initial"], "perf": n["perf"],
                          "jobs": 0, "work_mpx": 0.0, "busy_s": 0.0} for n in nodes}
    for job in done:
        stats = per_node[job["node_id"]]
        stats["jobs"] += 1
        stats["work_mpx"] += job["work_mpx"]
        stats["busy_s"] += job["transfer_in_s"] + job["processing_s"] + job["transfer_out_s"]
    for stats in per_node.values():
        stats["utilization"] = stats["busy_s"] / makespan if makespan else 0.0
    result["nodes"] = per_node
    return result

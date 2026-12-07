import pytest

from hvs import scheduler
from hvs.models import InvalidTransition, JobState
from hvs.scheduler import JobView, NodeView
from hvs.storage import Storage


def nodes():
    return [
        NodeView("cloud-1", "cloud", perf=100, bandwidth_mbps=20, latency_ms=60),
        NodeView("edge-1", "edge", perf=10, bandwidth_mbps=100, latency_ms=5),
    ]


def test_estimate_accounts_for_transfer_and_processing():
    job = JobView("j", size_bytes=10_000_000, work_mpx=500)
    est = scheduler.estimate(job, nodes()[0])
    assert est.processing_s == pytest.approx(5.0)
    assert est.transfer_s == pytest.approx(0.12 + (1 + scheduler.OUTPUT_RATIO) * 4.0)


def test_ect_sends_heavy_job_to_fast_node_and_light_job_to_near_node():
    heavy = JobView("heavy", size_bytes=20_000_000, work_mpx=1000)
    light = JobView("light", size_bytes=1_000_000, work_mpx=2)
    strategy = scheduler.EarliestCompletion()
    assert strategy.choose(heavy, nodes(), queue_depth=2).id == "cloud-1"
    assert strategy.choose(light, nodes(), queue_depth=2).id == "edge-1"


def test_ect_defers_job_when_best_node_is_full_and_reserves_its_time():
    busy_cloud, edge = nodes()
    busy_cloud.active_jobs, busy_cloud.backlog_s = 2, 20.0
    jobs = [JobView(f"j{i}", size_bytes=5_000_000, work_mpx=300) for i in range(3)]
    plan = scheduler.plan(jobs, [busy_cloud, edge], scheduler.EarliestCompletion(), queue_depth=2)
    assert [(a.job_id, a.node_id) for a in plan] == [("j1", "edge-1")]


def test_round_robin_ignores_queue_depth():
    jobs = [JobView(f"j{i}", 1, 1) for i in range(5)]
    plan = scheduler.plan(jobs, nodes(), scheduler.RoundRobin(), queue_depth=1)
    assert [a.node_id for a in plan] == ["cloud-1", "edge-1", "cloud-1", "edge-1", "cloud-1"]


def test_least_loaded_respects_queue_depth():
    jobs = [JobView(f"j{i}", 1, 1) for i in range(5)]
    plan = scheduler.plan(jobs, nodes(), scheduler.LeastLoaded(), queue_depth=2)
    assert len(plan) == 4


def equal_nodes():
    return [NodeView(f"n{i}", "edge", perf=10, bandwidth_mbps=100, latency_ms=0) for i in (1, 2)]


# задания на 1, 2, 3 и 4 с обработки, порядок в очереди перемешан
BATCH = [JobView(f"j{w}", size_bytes=1, work_mpx=w) for w in (20, 40, 10, 30)]


def test_min_min_dispatches_shortest_jobs_first():
    plan = scheduler.plan(BATCH, equal_nodes(), scheduler.MinMin(), queue_depth=1)
    assert [(a.job_id, a.node_id) for a in plan] == [("j10", "n1"), ("j20", "n2")]


def test_max_min_dispatches_longest_jobs_first():
    plan = scheduler.plan(BATCH, equal_nodes(), scheduler.MaxMin(), queue_depth=1)
    assert [(a.job_id, a.node_id) for a in plan] == [("j40", "n1"), ("j30", "n2")]


def test_heft_orders_jobs_by_mean_cost():
    strategy = scheduler.Heft()
    assert [j.id for j in strategy.order(BATCH, equal_nodes())] == ["j40", "j30", "j20", "j10"]
    plan = scheduler.plan(BATCH, equal_nodes(), strategy, queue_depth=1)
    assert [(a.job_id, a.node_id) for a in plan] == [("j40", "n1"), ("j30", "n2")]


def test_ect_keeps_queue_order():
    plan = scheduler.plan(BATCH, equal_nodes(), scheduler.EarliestCompletion(), queue_depth=1)
    assert [(a.job_id, a.node_id) for a in plan] == [("j20", "n1"), ("j40", "n2")]


def test_updated_perf_moves_towards_observation():
    assert scheduler.updated_perf(10, 20, alpha=0.5) == pytest.approx(15)


def test_lifecycle_rejects_invalid_transition(tmp_path):
    db = Storage(tmp_path / "db.sqlite3")
    db.add_job("j1", "a.mp4", "/tmp/a.mp4", 100, {})
    with pytest.raises(InvalidTransition):
        db.transition("j1", JobState.RUNNING)
    db.transition("j1", JobState.QUEUED)
    db.transition("j1", JobState.ASSIGNED, node_id="edge-1")
    job = db.start_next_job("edge-1")
    assert job["state"] == "RUNNING" and job["attempts"] == 1
    assert [e["to_state"] for e in db.events("j1")] == ["CREATED", "QUEUED", "ASSIGNED", "RUNNING"]

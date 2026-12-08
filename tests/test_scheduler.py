import pytest

from hvs import scheduler
from hvs.models import InvalidTransition, JobState
from hvs.operations import DETECT, OPERATIONS, TRANSCODE
from hvs.scheduler import JobView, NodeView
from hvs.storage import Storage


def nodes():
    return [
        NodeView("cloud-1", "cloud", perf={TRANSCODE: 100, DETECT: 60}, latency_ms=60, down_mbps=20, up_mbps=20),
        NodeView("edge-1", "edge", perf={TRANSCODE: 10, DETECT: 20}, latency_ms=5, down_mbps=100, up_mbps=100),
    ]


def test_estimate_accounts_for_transfer_and_processing():
    job = JobView("j", size_bytes=10_000_000, work_mpx=500)
    est = scheduler.estimate(job, nodes()[0])
    assert est.processing_s == pytest.approx(5.0)
    assert est.transfer_s == pytest.approx(0.12 + (1 + OPERATIONS[TRANSCODE].output_ratio) * 4.0)


def test_estimate_depends_on_operation():
    # 1080p, 20 с: 1037 Мпикс, при детекции 5 кадров в секунду — 100 кадров, результат почти не передаётся
    job = JobView("j", size_bytes=20_000_000, work_mpx=1037, operation=DETECT, work=100)
    est = scheduler.estimate(job, nodes()[1])
    assert est.processing_s == pytest.approx(100 / 20)
    assert est.transfer_s == pytest.approx(0.01 + 1.6)


def test_operation_aware_ect_keeps_light_detection_near_the_source():
    job = JobView("j", size_bytes=20_000_000, work_mpx=1037, operation=DETECT, work=100)
    assert scheduler.EarliestCompletion().choose(job, nodes(), queue_depth=2).id == "edge-1"
    # модель прошлого семестра считает задание тяжёлым перекодированием и отправляет его в облако
    assert scheduler.BlindEarliestCompletion().choose(job, nodes(), queue_depth=2).id == "cloud-1"


def test_estimate_uses_separate_bandwidth_for_input_and_result():
    node = NodeView("cloud-1", "cloud", perf={TRANSCODE: 100}, latency_ms=0, down_mbps=80, up_mbps=8)
    est = scheduler.estimate(JobView("j", size_bytes=10_000_000, work_mpx=500), node)
    assert est.transfer_s == pytest.approx(1.0 + OPERATIONS[TRANSCODE].output_ratio * 10.0)


def test_operation_overhead_is_added_to_processing_but_ignored_by_blind_ect():
    node = NodeView("edge-1", "edge", perf={TRANSCODE: 10}, latency_ms=0, down_mbps=100, up_mbps=100,
                    overhead_s={TRANSCODE: 0.3})
    job = JobView("j", size_bytes=1, work_mpx=20)
    assert scheduler.estimate(job, node).processing_s == pytest.approx(2.3)
    assert scheduler.BlindEarliestCompletion().estimate(job, node).processing_s == pytest.approx(2.0)


def test_observed_perf_excludes_overhead():
    assert scheduler.observed_perf(work=20, processing_s=2.3, overhead_s=0.3) == pytest.approx(10)
    assert scheduler.observed_perf(work=20, processing_s=0.2, overhead_s=0.3) == pytest.approx(1000)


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
    return [NodeView(f"n{i}", "edge", perf={TRANSCODE: 10}, latency_ms=0, down_mbps=100, up_mbps=100) for i in (1, 2)]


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


def test_pipelined_node_overlaps_download_with_processing():
    node = NodeView("cloud-1", "cloud", perf={TRANSCODE: 100}, latency_ms=0, down_mbps=80, up_mbps=80,
                    backlog_s=10.0, link_backlog_s=0.0)
    job = JobView("j", size_bytes=10_000_000, work_mpx=500)  # загрузка 1 с, обработка 5 с
    est = scheduler.estimate(job, node)
    assert est.download_s == pytest.approx(1.0)
    # без конвейера загрузка ждёт освобождения узла, с конвейером идёт во время обработки предыдущего задания
    assert scheduler.completion(est, node) == pytest.approx(10 + est.total_s)
    pipelined = NodeView(**{**node.__dict__, "pipelined": True})
    assert scheduler.completion(est, pipelined) == pytest.approx(10 + 5 + est.upload_s)
    scheduler.reserve(est, pipelined)
    assert (pipelined.backlog_s, pipelined.link_backlog_s) == (pytest.approx(15), pytest.approx(1))


def test_single_long_video_is_worth_splitting_but_large_batch_is_not():
    views = [
        NodeView("cloud-1", "cloud", perf={TRANSCODE: 120}, latency_ms=50, down_mbps=200, up_mbps=200, pipelined=True),
        NodeView("edge-1", "edge", perf={TRANSCODE: 13}, latency_ms=5, down_mbps=100, up_mbps=100, pipelined=True),
        NodeView("edge-2", "edge", perf={TRANSCODE: 28}, latency_ms=5, down_mbps=100, up_mbps=100, pipelined=True),
    ]
    long = JobView("long", size_bytes=120_000_000, work_mpx=6220)  # 1080p, 120 с
    strategy = scheduler.EarliestCompletion()
    assert scheduler.split_gain(long, 120, 10, [long], views, strategy) > 0.2
    # в начале большой очереди длинное видео узлы успевают уравновесить короткими заданиями,
    # а в конце оно задержало бы весь пакет
    short = [JobView(f"s{i}", size_bytes=10_000_000, work_mpx=518) for i in range(60)]
    assert scheduler.split_gain(long, 120, 10, [long] + short, views, strategy) < 0.05
    assert scheduler.split_gain(long, 120, 10, short + [long], views, strategy) > 0.05


def test_segment_views_divide_job_evenly():
    parts = scheduler.segment_views(JobView("j", 100, 60.0, DETECT, 30.0), duration_s=60, segment_s=10)
    assert len(parts) == 6 and sum(p.work for p in parts) == pytest.approx(30)

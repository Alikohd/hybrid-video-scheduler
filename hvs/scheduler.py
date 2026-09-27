from dataclasses import dataclass, replace

# размер результата относительно исходного файла
OUTPUT_RATIO = 1.2


@dataclass
class NodeView:
    id: str
    zone: str
    perf: float  # Мпикс/с
    bandwidth_mbps: float
    latency_ms: float
    backlog_s: float = 0.0
    active_jobs: int = 0


@dataclass(frozen=True)
class JobView:
    id: str
    size_bytes: int
    work_mpx: float


@dataclass(frozen=True)
class Estimate:
    transfer_s: float
    processing_s: float

    @property
    def total_s(self) -> float:
        return self.transfer_s + self.processing_s


@dataclass(frozen=True)
class Assignment:
    job_id: str
    node_id: str
    estimate: Estimate
    expected_finish_s: float


def estimate(job: JobView, node: NodeView) -> Estimate:
    transfer = (2 * node.latency_ms / 1000
                + (1 + OUTPUT_RATIO) * job.size_bytes * 8 / (node.bandwidth_mbps * 1e6))
    return Estimate(transfer_s=transfer, processing_s=job.work_mpx / node.perf)


def completion_time(job: JobView, node: NodeView) -> float:
    return node.backlog_s + estimate(job, node).total_s


class RoundRobin:
    name = "round_robin"
    static = True

    def __init__(self):
        self._next = 0

    def choose(self, job: JobView, nodes: list[NodeView], queue_depth: int) -> NodeView | None:
        ordered = sorted(nodes, key=lambda n: n.id)
        node = ordered[self._next % len(ordered)]
        self._next += 1
        return node


class LeastLoaded:
    name = "least_loaded"
    static = False

    def choose(self, job: JobView, nodes: list[NodeView], queue_depth: int) -> NodeView | None:
        free = [n for n in nodes if n.active_jobs < queue_depth]
        return min(free, key=lambda n: (n.active_jobs, n.id), default=None)


class EarliestCompletion:
    name = "ect"
    static = False

    def choose(self, job: JobView, nodes: list[NodeView], queue_depth: int) -> NodeView | None:
        return min(nodes, key=lambda n: (completion_time(job, n), n.id), default=None)


STRATEGIES = {cls.name: cls for cls in (RoundRobin, LeastLoaded, EarliestCompletion)}


def make_strategy(name: str):
    try:
        return STRATEGIES[name]()
    except KeyError:
        raise ValueError(f"неизвестная стратегия {name!r}, доступны: {', '.join(STRATEGIES)}") from None


def plan(jobs: list[JobView], nodes: list[NodeView], strategy, queue_depth: int) -> list[Assignment]:
    local = [replace(n) for n in nodes]
    if not local:
        return []
    result = []
    for job in jobs:
        node = strategy.choose(job, local, queue_depth)
        if node is None:
            continue
        est = estimate(job, node)
        if strategy.static or node.active_jobs < queue_depth:
            result.append(Assignment(job.id, node.id, est, node.backlog_s + est.total_s))
            node.active_jobs += 1
        node.backlog_s += est.total_s
    return result


def updated_perf(current: float, observed: float, alpha: float) -> float:
    return alpha * observed + (1 - alpha) * current

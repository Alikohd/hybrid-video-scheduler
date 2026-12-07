from dataclasses import dataclass, replace
from statistics import mean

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


def best_node(job: JobView, nodes: list[NodeView]) -> NodeView | None:
    return min(nodes, key=lambda n: (completion_time(job, n), n.id), default=None)


class Strategy:
    static = False

    def order(self, jobs: list[JobView], nodes: list[NodeView]) -> list[JobView]:
        return list(jobs)

    def select(self, pending: list[JobView], nodes: list[NodeView],
               queue_depth: int) -> tuple[JobView, NodeView | None]:
        # по умолчанию задания берутся в порядке очереди, а узел выбирает choose()
        return pending[0], self.choose(pending[0], nodes, queue_depth)


class RoundRobin(Strategy):
    name = "round_robin"
    static = True

    def __init__(self):
        self._next = 0

    def choose(self, job: JobView, nodes: list[NodeView], queue_depth: int) -> NodeView | None:
        ordered = sorted(nodes, key=lambda n: n.id)
        node = ordered[self._next % len(ordered)]
        self._next += 1
        return node


class LeastLoaded(Strategy):
    name = "least_loaded"

    def choose(self, job: JobView, nodes: list[NodeView], queue_depth: int) -> NodeView | None:
        free = [n for n in nodes if n.active_jobs < queue_depth]
        return min(free, key=lambda n: (n.active_jobs, n.id), default=None)


class EarliestCompletion(Strategy):
    name = "ect"

    def choose(self, job: JobView, nodes: list[NodeView], queue_depth: int) -> NodeView | None:
        return best_node(job, nodes)


class Heft(EarliestCompletion):
    # для независимых заданий ранг HEFT — средняя по узлам стоимость выполнения,
    # задания с большим рангом распределяются раньше
    name = "heft"

    def order(self, jobs: list[JobView], nodes: list[NodeView]) -> list[JobView]:
        return sorted(jobs, key=lambda j: -mean(estimate(j, n).total_s for n in nodes))


class MinMin(Strategy):
    # на каждом шаге для всех заданий очереди ищется узел с минимальным временем завершения,
    # назначается задание с наименьшим (Min-Min) или наибольшим (Max-Min) из этих времён
    name = "min_min"
    largest = False

    def select(self, pending: list[JobView], nodes: list[NodeView],
               queue_depth: int) -> tuple[JobView, NodeView | None]:
        options = [(job, best_node(job, nodes)) for job in pending]
        pick = max if self.largest else min
        return pick(options, key=lambda o: completion_time(*o))


class MaxMin(MinMin):
    name = "max_min"
    largest = True


STRATEGIES = {cls.name: cls for cls in (RoundRobin, LeastLoaded, EarliestCompletion, MinMin, MaxMin, Heft)}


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
    pending = strategy.order(jobs, local)
    while pending:
        job, node = strategy.select(pending, local, queue_depth)
        pending.remove(job)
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

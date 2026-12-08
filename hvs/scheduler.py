from dataclasses import dataclass, field, replace
from statistics import mean

from .operations import OPERATIONS, TRANSCODE


@dataclass
class NodeView:
    id: str
    zone: str
    perf: dict[str, float]  # производительность по операциям: Мпикс/с или кадр/с
    latency_ms: float
    down_mbps: float  # канал с сервера на узел: исходные файлы
    up_mbps: float  # канал с узла на сервер: результаты
    backlog_s: float = 0.0  # ожидаемое время до освобождения узла (при конвейере — его процессора)
    active_jobs: int = 0
    overhead_s: dict[str, float] = field(default_factory=dict)  # постоянные затраты на запуск операции
    # агент загружает файл следующего задания, пока обрабатывает текущее
    pipelined: bool = False
    link_backlog_s: float = 0.0  # ожидаемое время до окончания уже начатых загрузок


@dataclass(frozen=True)
class JobView:
    id: str
    size_bytes: int
    work_mpx: float
    operation: str = TRANSCODE
    work: float | None = None  # объём работы в единицах операции, если это не мегапиксели

    @property
    def volume(self) -> float:
        return self.work_mpx if self.work is None else self.work


@dataclass(frozen=True)
class Estimate:
    transfer_s: float  # загрузка исходного файла и возврат результата
    processing_s: float
    download_s: float = 0.0  # часть transfer_s, приходящаяся на загрузку исходного файла

    @property
    def total_s(self) -> float:
        return self.transfer_s + self.processing_s

    @property
    def upload_s(self) -> float:
        return self.transfer_s - self.download_s


@dataclass(frozen=True)
class Assignment:
    job_id: str
    node_id: str
    estimate: Estimate
    expected_finish_s: float


def estimate(job: JobView, node: NodeView) -> Estimate:
    bits_in = job.size_bytes * 8
    bits_out = OPERATIONS[job.operation].output_ratio * bits_in
    download = 2 * node.latency_ms / 1000 + bits_in / (node.down_mbps * 1e6)
    processing = node.overhead_s.get(job.operation, 0.0) + job.volume / node.perf[job.operation]
    return Estimate(transfer_s=download + bits_out / (node.up_mbps * 1e6), processing_s=processing,
                    download_s=download)


def completion(est: Estimate, node: NodeView) -> float:
    if node.pipelined:
        # загрузка идёт параллельно с обработкой предыдущего задания, обработка начинается,
        # когда освободился процессор и загружен файл; возврат результата не задерживает следующее задание
        downloaded = node.link_backlog_s + est.download_s
        return max(node.backlog_s, downloaded) + est.processing_s + est.upload_s
    return node.backlog_s + est.total_s


def reserve(est: Estimate, node: NodeView) -> None:
    if node.pipelined:
        downloaded = node.link_backlog_s + est.download_s
        node.backlog_s = max(node.backlog_s, downloaded) + est.processing_s
        node.link_backlog_s = downloaded
    else:
        node.backlog_s += est.total_s


class Strategy:
    static = False

    def estimate(self, job: JobView, node: NodeView) -> Estimate:
        return estimate(job, node)

    def completion_time(self, job: JobView, node: NodeView) -> float:
        return completion(self.estimate(job, node), node)

    def best_node(self, job: JobView, nodes: list[NodeView]) -> NodeView | None:
        return min(nodes, key=lambda n: (self.completion_time(job, n), n.id), default=None)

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
        return self.best_node(job, nodes)


class BlindEarliestCompletion(EarliestCompletion):
    # модель стоимости прошлого семестра: любое задание оценивается как перекодирование,
    # объём работы — мегапиксели видео, тип операции и накладные расходы не учитываются
    name = "ect_blind"

    def estimate(self, job: JobView, node: NodeView) -> Estimate:
        return estimate(JobView(job.id, job.size_bytes, job.work_mpx), replace(node, overhead_s={}))


class Heft(EarliestCompletion):
    # для независимых заданий ранг HEFT — средняя по узлам стоимость выполнения,
    # задания с большим рангом распределяются раньше
    name = "heft"

    def order(self, jobs: list[JobView], nodes: list[NodeView]) -> list[JobView]:
        return sorted(jobs, key=lambda j: -mean(self.estimate(j, n).total_s for n in nodes))


class MinMin(Strategy):
    # на каждом шаге для всех заданий очереди ищется узел с минимальным временем завершения,
    # назначается задание с наименьшим (Min-Min) или наибольшим (Max-Min) из этих времён
    name = "min_min"
    largest = False

    def select(self, pending: list[JobView], nodes: list[NodeView],
               queue_depth: int) -> tuple[JobView, NodeView | None]:
        options = [(job, self.best_node(job, nodes)) for job in pending]
        pick = max if self.largest else min
        return pick(options, key=lambda o: self.completion_time(*o))


class MaxMin(MinMin):
    name = "max_min"
    largest = True


STRATEGIES = {cls.name: cls for cls in (RoundRobin, LeastLoaded, EarliestCompletion, BlindEarliestCompletion,
                                        MinMin, MaxMin, Heft)}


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
        est = strategy.estimate(job, node)
        if strategy.static or node.active_jobs < queue_depth:
            result.append(Assignment(job.id, node.id, est, completion(est, node)))
            node.active_jobs += 1
        reserve(est, node)
    return result


def expected_makespan(jobs: list[JobView], nodes: list[NodeView], strategy) -> float:
    # распределение всей очереди без ограничения очереди узлов: оценка, когда закончится обработка
    ends = [a.expected_finish_s for a in plan(jobs, nodes, strategy, queue_depth=len(jobs) + 1)]
    return max(ends + [n.backlog_s for n in nodes], default=0.0)


def segment_views(job: JobView, duration_s: float, segment_s: float) -> list[JobView]:
    # сегменты до фактического разбиения: равные части по длительности, размеру и объёму работы
    k = max(2, round(duration_s / segment_s))
    return [JobView(f"{job.id}-{i:02d}", job.size_bytes // k, job.work_mpx / k, job.operation,
                    None if job.work is None else job.work / k) for i in range(k)]


def split_gain(job: JobView, duration_s: float, segment_s: float, queue: list[JobView], nodes: list[NodeView],
               strategy) -> float:
    """Относительное сокращение ожидаемого времени обработки очереди, если разбить задание на сегменты."""
    whole = expected_makespan(queue, nodes, strategy)
    rest = [j for j in queue if j.id != job.id]
    split = expected_makespan(rest + segment_views(job, duration_s, segment_s), nodes, strategy)
    return 1 - split / whole if whole > 0 else 0.0


def observed_perf(work: float, processing_s: float, overhead_s: float) -> float:
    # накладные расходы вычитаются, но не больше чем до десятой доли времени обработки
    return work / max(processing_s - overhead_s, 0.1 * processing_s)


def updated_perf(current: float, observed: float, alpha: float) -> float:
    return alpha * observed + (1 - alpha) * current

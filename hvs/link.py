from collections import deque

# передачи меньше этого размера почти целиком состоят из задержки и для оценки скорости не годятся
MIN_SAMPLE_BYTES = 1024 * 1024
# задержка — минимум по последним замерам: очереди и загрузка узла её только увеличивают
RTT_WINDOW = 10


# оценки канала до сервера по фактическим передачам, сглаженные экспоненциально;
# down — передача с сервера на узел (исходный файл), up — с узла на сервер (результат)
class LinkEstimate:
    def __init__(self, alpha: float = 0.3):
        self.alpha = alpha
        self.reset()

    def reset(self) -> None:
        self.rtt_samples: deque[float] = deque(maxlen=RTT_WINDOW)
        self.down_mbps: float | None = None
        self.up_mbps: float | None = None

    def _smooth(self, current: float | None, observed: float) -> float:
        return observed if current is None else self.alpha * observed + (1 - self.alpha) * current

    @property
    def latency_ms(self) -> float | None:
        return min(self.rtt_samples) if self.rtt_samples else None

    def _mbps(self, nbytes: int, seconds: float) -> float:
        # время передачи включает задержку на запрос, её вычитаем
        rtt_s = (self.latency_ms or 0.0) / 1000
        return nbytes * 8 / max(seconds - rtt_s, 1e-3) / 1e6

    def add_rtt(self, seconds: float) -> None:
        self.rtt_samples.append(seconds * 1000)

    def add_download(self, nbytes: int, seconds: float) -> None:
        if nbytes >= MIN_SAMPLE_BYTES:
            self.down_mbps = self._smooth(self.down_mbps, self._mbps(nbytes, seconds))

    def add_upload(self, nbytes: int, seconds: float) -> None:
        if nbytes >= MIN_SAMPLE_BYTES:
            self.up_mbps = self._smooth(self.up_mbps, self._mbps(nbytes, seconds))

    def report(self) -> dict:
        return {k: round(v, 3) for k, v in (("latency_ms", self.latency_ms), ("down_mbps", self.down_mbps),
                                              ("up_mbps", self.up_mbps)) if v is not None}

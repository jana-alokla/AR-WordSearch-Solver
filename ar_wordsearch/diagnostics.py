"""Bounded application timings. All samples use the same monotonic clock."""
from collections import defaultdict, deque
from statistics import median
from time import perf_counter


class LoopRate:
    """Measure successive loop starts, including capture and GUI work."""

    def __init__(self, window: int = 120):
        self.samples = deque(maxlen=window)
        self.previous = None
        self.instant = None

    def interrupt(self):
        self.previous = self.instant = None

    @property
    def fps(self) -> float | None:
        return median(self.samples) if self.samples else None

    def start(self, now: float) -> float | None:
        if self.previous is not None and now > self.previous:
            self.instant = 1 / (now - self.previous)
            self.samples.append(self.instant)
        self.previous = now
        return self.fps


class StageProfile:
    """Optional elapsed milliseconds between consecutive application boundaries."""

    def __init__(self):
        self.samples = defaultdict(lambda: deque(maxlen=120))

    def start(self, now: float):
        self.previous = now

    def mark(self, stage: str):
        now = perf_counter()
        self.samples[stage].append((now - self.previous) * 1000)
        self.previous = now

    def solver_stages(self, timings):
        # Nested solver measurements overlap the outer solver duration.
        for name, value in timings.items():
            if value > 0 and name != "total_ms":
                self.samples["solver." + name.removesuffix("_ms")].append(value)

    def summary(self) -> str:
        return "Median ms (last 120 calls per stage) " + " | ".join(
            f"{name} {median(values):.2f}" for name, values in self.samples.items()
        )

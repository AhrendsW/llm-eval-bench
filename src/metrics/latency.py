"""Latency metric that measures execution time."""

import time
from dataclasses import dataclass, field


@dataclass
class LatencyMetric:
    """Measures and stores execution timing data.

    Use start() and stop() to record timing, then compute() to retrieve
    the normalized latency score.
    """

    _start_time: float = field(default=0.0, repr=False)
    _end_time: float = field(default=0.0, repr=False)
    elapsed_seconds: float = 0.0

    def start(self) -> None:
        """Record the start time."""
        self._start_time = time.monotonic()

    def stop(self) -> None:
        """Record the end time and compute elapsed seconds."""
        self._end_time = time.monotonic()
        self.elapsed_seconds = self._end_time - self._start_time

    def compute(self, prediction: str, reference: str) -> float:
        """Return the elapsed time in seconds as the metric score.

        A lower value indicates better (faster) performance.
        The prediction and reference arguments are accepted for protocol
        compatibility but are not used.
        """
        return self.elapsed_seconds

"""Sliding-window circuit breaker to isolate malfunctioning voice agents."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, Dict


class BreakerState(str, Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


@dataclass(slots=True)
class _AgentWindow:
    outcomes: Deque[int]
    state: BreakerState = BreakerState.CLOSED
    opened_at_ms: int = 0
    violation_sum: int = 0


class AgentCircuitBreaker:
    """Trips an agent into fail-safe mode when rolling violation rate breaches threshold."""

    def __init__(
        self,
        window_size: int = 200,
        error_threshold: float = 0.05,
        cooldown_seconds: float = 5.0,
        min_samples: int = 20,
    ) -> None:
        self._window_size = window_size
        self._error_threshold = error_threshold
        self._cooldown_ms = int(cooldown_seconds * 1000)
        self._min_samples = min_samples
        self._agents: Dict[str, _AgentWindow] = {}

    def record_and_check(self, agent_id: str, has_critical_violation: bool, timestamp_ms: int) -> BreakerState:
        win = self._agents.get(agent_id)
        if win is None:
            win = _AgentWindow(outcomes=deque(maxlen=self._window_size))
            self._agents[agent_id] = win

        if win.state == BreakerState.OPEN:
            if timestamp_ms - win.opened_at_ms >= self._cooldown_ms:
                win.state = BreakerState.HALF_OPEN
            else:
                return BreakerState.OPEN

        val = 1 if has_critical_violation else 0
        if len(win.outcomes) == self._window_size:
            win.violation_sum -= win.outcomes[0]
        win.outcomes.append(val)
        win.violation_sum += val

        if win.state == BreakerState.HALF_OPEN:
            if has_critical_violation:
                win.state = BreakerState.OPEN
                win.opened_at_ms = timestamp_ms
            else:
                win.state = BreakerState.CLOSED
            return win.state

        n = len(win.outcomes)
        if n >= self._min_samples and (win.violation_sum / n) > self._error_threshold:
            win.state = BreakerState.OPEN
            win.opened_at_ms = timestamp_ms
        return win.state

    def state_of(self, agent_id: str) -> BreakerState:
        win = self._agents.get(agent_id)
        return win.state if win else BreakerState.CLOSED

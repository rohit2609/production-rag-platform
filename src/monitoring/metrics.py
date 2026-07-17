from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path


class MetricsRegistry:
    def __init__(self) -> None:
        self.counters: dict[str, float] = defaultdict(float)
        self.observations: dict[str, list[float]] = defaultdict(list)

    def increment(self, name: str, value: float = 1.0) -> None:
        self.counters[name] += value

    def observe(self, name: str, value: float) -> None:
        self.observations[name].append(value)

    def snapshot(self) -> dict[str, object]:
        aggregate_observations = {}
        for name, values in self.observations.items():
            aggregate_observations[name] = {
                "count": len(values),
                "avg": sum(values) / max(1, len(values)),
                "max": max(values) if values else 0,
            }
        retrieval_hits = self.counters.get("retrieval_hits", 0)
        queries = self.counters.get("queries", 0)
        return {
            "counters": dict(self.counters),
            "observations": aggregate_observations,
            "retrieval_hit_rate": retrieval_hits / max(1, queries),
            "estimated_cost_usd": self.estimate_cost(),
        }

    def estimate_cost(self) -> float:
        prompt = self.counters.get("prompt_tokens", 0)
        completion = self.counters.get("completion_tokens", 0)
        return round((prompt / 1_000_000 * 2.50) + (completion / 1_000_000 * 10.00), 6)

    def save(self, path: Path | str) -> None:
        Path(path).write_text(json.dumps(self.snapshot(), indent=2))


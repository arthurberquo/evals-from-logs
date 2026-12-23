"""Banking77 questions arranged as a production log, where few topics dominate."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "data"


@dataclass(frozen=True)
class Messages:
    texts: list[str]
    intents: np.ndarray


def load(name: str) -> Messages:
    with (DATA / f"{name}.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    return Messages([r["text"] for r in rows], np.array([r["category"] for r in rows]))


def log_rows(intents: np.ndarray, seed: int) -> np.ndarray:
    """Choose rows so that the topic in position n has about 1/n of the largest one.

    The seed decides which topics are common. The messages are real; only how often each
    topic appears is simulated, because the dataset is close to balanced.
    """
    rng = np.random.default_rng(seed)
    names, counts = np.unique(intents, return_counts=True)
    rows = []
    for position, topic in enumerate(rng.permutation(len(names)), 1):
        wanted = max(1, round(counts.max() / position))
        available = np.flatnonzero(intents == names[topic])
        rows.append(rng.choice(available, min(wanted, len(available)), replace=False))
    return rng.permutation(np.concatenate(rows))

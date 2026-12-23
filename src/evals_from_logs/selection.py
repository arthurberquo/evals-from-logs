"""Pick which logged requests deserve a place in the test set."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans


@dataclass(frozen=True)
class Selected:
    """One request of the log. `weight` is how many logged requests it stands for."""

    row: int
    cluster: int
    weight: float


def allocate_budget(sizes: Sequence[int], budget: int) -> list[int]:
    """Split `budget` test cases between clusters that have `sizes` requests each.

    - every cluster that is not empty gets one case first. That is what keeps rare problems
      in the test set. If the budget is smaller than the number of clusters, the largest
      clusters get theirs, with ties going to the lower index
    - the rest is given one by one, always to the cluster with the most requests per case,
      size / cases. Ties go to the lower index
    - a cluster never gets more cases than it has requests
    - the total is `budget`, or the sum of `sizes` when there are fewer requests

    Example: sizes [90, 9, 1] and budget 5 give [3, 1, 1].
    """
    cases = [0] * len(sizes)
    largest_first = sorted(range(len(sizes)), key=lambda i: (-sizes[i], i))
    for i in largest_first[:budget]:
        cases[i] = min(1, sizes[i])
    for _ in range(min(budget, sum(sizes)) - sum(cases)):
        open_clusters = [i for i in range(len(sizes)) if cases[i] < sizes[i]]
        cases[max(open_clusters, key=lambda i: sizes[i] / cases[i])] += 1
    return cases


def spread(vectors: np.ndarray, center: np.ndarray, count: int) -> list[int]:
    """Take the most typical row first, then always the row farthest from those taken."""
    chosen = [int(np.argmax(vectors @ center))]
    closest = vectors @ vectors[chosen[0]]
    while len(chosen) < count:
        closest[chosen] = np.inf
        chosen.append(int(np.argmin(closest)))
        closest = np.maximum(closest, vectors @ vectors[chosen[-1]])
    return chosen


def select_cases(vectors: np.ndarray, budget: int, clusters: int, seed: int = 0) -> list[Selected]:
    model = KMeans(n_clusters=min(clusters, len(vectors)), n_init=1, random_state=seed)
    labels = model.fit_predict(vectors)
    members = [np.flatnonzero(labels == c) for c in range(model.n_clusters)]
    cases = allocate_budget([len(m) for m in members], budget)
    return [
        Selected(int(rows[i]), cluster, len(rows) / count)
        for cluster, (rows, count) in enumerate(zip(members, cases, strict=True))
        if count
        for i in spread(vectors[rows], model.cluster_centers_[cluster], count)
    ]

import numpy as np
import pytest

from evals_from_logs.selection import allocate_budget, select_cases


def test_example_from_the_docstring():
    assert allocate_budget([90, 9, 1], 5) == [3, 1, 1]


def test_rare_clusters_keep_one_case():
    assert min(allocate_budget([1000, 2, 1, 1], 10)) == 1


def test_empty_cluster_gets_nothing():
    assert allocate_budget([5, 0, 5], 4) == [2, 0, 2]


def test_budget_smaller_than_the_clusters_prefers_the_largest():
    assert allocate_budget([1, 9, 5, 9], 2) == [0, 1, 0, 1]


def test_never_more_cases_than_requests():
    assert allocate_budget([2, 3], 100) == [2, 3]


def test_ties_go_to_the_lower_index():
    assert allocate_budget([4, 4, 4], 4) == [2, 1, 1]


@pytest.mark.parametrize("budget", [0, 1, 7, 50, 120])
def test_total_is_the_budget_or_everything(budget):
    sizes = [60, 25, 10, 4, 1]
    assert sum(allocate_budget(sizes, budget)) == min(budget, sum(sizes))


def test_selected_cases_are_distinct_and_weights_add_up_to_the_log():
    vectors = np.random.default_rng(0).normal(size=(200, 8))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    cases = select_cases(vectors, budget=30, clusters=10)
    assert len({c.row for c in cases}) == 30
    assert sum(c.weight for c in cases) == pytest.approx(200)

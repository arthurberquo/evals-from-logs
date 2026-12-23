import pytest

from evals_from_logs.gate import compare, sign_test


@pytest.mark.parametrize(
    ("regressions", "fixes", "expected"),
    [(5, 0, 1 / 32), (3, 3, 42 / 64), (0, 0, 1.0), (0, 4, 1.0), (1, 0, 0.5)],
)
def test_sign_test_matches_the_binomial(regressions, fixes, expected):
    assert sign_test(regressions, fixes) == pytest.approx(expected)


def results(right: str) -> dict[str, bool]:
    return {f"case-{i}": mark == "1" for i, mark in enumerate(right)}


def test_clear_regression_is_blocked_and_named():
    report = compare(results("1111111100"), results("0000011100"))
    assert report.blocked
    assert report.regressions == ("case-0", "case-1", "case-2", "case-3", "case-4")


def test_one_bad_case_is_not_proof():
    assert not compare(results("1111"), results("0111")).blocked


def test_better_version_passes():
    report = compare(results("0000001"), results("1111111"))
    assert (report.blocked, len(report.fixes)) == (False, 6)


def test_different_cases_cannot_be_compared():
    with pytest.raises(ValueError):
        compare(results("11"), results("111"))

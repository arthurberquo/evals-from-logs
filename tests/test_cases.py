from evals_from_logs.cases import Case, read_cases, write_cases


def test_cases_survive_a_round_trip(tmp_path):
    cases = [Case(id="log-1", text="Onde está meu cartão?", weight=2.5, status="draft")]
    write_cases(tmp_path / "cases.jsonl", cases)
    assert read_cases(tmp_path / "cases.jsonl") == cases

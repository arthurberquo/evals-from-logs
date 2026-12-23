"""Test cases on disk. A model may draft the expected answer; only a person approves it."""

from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel


class Case(BaseModel):
    id: str
    text: str
    weight: float
    expected: str = ""
    status: Literal["new", "draft", "approved"] = "new"


def write_cases(path: Path, cases: Iterable[Case]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    partial.write_text("".join(c.model_dump_json() + "\n" for c in cases), encoding="utf-8")
    partial.replace(path)


def read_cases(path: Path) -> list[Case]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Case.model_validate_json(line) for line in lines]

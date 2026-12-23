"""Turn a log into approved test cases, one step at a time.

uv run python -m evals_from_logs select   # choose cases from the log
uv run python -m evals_from_logs draft    # Claude drafts the answers (API key)
uv run python -m evals_from_logs review   # you approve or correct each one
"""

import argparse
import os
from pathlib import Path

import anthropic
import numpy as np
from dotenv import load_dotenv
from pydantic import BaseModel

from evals_from_logs.cases import Case, read_cases, write_cases
from evals_from_logs.embedding import embed_cached
from evals_from_logs.selection import select_cases
from evals_from_logs.traffic import load, log_rows

CASES = Path(__file__).resolve().parents[2] / "cases" / "cases.jsonl"
MODEL = os.getenv("EVALS_FROM_LOGS_MODEL", "claude-haiku-5-5")
BUDGET, CLUSTERS = 100, 60


class Draft(BaseModel):
    intent: str


def select() -> None:
    if CASES.exists():
        raise SystemExit(f"{CASES} already exists. Move it away to start again.")
    messages = load("train")
    rows = log_rows(messages.intents, seed=0)
    vectors = embed_cached(messages.texts)[rows]
    chosen = select_cases(vectors, BUDGET, CLUSTERS)
    write_cases(
        CASES,
        [
            Case(id=f"log-{rows[c.row]}", text=messages.texts[rows[c.row]], weight=c.weight)
            for c in chosen
        ],
    )
    print(f"{len(chosen)} cases chosen from {len(rows)} requests")


def draft() -> None:
    load_dotenv()
    client = anthropic.Anthropic()
    labels = sorted(np.unique(load("train").intents).tolist())
    schema = {
        "type": "object",
        "properties": {"intent": {"type": "string", "enum": labels}},
        "required": ["intent"],
        "additionalProperties": False,
    }
    cases = read_cases(CASES)
    for case in cases:
        if case.status != "new":
            continue
        response = client.messages.create(
            model=MODEL,
            max_tokens=16000,
            system="Choose the intent that best matches the message of a bank customer.",
            messages=[{"role": "user", "content": case.text}],
            output_config={"format": {"type": "json_schema", "schema": schema}},
        )
        text = "".join(block.text for block in response.content if block.type == "text")
        if response.stop_reason != "end_turn" or not text:
            raise SystemExit(f"no draft for {case.id}, stop_reason={response.stop_reason}")
        case.expected = Draft.model_validate_json(text).intent
        case.status = "draft"
        write_cases(CASES, cases)  # save as we go: each draft costs money
    print(f"{sum(c.status == 'draft' for c in cases)} drafts waiting for review")


def review() -> None:
    cases = read_cases(CASES)
    labels = set(np.unique(load("train").intents).tolist())
    waiting = [c for c in cases if c.status == "draft"]
    for number, case in enumerate(waiting, 1):
        print(f"\n[{number}/{len(waiting)}] {case.text}\n  draft: {case.expected}")
        while answer := input("  Enter approves, q stops, or type the right intent: ").strip():
            if answer == "q" or answer in labels:
                break
            print("  unknown intent")
        if answer == "q":
            break
        case.expected, case.status = answer or case.expected, "approved"
        write_cases(CASES, cases)
    print(f"\n{sum(c.status == 'approved' for c in cases)} of {len(cases)} approved")


def main() -> None:
    commands = {"select": select, "draft": draft, "review": review}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=commands)
    commands[parser.parse_args().command]()


if __name__ == "__main__":
    main()

"""Does a clustered test set protect a release better than a random one of the same size?

    uv run python -m evaluation.selection

Repeats 40 simulated logs. In each one, a release breaks 8 of the 77 topics and another
release is harmless. No API key needed.
"""

import json
from pathlib import Path

import numpy as np

from evals_from_logs.embedding import embed_cached
from evals_from_logs.gate import compare
from evals_from_logs.selection import select_cases
from evals_from_logs.traffic import load, log_rows

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evaluation" / "results" / "selection.json"
START, END = "<!-- selection:start -->", "<!-- selection:end -->"
TRIALS, BUDGET, CLUSTERS = 40, 100, 60
BROKEN_TOPICS, EXAMPLES_PER_TOPIC, RARE = 8, 15, 5


class TopicClassifier:
    """Stands in for the product: answers with the topic of the closest average example."""

    def __init__(self, vectors: np.ndarray, intents: np.ndarray, rows: np.ndarray) -> None:
        self.names = np.unique(intents[rows])
        self.centers = np.stack(
            [vectors[rows][intents[rows] == name].mean(axis=0) for name in self.names]
        )

    def predict(self, vectors: np.ndarray) -> np.ndarray:
        return self.names[np.argmax(vectors @ self.centers.T, axis=1)]


def examples(intents: np.ndarray, rng: np.random.Generator, skip: np.ndarray) -> np.ndarray:
    names = np.setdiff1d(np.unique(intents), skip)
    return np.concatenate(
        [rng.choice(np.flatnonzero(intents == n), EXAMPLES_PER_TOPIC, replace=False) for n in names]
    )


def main() -> None:
    log, training = load("train"), load("test")
    log_vectors, training_vectors = embed_cached(log.texts), embed_cached(training.texts)
    topics = np.unique(log.intents)
    methods = ("Random sample", "Clustered selection")
    found = {m: {"covered": [], "rare": [], "caught": [], "false_alarm": []} for m in methods}

    for trial in range(TRIALS):
        rng = np.random.default_rng(1000 + trial)
        rows = log_rows(log.intents, seed=trial)
        broken = rng.choice(topics, BROKEN_TOPICS, replace=False)
        same = examples(training.intents, rng, np.array([], dtype=str))
        versions = {
            "current": same,
            "broken": same[~np.isin(training.intents[same], broken)],
            "harmless": examples(training.intents, rng, np.array([], dtype=str)),
        }
        models = {
            name: TopicClassifier(training_vectors, training.intents, chosen)
            for name, chosen in versions.items()
        }
        clustered = [c.row for c in select_cases(log_vectors[rows], BUDGET, CLUSTERS, seed=trial)]
        picks = {
            "Random sample": rows[rng.choice(len(rows), BUDGET, replace=False)],
            "Clustered selection": rows[clustered],
        }
        names, counts = np.unique(log.intents[rows], return_counts=True)
        rare = names[counts <= RARE]
        for method, cases in picks.items():
            truth = log.intents[cases]
            scores = {
                name: {
                    str(case): bool(right)
                    for case, right in zip(
                        cases, model.predict(log_vectors[cases]) == truth, strict=True
                    )
                }
                for name, model in models.items()
            }
            found[method]["covered"].append(len(np.unique(truth)) / len(topics))
            found[method]["rare"].append(np.isin(rare, truth).mean())
            found[method]["caught"].append(compare(scores["current"], scores["broken"]).blocked)
            found[method]["false_alarm"].append(
                compare(scores["current"], scores["harmless"]).blocked
            )

    lines = [
        f"| {BUDGET} test cases chosen by | Topics covered | Rare topics covered "
        "| Broken releases blocked | Harmless releases blocked |",
        "|---|---|---|---|---|",
    ]
    for method, values in found.items():
        lines.append(
            f"| {method} | {np.mean(values['covered']):.0%} | {np.mean(values['rare']):.0%} "
            f"| {sum(values['caught'])} of {TRIALS} | {sum(values['false_alarm'])} of {TRIALS} |"
        )
    table = "\n".join(lines)
    RESULTS.parent.mkdir(exist_ok=True)
    summary = {m: {k: float(np.mean(v)) for k, v in values.items()} for m, values in found.items()}
    RESULTS.write_text(json.dumps({"trials": TRIALS, "summary": summary}, indent=2) + "\n")
    readme = (ROOT / "README.md").read_text()
    before, rest = readme.split(START, 1)
    (ROOT / "README.md").write_text(f"{before}{START}\n{table}\n{END}{rest.split(END, 1)[1]}")
    print(table)


if __name__ == "__main__":
    main()

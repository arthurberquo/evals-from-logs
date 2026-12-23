# Evals from Logs

Build a small test set from production logs, then use it to block releases that break
something. Clustering gives rare questions a better chance to get in.

With the same 100 cases, the clustered set covers more topics and never blocked a harmless
release. It caught only a few more broken ones, so 100 cases are still few for 77 topics.

<!-- selection:start -->
| 100 test cases chosen by | Topics covered | Rare topics covered | Broken releases blocked | Harmless releases blocked |
|---|---|---|---|---|
| Random sample | 54% | 36% | 24 of 40 | 4 of 40 |
| Clustered selection | 66% | 48% | 27 of 40 | 0 of 40 |
<!-- selection:end -->

## How it works

```
log ─ embeddings ─ clusters ─ chosen cases ─ drafted answers ─ human review ─ test set
                                                                                 │
                           current version and new version ─ same cases ─ gate ─ ship or block
```

1. Similar requests are grouped. Every group gets at least one test case, and larger groups
   get more.
2. Claude drafts the expected answer. A person approves or corrects it, and only approved
   cases should count.
3. The gate looks at the cases where the two versions disagree. It blocks the new one when
   the regressions are more than luck would explain, with a sign test at 5%.

## How it is measured

Real customer questions from [Banking77](https://arxiv.org/abs/2003.04807) are arranged as a
log where few topics dominate, about 900 requests over 77 topics. Forty times, one release
stops recognizing 8 random topics and another changes nothing important. Both selection
methods get 100 cases to tell them apart.

## Decisions

| Decision | Reason |
|---|---|
| A statistical gate, not "the score went down" | With 100 cases, small drops happen by luck, and a gate that blocks everything gets switched off |
| Each case stores a weight | The set favors rare topics on purpose, so a plain average would not describe real traffic |
| Cases in a JSONL file, not a database | They belong in git, where a review shows what changed |

## Limits

- The messages are real, but how often each topic appears is simulated.
- The product under test is a simple topic classifier. Free text answers need another way to
  score each case.
- The quality of Claude's drafts is not measured yet.

## Run it

Needs [uv](https://docs.astral.sh/uv/). The first run downloads a small open model.

```bash
uv sync
uv run pytest
uv run python -m evaluation.selection     # no API key needed
```

To build a set yourself, with an Anthropic key in `.env` for the drafts:

```bash
uv run python -m evals_from_logs select
uv run python -m evals_from_logs draft
uv run python -m evals_from_logs review
```

The model is `claude-haiku-5-5`. Set `EVALS_FROM_LOGS_MODEL` to try another one.

## License

Code is MIT. Banking77 is CC BY 4.0. See [NOTICE](NOTICE).

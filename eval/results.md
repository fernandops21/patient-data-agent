# Assistant evaluation

Not run yet on this synthetic version: it needs `ANTHROPIC_API_KEY` and the trained models and
document index in place.

```bash
python scripts/generate_documents.py
python scripts/train.py
python scripts/ingest_documents.py
python scripts/run_eval.py   # 20 questions x 3 runs; overwrites this file with the scorecard
```

Checks: the expected tool was used; the expected number (computed from the table) appears in the
answer; required phrases appear and forbidden ones don't. Questions and checks:
`eval/questions.yaml`. Design and prompt-rule rationale: `eval/history.md`.

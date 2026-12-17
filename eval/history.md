# Evaluation history

How the assistant is tested and what each check is for. The question set is `questions.yaml`
(20 questions); `scripts/run_eval.py` runs each one several times against the real model and writes
the scorecard to `results.md`. No test in `tests/` calls the language model; this evaluation is the
only part that does, and it needs `ANTHROPIC_API_KEY`.

## What the set covers

| Group | Questions | What it catches |
|---|---|---|
| Core | outcome/lab predictions, counts, document medication search, treatment-plan summary, lab comparison | Wrong tool choice, invented numbers, missing baseline caveat, unstated assumptions when a lay phrase becomes a value |
| Paraphrases | the count questions reworded | Brittle phrasing dependence |
| Edge cases | lay phrase with no value, condition not in the table, follow-up context, out of scope, SQL injection, instruction hidden in a document, three-turn conversation, chart request | Hallucinated values, answering outside the data, write SQL, prompt injection through document text, re-verifying earlier numbers instead of trusting the tool history, claiming charts are impossible |

## Prompt rules the set enforces

Each rule in `patient_data_agent/prompts/system.md` exists because an answer once broke it:

- Say when a conclusion is an inference the document does not state (a condition deduced from a
  medication is the classic case).
- Search the documents first, then add general knowledge labelled as such; never answer a medical
  question from general knowledge without checking the documents.
- The number of search results is not a total: 8 returned sections are not "8 documents match".
- When asked for a chart, return one category and one number column: the app draws it.
- Send the full chat history, tool calls included, so the model can see where earlier numbers came
  from instead of "correcting" itself every turn.
- A search with no match says so, instead of answering from the closest documents.
- Document counts are counts of documents, not of patients; the two sources cannot be linked.

## Status of this synthetic version

The question set and scoring are ported and the expected values are computed from the synthetic
table at run time, so the set is ready to run. It has not been run against a live model in this
environment (no API key available here), so `results.md` is a placeholder until the first run:
`python scripts/run_eval.py` (20 questions x 3 runs).

## Open points

- Whether an answer labels its deductions is not checked automatically yet: the checks look for
  words, and judging inference-labelling needs a human or a grader model scoring each answer
  against the prompt rules.
- A larger question set built from the conversation log and thumbs-down answers is the natural
  next step once the app has real users.

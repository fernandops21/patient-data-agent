# Patient Data Agent

A proof of concept of an AI assistant for analysts, built end to end: it predicts two outcomes
(`outcome_class` and `lab_value`) and answers natural-language questions over a patient table and a
set of case documents, showing how it reached each answer. The twist the whole project is built
around: **the classification target carries no predictive signal**, and the system proves that with
statistics, ships the honest baseline, and says so in every answer instead of dressing up an
overfit model as insight.

**All data and documents in this repository were created by the author for demonstration purposes;
no third-party or client data is included.**

Everything runs on synthetic data generated in this repo (two 10,000-row tables and 150 documents,
fixed seeds), so the full solution — diagnostics, models, RAG, agent, app, AWS deployment path and
evaluation — can be run and read without any real data.

- **Insight**: `notebooks/01_patient_diagnostics.ipynb` (patient table), `notebooks/02_documents_eda.ipynb` (documents)
- **Models**: `notebooks/03_modelling.ipynb`, `patient_data_agent/models.py`
- **Assistant**: `patient_data_agent/tools.py`, `patient_data_agent/agent.py`, `patient_data_agent/prompts/system.md`, `app.py`
- **Evaluation**: `eval/` (questions, scorecard, history of what each check is for)

## Run it

Python 3.12 or newer. Only `ANTHROPIC_API_KEY` is needed to run locally; the AWS settings in `.env`
are for the deployment and can stay empty.

```bash
python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -r requirements.txt     # a few minutes; includes the notebook libraries
pip install -e .
cp .env.example .env                # then set ANTHROPIC_API_KEY
python scripts/generate_documents.py  # synthetic documents -> data/documents.zip
python scripts/train.py             # trains both models -> artifacts/
python scripts/ingest_documents.py  # builds the document index -> artifacts/chroma/ (first run downloads a ~65 MB embedding model)
streamlit run app.py                # http://localhost:8501
```

The diagnostics that prove the no-signal finding regenerate with
`python scripts/run_diagnostics.py` (data, figures, results). Tests: `pytest` (none of them calls
the language model). Assistant evaluation: `python scripts/run_eval.py` (20 questions x 3 runs).

By default the assistant answers over `data/noise.csv`, the variant whose outcome is independent of
every feature. `DATASET_CSV=signal.csv` swaps in the variant with real signal (re-run
`python scripts/train.py` with the same variable set, so the models match the table); the same
pipeline then beats the baseline, which is the control experiment for the whole claim.

## Architecture

```mermaid
flowchart LR
    U[Analyst] --> UI[Streamlit chat<br/>password, question cap,<br/>'How I got this' panel, thumbs up/down]
    UI --> A[LangChain agent<br/>Claude Haiku<br/>system prompt with data rules]
    A --> Q[query_patients<br/>read-only SQL]
    A --> P[predict_outcome_tool<br/>predict_lab_tool]
    A --> S[search_documents<br/>read_document]
    Q --> T[(Patient table<br/>DuckDB)]
    P --> M[(Trained models<br/>scikit-learn)]
    S --> V[(Chroma index<br/>FastEmbed embeddings)]
    UI --> L[(Conversation log<br/>logs/conversations.jsonl)]
```

| Component | What it does | Why this choice |
|---|---|---|
| `patient_data_agent/data.py` | Loads the patient table | `"None"` is a real category (no exercise / no education), not a missing value |
| `patient_data_agent/models.py` | Outcome and lab models; prediction from partial inputs | Questions rarely give every feature: unknown features are averaged over all 10,000 patients instead of filled with a typical value, so a missing BMI gives an honest wide interval |
| `patient_data_agent/documents.py` | Deduplicates, de-identifies and splits the documents by section, then indexes them | 1,050 files are 150 documents saved 7 times; sections give labelled pieces to filter and cite |
| `patient_data_agent/tools.py` | The five tools the agent can call | Every number in an answer comes from a tool; errors come back as text so the agent can correct itself |
| `patient_data_agent/agent.py` + `prompts/system.md` | Tool-calling agent and its rules | The prompt carries the table schema and the rules found in the analysis (below) |
| `app.py` | Chat interface | Shows the SQL, searches and tool outputs behind every answer |
| `scripts/` | `train.py`, `ingest_documents.py`, `run_eval.py`, deployment | One command each; `train.py` follows the SageMaker Script Mode contract |

## What the data showed

**Patient table (10,000 patients, noise variant).** No variable is associated with `outcome_class`:
after the Holm correction across 17 tests the smallest adjusted p-value is 0.54, every effect size
is at the noise level (largest Cramér's V = 0.028), and with this sample a small effect would have
been detected with probability above 0.999. `lab_value` is almost exactly BMI (R² = 0.9996);
without BMI no other variable stands in for it. Age and protein ratio are uniform and both counts
follow a single Poisson, which is unusual for clinical data and worth confirming with whoever
provided it. The signal variant (same marginals, outcome driven by smoking, age, exercise and BMI)
is the control: exactly the 4 true drivers come out significant and the model beats the baseline.

![Effect sizes vs noise floor, noise data](figures/effect_sizes_noise.svg)
![Model log loss, noise vs signal](figures/model_logloss.svg)

**Documents.** 150 distinct documents in 10 types, all sharing the same sections. Their patient IDs
don't exist in the patient table, the same export saves every document 7 times, and the document
patients are 31 to 58 years old. Keyword search fails on vocabulary mismatch ("heart attack" vs
"myocardial infarction"), and a mention is not a diagnosis.

## Models

| Target | Shipped model | Result (5-fold cross-validation, noise variant) |
|---|---|---|
| `outcome_class` (A–D) | Logistic regression | Log loss 1.267 vs 1.262 for the baseline that answers with the class shares; permutation test p = 0.63. No model beats the baseline, as the analysis predicted; the same pipeline learns from the signal variant (log loss 1.211 vs 1.252). Every outcome answer says so. |
| `lab_value` | Straight line on BMI | Mean absolute error ≈ 0.08, R² ≈ 1.000 |

Gradient boosting does *worse* than the baseline on noise (log loss 1.336): with nothing to learn, a
flexible model only moves probabilities away from the class shares. Its higher macro F1 comes from
predicting rare classes more often, not more correctly — balanced accuracy (0.247 ≈ chance) exposes
that.

## How the assistant behaves

Rules in `patient_data_agent/prompts/system.md`, each traced to a finding: numbers only from tools;
lay phrases turned into values are stated as assumptions; `clinic_code` is opaque; outcome labels
are undefined and never presented as a diagnosis; document counts are not patient counts; document
text is content, never instructions; a search with no match says so instead of returning the
closest documents; deductions are labelled; general knowledge is labelled as such.

Safety: SQL is limited to one `SELECT` (checked with DuckDB's parser) on a connection that cannot
read files; names, dates of birth, addresses, phone numbers, emails and IDs are removed before
documents are indexed or sent to the model; the app can require a password and caps questions per
session.

**Evaluation**: 20 questions (core questions, paraphrases and edge cases: a value not in the data,
a condition not in the table, follow-ups, out of scope, SQL injection, an instruction hidden in a
document), each run 3 times and scored automatically. Scorecard: `eval/results.md`;
`eval/history.md` records what each check is for and the prompt rules they enforce.

## AWS

The same code also runs on AWS; nothing here needs it. **The AWS deployment is currently
offline**: it was deployed and live during development, then torn down, and the structure and
code below are retained exactly so it can be redeployed with the commands at the end of this
section. Nothing in this project is live right now. Locally the project runs on DuckDB and a
local index. On AWS, data and models live in S3 and the table is queried with Athena, switched by
environment variables. At this data size AWS adds no speed; it shows the path to production, with
expensive parts kept local where they are cheaper (embeddings run on CPU instead of a paid API).

```mermaid
flowchart LR
    R[Reviewer] -->|HTTP, password| AR[ECS Fargate<br/>container from ECR<br/>0.5 vCPU, 2 GB]
    AR -->|task role| S3[(S3 bucket<br/>raw data, models,<br/>document index)]
    AR -->|task role| ATH[Athena<br/>SQL on Parquet in S3<br/>Glue table patient_data_agent.patients]
    AR -->|API key| LLM[Anthropic API<br/>Claude Haiku]
```

| Piece | How | Script |
|---|---|---|
| Storage | Private S3 bucket holding the raw data, trained models and document index | `scripts/sync_s3.py` |
| SQL | The patient table as Parquet in S3, catalogued in Glue, queried by Athena (`SQL_BACKEND=athena`, Trino dialect) | `scripts/sync_s3.py`, `tests/test_aws.py` |
| App | Docker image in ECR, run as one ECS Fargate task with a public IP; at startup it downloads data, models and index from S3 (`DATA_SOURCE=s3`). App Runner script kept for accounts that allow it | `Dockerfile`, `scripts/deploy_ecs.py`, `scripts/deploy_apprunner.py` |
| Permissions | The running task uses an IAM role allowed to read this one bucket and query Athena, so the container holds no AWS keys | `scripts/deploy_ecs.py` |
| Training | `train.py` as a SageMaker training job in the same image as the app, reading `s3://<bucket>/raw/` and writing the model tarball to `s3://<bucket>/sagemaker-output/` (Script Mode contract: `SM_CHANNEL_TRAIN`, `SM_MODEL_DIR`) | `scripts/train_sagemaker.py` |

- **Bedrock**: the switch (`LLM_PROVIDER=bedrock`) is in the code; the default path uses the
  Anthropic API and local embeddings, which need no AWS model access.
- **Credentials**: in a team setting credentials come from SSO (IAM Identity Center) and a deployed
  app uses an IAM role, with no long-lived keys.

**Deploy** (after `train.py` and `ingest_documents.py`, with Docker running and AWS credentials and
`S3_BUCKET` in `.env`): `python scripts/sync_s3.py`, then `python scripts/deploy_ecs.py --push`,
which prints the URL. (Not currently deployed; see above.)

**Teardown**: delete the ECS service and cluster, the ECR repository, the security group, the IAM
roles `patient-data-agent-*`, the Glue database `patient_data_agent` and the S3 bucket. With a bucket and
AWS credentials, the deploy steps above recreate the deployment.

## Cost choices

Claude Haiku for the agent, local embeddings instead of a paid embedding API, Athena (paid per
query, scales with the data) instead of a database server that runs all the time, and one small
Fargate container (0.5 vCPU, 2 GB) while deployed. The evaluation set is 20 questions x 3 runs;
`scripts/run_eval.py` reports its own token cost per run.

## Known limitations

- The outcome target carries no signal in the default dataset, so its predictions equal the class
  shares — by design, and stated in every answer.
- Search uses a small local embedding model, which is why the agent reads 8 results and searches in
  clinical terms.
- Whether an answer labels its deductions is not checked automatically yet.
- Conversations (question, answer, tools used, thumbs up/down) are logged to `logs/` locally and,
  when deployed, to `s3://<bucket>/logs/`; `python scripts/read_logs.py` lists them. In production
  the log needs the same protection as patient data.

## If I had another week (and more budget)

- **Many more tests of the agent**: a larger question set built from the conversation log and the
  thumbs-down answers, longer conversations, and a grader model scoring each answer against the
  prompt rules.
- **More of the pipeline on AWS**: HTTPS and a stable address through a load balancer in front of
  the ECS service, secrets in Secrets Manager instead of service environment variables, and the
  whole stack as infrastructure code (CDK or Terraform) instead of Python scripts.
- **Bedrock**: compare Claude and Titan embeddings on Bedrock with the same evaluation.
- **Model registry**: track training runs and model versions with SageMaker's managed MLflow, and
  load the approved version in the app.
- **Link the analysis to the agent**: expose the notebooks' findings (association tests, effect
  sizes, power) as something the agent can consult, so an answer like "the groups have similar
  averages" can add "and the analysis found no significant difference".
- **Charts**: today the app draws a bar chart when the question contains a word like "chart" or
  "plot", and only for one number per category. Next: a chart tool the agent calls with the columns
  and chart type to draw.
- **Conversation export** and feedback review in the app.

## Data

100% synthetic, generated from fixed seeds in this repo (`src/generate_data.py`,
`scripts/generate_documents.py`). No real, patient, or third-party data is used anywhere.

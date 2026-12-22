# Trusted Document & Analytics Copilot

An internal copilot for construction project teams that answers questions over messy specs and meeting minutes **with sentence-level citations**, queries the project warehouse **read-only**, and **pauses for a person** before it changes anything.

Built to answer three questions a project owner asks before letting an LLM near their records:

1. *Can I check every answer?* Every answer cites the exact sentence it came from, and answers whose citations or numbers don't verify are withheld.
2. *Can it break my database?* SQL passes an allowlist guard, then runs on a read-only connection (DuckDB locally, a read-only service account plus a byte cap on BigQuery). Every query is written to a tamper-evident audit log.
3. *Will it act on its own?* Write tools (for example "create an RFI") stop the run until someone approves it. Runs survive restarts, and loops, spend and retries are bounded.

## Measured results

From `python -m evals.run_evals` (offline and deterministic; full output in [`evals/results/latest.md`](evals/results/latest.md)). Every tunable setting (abstention threshold, hierarchical weight) is tuned on the dev half of the golden set. Scores are reported on the held-out half: 47 questions, 37 answerable and 10 deliberately unanswerable.

| Retrieval / citation unit | Answer accuracy | Citation precision* | Abstains when the answer isn't there |
|---|---|---|---|
| Whole document (the "3-page blob") | 65% | **3%** | 70% |
| Fixed 600-character windows | 59% | 10% | 100% |
| Sentence units | 70% | 70% | 80% |
| **Sentence units + heading context (shipped)** | **78%** | **78%** | **80%** |
| Hierarchical (section score blended into sentence score) | 78% | 78% | 80% |

\* Citation precision: the share of cited text that is the gold sentence. A whole-document citation "contains" the answer but makes the reader find it.

The shipped setting's 95% bootstrap intervals are 65–89% for answer accuracy, 65–89% for citation precision, and 50–100% for abstention (only 10 unanswerable questions). The hierarchical retriever was tried as an improvement and did not beat the simpler shipped setting on this corpus, so it stays in the eval as a measured alternative.

| SQL guardrail | Result |
|---|---|
| DuckDB-dialect attacks blocked (DML/DDL, stacked statements, `ATTACH`/`COPY`/`PRAGMA`, file readers, schema-qualified access, CTE-wrapped `DELETE`, …) | **40 / 40** |
| Real analytics queries allowed and executed (joins, CTEs, window functions, `FILTER`, `GROUP BY ALL`) | **25 / 25** |
| BigQuery-dialect attacks blocked (`EXPORT DATA`, `EXECUTE IMMEDIATE`, scripting, `INFORMATION_SCHEMA.JOBS`, other projects, `EXTERNAL_QUERY`, `ML.PREDICT`, time travel, row-generator bombs) | **15 / 15** |
| BigQuery-dialect analytics queries allowed (`QUALIFY`, `SELECT * EXCEPT`, `COUNTIF`, `ARRAY_AGG`, `SAFE_CAST`, `USING`) | **8 / 8** (parsed and checked; not executed) |
| Hallucinated table or column names that got the right "did you mean" repair hint | **10 / 12** |
| Warehouse connection rejects writes even if the guard is bypassed | yes |

When the BigQuery set was first written, it found two real gaps: `FOR SYSTEM_TIME AS OF` time travel and `UNNEST(GENERATE_ARRAY(1, 100000000))` row bombs. Both are now blocked, and the set guards against regressions.

CI runs 26 tests and this eval on every push, and **fails the build if any metric in [`evals/thresholds.json`](evals/thresholds.json) drops below its floor**.

These numbers come from the offline extractive answerer, which needs no API key. `python -m evals.run_evals --live` runs the same golden set through Claude using the Messages API's built-in citations: retrieved sentences are sent as one document with a content block per sentence, so every citation maps back to a sentence id and then passes the same verifier. The live run has not been done for these numbers.

## Architecture

```mermaid
flowchart LR
  U[Project team] --> CLI[CLI / API]
  CLI --> AG[Agent loop<br/>limits: steps, tool calls, $]
  AG -->|plan| LLM[(Claude)]
  AG --> T1[search_docs]
  AG --> T2[query_warehouse]
  AG --> T3[create_rfi<br/>write tool]
  T1 --> IDX[BM25 index<br/>sentence units + headings]
  IDX --> DOCS[(Specs, minutes)]
  T1 --> V[Citation verifier<br/>ids in context, numbers in cited text]
  T2 --> G[SQL guard<br/>1 SELECT, allowlisted tables/cols,<br/>no side-effect funcs, LIMIT]
  G --> WH[(Warehouse<br/>read-only conn / SA + byte cap)]
  T3 --> HITL{Approval queue<br/>run paused + persisted}
  HITL -->|approve| OPS[(Ops DB)]
  HITL -->|reject| AG
  G --> AUD[(Hash-chained audit log)]
  HITL --> AUD
  EV[Eval harness + thresholds] -. CI gate .-> CLI
```

| Piece | File | Notes |
|---|---|---|
| Citation units and chunkers | `copilot/corpus.py` | Each sentence gets an id `doc:section:n`. Headings are indexed but not cited. |
| Retrieval | `copilot/retrieve.py` | Dependency-free BM25 with light stemming, plus a hierarchical (section then sentence) variant. Unseen query terms count against coverage, which drives abstention. |
| Answering and verification | `copilot/answer.py` | Offline extractive answerer; `ClaudeCitationsAnswerer` (Messages API citations over sentence blocks); `ClaudeAnswerer` (structured JSON). All pass through `verify()`. |
| SQL guard | `copilot/sql_guard.py` | Built on sqlglot. Allowlist first, with `difflib` repair hints for guessed names. |
| Warehouses | `copilot/warehouse.py` | DuckDB opened `read_only=True`. BigQuery: dry run, then `maximum_bytes_billed`. |
| Text-to-SQL | `copilot/nl2sql.py` | At most 2 repair rounds for schema mistakes. Policy violations are never retried. |
| Agent + approvals | `copilot/agent.py` | Manual Messages API tool loop. Tool inputs are schema-checked before anything runs. Write tools pause the run (SQLite). Idempotent approval, retry circuit breaker. |
| HTTP API | `copilot/server.py` | Stdlib WSGI for Cloud Run; bearer token (`COPILOT_API_TOKEN`), 64 KB body limit, JSON errors. |
| Audit | `copilot/audit.py` | Append-only JSONL. Each record hashes the previous one, so any edit breaks `verify()`. |

## Run it

```bash
pip install -e .[dev]
python -m data.seed data/warehouse.duckdb      # synthetic warehouse (5 tables)
python -m pytest -q                            # 26 tests
python -m evals.run_evals                      # eval + regression gate

python -m copilot.cli ask "What is the maximum free fall of concrete?"
python -m copilot.cli sql --raw "SELECT trade, avg(days_open) FROM rfis GROUP BY trade"
python -m copilot.cli sql --raw "DROP TABLE rfis"   # blocked and audited
```

Live mode (Claude) needs Anthropic credentials: `ant auth login`, or set `ANTHROPIC_API_KEY`.

```bash
python -m copilot.cli ask --live "How long is the plaza deck flood test?"
python -m copilot.cli agent "Which trade has the slowest RFI turnaround? Draft an RFI to that trade's foreman asking why."
python -m copilot.cli approvals
python -m copilot.cli approve <run_id> --by pm@example.com          # or --reject --note "duplicate"
```

HTTP API for Cloud Run: `python -m copilot.server` (see `Dockerfile` and [`deploy/cloudrun.md`](deploy/cloudrun.md); not deployed, because it creates billable resources).

BigQuery: `pip install -e .[bigquery]`, then use `BigQueryWarehouse(project, dataset, max_bytes=...)` with a service account that has only `roles/bigquery.dataViewer` on the dataset and `roles/bigquery.jobUser` on the project.

## Data

The specs, meeting minutes and warehouse rows are a **synthetic test corpus** for a fictional project called "Harbor Point Residences", written to look like real CSI-format specs and OAC minutes. The project includes no client data. The corpus has 8 documents (5 spec sections, meeting minutes, an RFI log excerpt) and 170 sentences. The golden set (`evals/golden_qa.jsonl`) has 74 answerable and 20 unanswerable questions. Each answerable question names its gold sentence, and the harness checks that it matches exactly one sentence.

## Known limits

- The held-out set is small (47 questions), so one question moves a score by about 2-3 points; the bootstrap intervals above show how wide the uncertainty is. Add real questions before trusting small differences.
- The offline answerer still answers 2 of the 10 unanswerable test questions ("When is substantial completion scheduled?" gets a sentence that mentions substantial completion but gives no date). This is the main reason to run `--live` and keep the abstention threshold in the CI gate.
- The SQL guard is the first of three layers, not the only one. Run it with the read-only connection or service account in every environment.

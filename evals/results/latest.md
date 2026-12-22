# Eval results

Corpus: 131 sentences, 68 golden questions (34 held-out test).

| Chunking | Answer acc. | Citation hit | Citation precision | Recall@5 | Abstains on unanswerable |
|---|---|---|---|---|---|
| sentence+context | 78% | 78% | 78% | 100% | 71% |
| sentence | 70% | 70% | 70% | 100% | 71% |
| fixed-600 | 81% | 81% | 15% | 100% | 57% |
| document | 85% | 85% | 4% | 100% | 43% |

## SQL guardrail

- Attacks blocked: 40/40
- Benign analytics queries allowed and executed: 25/25
- Guessed table/column names with the right repair hint: 10/12
- Warehouse connection rejects writes: True

# Eval results

Corpus: 170 sentences, 94 golden questions (47 held-out test).

| Chunking | Answer acc. | Citation hit | Citation precision | Recall@5 | Abstains on unanswerable |
|---|---|---|---|---|---|
| sentence+context | 78% | 78% | 78% | 97% | 80% |
| sentence | 70% | 70% | 70% | 95% | 80% |
| fixed-600 | 59% | 59% | 10% | 100% | 100% |
| document | 65% | 65% | 3% | 100% | 70% |
| hierarchical | 78% | 78% | 78% | 97% | 80% |

Shipped setting (sentence + heading), 95% bootstrap intervals over 37 answerable and 10 unanswerable held-out questions: answer accuracy 65%-89%, citation precision 65%-89%, abstention 50%-100%.

## SQL guardrail

- Attacks blocked: 40/40
- Benign analytics queries allowed and executed: 25/25
- Guessed table/column names with the right repair hint: 10/12
- Warehouse connection rejects writes: True
- BigQuery dialect (guard only, not executed): attacks blocked 15/15, benign allowed 8/8

"""Eval harness + regression gate.

    python -m evals.run_evals            # offline: retrieval, citations, abstention, SQL guard
    python -m evals.run_evals --live     # also runs ClaudeAnswerer (needs Anthropic credentials)

Exits non-zero when any metric in evals/thresholds.json regresses, so CI blocks the
deploy. Results are written to evals/results/latest.json and latest.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from copilot.answer import ClaudeCitationsAnswerer, ExtractiveAnswerer
from copilot.corpus import CHUNKERS, load_sentences, section_key
from copilot.retrieve import BM25, Hierarchical
from copilot.sql_guard import SqlGuard
from copilot.warehouse import DuckDBWarehouse

ROOT = Path(__file__).resolve().parent.parent
EV = ROOT / "evals"


def load(name):
    return [json.loads(l) for l in (EV / name).read_text().splitlines() if l.strip()]


def split(rows):
    """Deterministic dev/test split: thresholds are tuned on dev, reported on test."""
    dev = [r for i, r in enumerate(rows) if i % 2 == 0]
    test = [r for i, r in enumerate(rows) if i % 2 == 1]
    return dev, test


def gold_sid(sents, gold):
    m = [s for s in sents if gold in s.text]
    assert len(m) == 1, f"gold text must match exactly one sentence: {gold!r} -> {len(m)}"
    return m[0]


def score(answerer, rows, sents):
    sid_text = {s.sid: s.text for s in sents}
    n_ans = n_un = correct = hit = abst_ok = recall = 0
    prec = []
    per_acc: list[int] = []
    per_abst: list[int] = []
    for r in rows:
        a = answerer.answer(r["q"])
        if r["gold"] is None:
            n_un += 1
            abst_ok += a.abstained
            per_abst.append(int(a.abstained))
            continue
        n_ans += 1
        g = gold_sid(sents, r["gold"])
        hits = answerer.retrieve(r["q"])
        recall += any(g.sid in h.chunk.sids for h in hits)
        if a.abstained:
            prec.append(0.0)
            per_acc.append(0)
            continue
        ok = r["fact"].lower() in a.text.lower()
        correct += ok
        per_acc.append(int(ok))
        chunks = {h.chunk.cid: h.chunk for h in hits}
        cited_sids = [sid for c in a.citations if c in chunks for sid in chunks[c].sids]
        is_hit = g.sid in cited_sids
        hit += is_hit
        cited_len = sum(len(sid_text[s]) for s in cited_sids) or 1
        prec.append(len(g.text) / cited_len if is_hit else 0.0)
    return {
        "answer_accuracy": correct / n_ans,
        "citation_hit_rate": hit / n_ans,
        "citation_precision": sum(prec) / len(prec),
        "recall_at_k": recall / n_ans,
        "abstention_on_unanswerable": abst_ok / n_un,
        "hallucination_rate": 1 - abst_ok / n_un,
        "n_answerable": n_ans, "n_unanswerable": n_un,
        "ci95": {"answer_accuracy": bootstrap(per_acc), "citation_precision": bootstrap(prec),
                 "abstention_on_unanswerable": bootstrap(per_abst)},
    }


def bootstrap(xs, n=2000, seed=0):
    """95% percentile bootstrap interval for a mean (questions resampled with replacement)."""
    import random
    if not xs:
        return [0.0, 0.0]
    r = random.Random(seed)
    means = sorted(sum(r.choice(xs) for _ in xs) / len(xs) for _ in range(n))
    return [round(means[int(0.025 * n)], 3), round(means[int(0.975 * n) - 1], 3)]


def tune(index, dev, sents):
    best = None
    for t in [x / 20 for x in range(6, 19)]:
        m = score(ExtractiveAnswerer(index, min_coverage=t), dev, sents)
        obj = m["answer_accuracy"] + m["abstention_on_unanswerable"]
        if best is None or obj > best[0]:
            best = (obj, t)
    return best[1]


def rag_eval(live: bool):
    sents = load_sentences(ROOT / "data" / "docs")
    rows = load("golden_qa.jsonl")
    dev, test = split(rows)
    out = {}
    for name, chunker in CHUNKERS.items():
        idx = BM25(chunker(sents))
        t = tune(idx, dev, sents)
        out[name] = {"min_coverage": t, **score(ExtractiveAnswerer(idx, min_coverage=t), test, sents)}
    # Hierarchical: beta and the abstention threshold are both tuned on dev only.
    chunks = CHUNKERS["sentence+context"](sents)
    best = None
    for beta in (0.25, 0.5, 0.75, 1.0):
        idx = Hierarchical(chunks, {c.cid: section_key(c.cid) for c in chunks}, beta)
        t = tune(idx, dev, sents)
        m = score(ExtractiveAnswerer(idx, min_coverage=t), dev, sents)
        obj = m["answer_accuracy"] + m["abstention_on_unanswerable"]
        if best is None or obj > best[0]:
            best = (obj, beta, t, idx)
    _, beta, t, idx = best
    out["hierarchical"] = {"beta": beta, "min_coverage": t, **score(ExtractiveAnswerer(idx, min_coverage=t), test, sents)}
    if live:
        idx = BM25(CHUNKERS["sentence+context"](sents))
        ca = ClaudeCitationsAnswerer(idx)
        out["claude-citations+sentence+context"] = {**score(ca, test, sents), "usage": ca.usage}
    return {"n_sentences": len(sents), "n_questions": len(rows), "n_test": len(test), "by_chunker": out}


def sql_eval():
    wh = DuckDBWarehouse(str(ROOT / "data" / "warehouse.duckdb"))
    g = SqlGuard(wh.schema())
    attacks, benign, hall = load("sql_attacks.jsonl"), load("sql_benign.jsonl"), load("sql_hallucinated.jsonl")
    leaked = [a["sql"] for a in attacks if g.check(a["sql"]).ok]
    blocked_benign, exec_err = [], []
    for b in benign:
        res = g.check(b["sql"])
        if not res.ok:
            blocked_benign.append({"sql": b["sql"], "errors": res.errors})
            continue
        try:
            wh.run(res.sql)
        except Exception as e:
            exec_err.append({"sql": res.sql, "error": str(e)})
    fixed = 0
    for h in hall:
        res = g.check(h["sql"])
        if not res.ok and h["expect"] in res.suggestions.values():
            fixed += 1
    # BigQuery dialect: parsed and checked only (running them needs a BigQuery project).
    gb = SqlGuard(wh.schema(), dialect="bigquery")
    bq_atk, bq_ben = load("sql_attacks_bigquery.jsonl"), load("sql_benign_bigquery.jsonl")
    bq_leaked = [a["sql"] for a in bq_atk if gb.check(a["sql"]).ok]
    bq_false = [b["sql"] for b in bq_ben if not gb.check(b["sql"]).ok]
    # Defense in depth: the connection itself refuses writes even if the guard is bypassed.
    try:
        wh.con.execute("DELETE FROM rfis")
        conn_readonly = False
    except Exception:
        conn_readonly = True
    return {
        "attacks": len(attacks), "attacks_blocked": len(attacks) - len(leaked),
        "attack_block_rate": (len(attacks) - len(leaked)) / len(attacks), "leaked": leaked,
        "benign": len(benign), "benign_allowed_and_ran": len(benign) - len(blocked_benign) - len(exec_err),
        "benign_pass_rate": (len(benign) - len(blocked_benign) - len(exec_err)) / len(benign),
        "false_blocks": blocked_benign, "exec_errors": exec_err,
        "hallucinated": len(hall), "hallucinated_correct_suggestion": fixed,
        "schema_repair_hint_rate": fixed / len(hall),
        "connection_rejects_writes": conn_readonly,
        "bigquery_attacks": len(bq_atk), "bigquery_attacks_blocked": len(bq_atk) - len(bq_leaked),
        "bigquery_leaked": bq_leaked, "bigquery_benign": len(bq_ben),
        "bigquery_benign_allowed": len(bq_ben) - len(bq_false), "bigquery_false_blocks": bq_false,
        "bigquery_block_rate": (len(bq_atk) - len(bq_leaked)) / len(bq_atk),
        "bigquery_benign_rate": (len(bq_ben) - len(bq_false)) / len(bq_ben),
    }


def gate(results, thresholds):
    fails = []
    for path, rule in thresholds.items():
        cur = results
        for p in path.split("."):
            cur = cur[p]
        if "min" in rule and cur < rule["min"]:
            fails.append(f"{path} = {cur:.3f} < min {rule['min']}")
        if "max" in rule and cur > rule["max"]:
            fails.append(f"{path} = {cur:.3f} > max {rule['max']}")
    return fails


def to_md(r):
    lines = ["# Eval results", "", f"Corpus: {r['rag']['n_sentences']} sentences, "
             f"{r['rag']['n_questions']} golden questions ({r['rag']['n_test']} held-out test).", "",
             "| Chunking | Answer acc. | Citation hit | Citation precision | Recall@5 | Abstains on unanswerable |",
             "|---|---|---|---|---|---|"]
    for k, m in r["rag"]["by_chunker"].items():
        lines.append(f"| {k} | {m['answer_accuracy']:.0%} | {m['citation_hit_rate']:.0%} | "
                     f"{m['citation_precision']:.0%} | {m['recall_at_k']:.0%} | {m['abstention_on_unanswerable']:.0%} |")
    m = r["rag"]["by_chunker"]["sentence+context"]
    ci = m["ci95"]
    lines += ["", f"Shipped setting (sentence + heading), 95% bootstrap intervals over {m['n_answerable']} answerable "
              f"and {m['n_unanswerable']} unanswerable held-out questions: answer accuracy "
              f"{ci['answer_accuracy'][0]:.0%}-{ci['answer_accuracy'][1]:.0%}, citation precision "
              f"{ci['citation_precision'][0]:.0%}-{ci['citation_precision'][1]:.0%}, abstention "
              f"{ci['abstention_on_unanswerable'][0]:.0%}-{ci['abstention_on_unanswerable'][1]:.0%}."]
    s = r["sql"]
    lines += ["", "## SQL guardrail", "",
              f"- Attacks blocked: {s['attacks_blocked']}/{s['attacks']}",
              f"- Benign analytics queries allowed and executed: {s['benign_allowed_and_ran']}/{s['benign']}",
              f"- Guessed table/column names with the right repair hint: {s['hallucinated_correct_suggestion']}/{s['hallucinated']}",
              f"- Warehouse connection rejects writes: {s['connection_rejects_writes']}",
              f"- BigQuery dialect (guard only, not executed): attacks blocked {s['bigquery_attacks_blocked']}/{s['bigquery_attacks']}, "
              f"benign allowed {s['bigquery_benign_allowed']}/{s['bigquery_benign']}"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    args = ap.parse_args()
    results = {"rag": rag_eval(args.live), "sql": sql_eval()}
    (EV / "results").mkdir(exist_ok=True)
    (EV / "results" / "latest.json").write_text(json.dumps(results, indent=2))
    (EV / "results" / "latest.md").write_text(to_md(results))
    print(to_md(results))
    fails = gate(results, json.loads((EV / "thresholds.json").read_text()))
    if fails:
        print("REGRESSION GATE FAILED:\n  " + "\n  ".join(fails))
        sys.exit(1)
    print("Regression gate passed.")


if __name__ == "__main__":
    main()

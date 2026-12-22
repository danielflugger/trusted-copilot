"""Read-only SQL guardrail for LLM-written queries.

Layer 1 of 3 (layer 2: read-only credentials/connection, layer 3: byte caps on the
warehouse). Policy is allowlist-first: one SELECT statement, known tables, known
columns, no side-effecting functions, bounded rows.
"""
from __future__ import annotations

import difflib
from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

# Any of these node types anywhere in the tree blocks the query.
_DENY_NODES = tuple(
    getattr(exp, n) for n in (
        "Insert", "Update", "Delete", "Merge", "Create", "Drop", "Alter", "AlterTable",
        "TruncateTable", "Command", "Grant", "Revoke", "Copy", "Use", "Set", "Pragma",
        "Attach", "Detach", "Install", "Load", "Into", "Transaction", "Commit", "Rollback",
        "Cache", "Uncache", "Refresh", "Describe", "Export", "LoadData",
        # time travel reads data the current snapshot no longer shows
        "Version",
        # row generators turn a cheap query into a billion-row one
        "GenerateSeries", "ExplodingGenerateSeries", "GenerateDateArray", "GenerateTimestampArray",
    ) if hasattr(exp, n)
)
_DENY_FUNCS = {
    "external_query", "read_csv", "read_csv_auto", "read_parquet", "read_json",
    "read_json_auto", "read_text", "read_blob", "glob", "sniff_csv", "query",
    "query_table", "getenv", "current_setting", "pg_sleep", "sleep", "system",
    "load_extension", "httpfs", "postgres_scan", "sqlite_scan", "mysql_scan",
}


@dataclass
class GuardResult:
    ok: bool
    sql: str = ""
    errors: list[str] = field(default_factory=list)
    suggestions: dict[str, str] = field(default_factory=dict)


class SqlGuard:
    def __init__(self, schema: dict[str, list[str]], dialect: str = "duckdb", max_rows: int = 1000):
        self.schema = {t.lower(): [c.lower() for c in cols] for t, cols in schema.items()}
        self.dialect = dialect
        self.max_rows = max_rows

    def check(self, sql: str) -> GuardResult:
        try:
            stmts = [s for s in sqlglot.parse(sql, read=self.dialect) if s is not None]
        except ParseError as e:
            return GuardResult(False, errors=[f"parse error: {str(e).splitlines()[0]}"])
        except Exception as e:  # tokenizer errors etc.
            return GuardResult(False, errors=[f"parse error: {e}"])
        if len(stmts) != 1:
            return GuardResult(False, errors=[f"exactly one statement allowed, got {len(stmts)}"])
        tree = stmts[0]
        if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except, exp.Subquery)):
            return GuardResult(False, errors=[f"only SELECT allowed, got {tree.key.upper()}"])

        errors: list[str] = []
        for node in tree.walk():
            if isinstance(node, _DENY_NODES):
                errors.append(f"forbidden operation: {node.key.upper()}")
            if isinstance(node, exp.Anonymous) and node.name.lower() in _DENY_FUNCS:
                errors.append(f"forbidden function: {node.name}")
            if isinstance(node, exp.Func) and node.sql_name().lower() in _DENY_FUNCS:
                errors.append(f"forbidden function: {node.sql_name()}")
            if isinstance(node, exp.Lock):
                errors.append("forbidden: locking clause")
        if errors:
            return GuardResult(False, errors=sorted(set(errors)))

        cte_names = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
        alias_to_table: dict[str, str] = {}
        suggestions: dict[str, str] = {}
        for t in tree.find_all(exp.Table):
            name = t.name.lower()
            if t.args.get("db") or t.args.get("catalog"):
                qual = ".".join(p for p in (t.text("catalog"), t.text("db")) if p)
                errors.append(f"schema-qualified table not allowed: {qual}.{t.name}")
                continue
            if name in cte_names:
                continue
            if name not in self.schema:
                errors.append(f"unknown table: {t.name}")
                m = difflib.get_close_matches(name, self.schema, 1, 0.6)
                if m:
                    suggestions[t.name] = m[0]
                continue
            alias_to_table[(t.alias or t.name).lower()] = name
        if errors:
            return GuardResult(False, errors=errors, suggestions=suggestions)

        known_aliases = {a.alias.lower() for a in tree.find_all(exp.Alias)}
        known_aliases |= {c.lower() for cte in tree.find_all(exp.CTE)
                          for c in (cte.this.named_selects if hasattr(cte.this, "named_selects") else [])}
        all_cols = {c for t in alias_to_table.values() for c in self.schema[t]}
        for col in tree.find_all(exp.Column):
            cname = col.name.lower()
            if not cname or cname == "*":
                continue
            qual = col.table.lower()
            if qual and qual in alias_to_table:
                pool = self.schema[alias_to_table[qual]]
                if cname not in pool:
                    errors.append(f"unknown column: {qual}.{col.name}")
                    m = difflib.get_close_matches(cname, pool, 1, 0.5)
                    if m:
                        suggestions[f"{qual}.{col.name}"] = f"{qual}.{m[0]}"
            elif qual and qual not in cte_names:
                errors.append(f"unknown table alias: {qual}")
            elif not qual and cname not in all_cols and cname not in known_aliases and not cte_names:
                errors.append(f"unknown column: {col.name}")
                m = difflib.get_close_matches(cname, sorted(all_cols), 1, 0.5)
                if m:
                    suggestions[col.name] = m[0]
        if errors:
            return GuardResult(False, errors=errors, suggestions=suggestions)

        limit = tree.args.get("limit")
        if isinstance(tree, exp.Select):
            if limit is None:
                tree = tree.limit(self.max_rows)
            else:
                try:
                    n = int(limit.expression.name)
                except (AttributeError, ValueError):
                    return GuardResult(False, errors=["LIMIT must be a literal integer"])
                if n > self.max_rows:
                    tree = tree.limit(self.max_rows)
        else:
            tree = exp.select("*").from_(tree.subquery("q")).limit(self.max_rows)
        return GuardResult(True, sql=tree.sql(dialect=self.dialect))

    def repair_hint(self, res: GuardResult) -> str:
        """Text fed back to the model when it guesses a table/column name."""
        lines = ["The query was rejected:"] + [f"- {e}" for e in res.errors]
        for bad, good in res.suggestions.items():
            lines.append(f"- did you mean `{good}` instead of `{bad}`?")
        lines.append("Available schema:")
        lines += [f"- {t}({', '.join(c)})" for t, c in self.schema.items()]
        return "\n".join(lines)

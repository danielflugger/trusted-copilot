"""Warehouse backends. Both are read-only at the connection/credential level, so the
SQL guard is never the only line of defense."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[tuple]
    bytes_processed: int | None = None


class DuckDBWarehouse:
    """Local stand-in for BigQuery: the database file is opened read-only."""

    dialect = "duckdb"

    def __init__(self, path: str):
        import duckdb
        self.con = duckdb.connect(path, read_only=True)

    def schema(self) -> dict[str, list[str]]:
        rows = self.con.execute(
            "select table_name, column_name from information_schema.columns "
            "where table_schema='main' order by table_name, ordinal_position").fetchall()
        out: dict[str, list[str]] = {}
        for t, c in rows:
            out.setdefault(t, []).append(c)
        return out

    def run(self, sql: str) -> QueryResult:
        cur = self.con.execute(sql)
        return QueryResult([d[0] for d in cur.description], cur.fetchall())


class BigQueryWarehouse:
    """BigQuery backend.

    Run it as a service account that has only roles/bigquery.dataViewer on the
    dataset and roles/bigquery.jobUser on the project. Every query is dry-run
    first and rejected above ``max_bytes``; the real job also carries
    ``maximum_bytes_billed`` so BigQuery itself enforces the cap.
    """

    dialect = "bigquery"

    def __init__(self, project: str, dataset: str, max_bytes: int = 1_000_000_000):
        from google.cloud import bigquery  # optional dependency: pip install .[bigquery]
        self.bq = bigquery
        self.client = bigquery.Client(project=project)
        self.dataset = dataset
        self.max_bytes = max_bytes

    def schema(self) -> dict[str, list[str]]:
        out = {}
        for t in self.client.list_tables(self.dataset):
            tbl = self.client.get_table(t)
            out[t.table_id] = [f.name for f in tbl.schema]
        return out

    def run(self, sql: str) -> QueryResult:
        cfg = self.bq.QueryJobConfig(
            dry_run=True, use_query_cache=False,
            default_dataset=f"{self.client.project}.{self.dataset}")
        dry = self.client.query(sql, job_config=cfg)
        if dry.total_bytes_processed > self.max_bytes:
            raise PermissionError(
                f"query would scan {dry.total_bytes_processed:,} bytes (cap {self.max_bytes:,})")
        cfg = self.bq.QueryJobConfig(
            maximum_bytes_billed=self.max_bytes,
            default_dataset=f"{self.client.project}.{self.dataset}")
        job = self.client.query(sql, job_config=cfg)
        rows = list(job.result())
        cols = [f.name for f in job.result().schema] if rows else []
        return QueryResult(cols, [tuple(r.values()) for r in rows], job.total_bytes_processed)

"""Build the synthetic warehouse (DuckDB file standing in for a BigQuery dataset).

Deterministic: same seed, same rows. All names and figures are synthetic.
Usage: python -m data.seed data/warehouse.duckdb
"""
import random
import sys
from datetime import date, timedelta

import duckdb

TRADES = ["concrete", "waterproofing", "door hardware", "hvac", "electrical", "plumbing", "framing"]
STATUSES = ["open", "answered", "closed"]
CODES = ["A", "B", "C", "D"]


def build(path: str, seed: int = 7) -> None:
    r = random.Random(seed)
    con = duckdb.connect(path)
    for t in ("projects", "rfis", "submittals", "change_orders", "inspections"):
        con.execute(f"drop table if exists {t}")
    con.execute("""create table projects(project_id int, name varchar, borough varchar,
        units int, start_date date, budget_usd bigint)""")
    con.execute("""create table rfis(rfi_id int, project_id int, trade varchar, subject varchar,
        status varchar, opened date, answered date, days_open int)""")
    con.execute("""create table submittals(submittal_id varchar, project_id int, spec_section varchar,
        trade varchar, action_code varchar, submitted date, returned date, review_days int)""")
    con.execute("""create table change_orders(co_id int, project_id int, trade varchar,
        reason varchar, amount_usd bigint, approved boolean, approved_date date)""")
    con.execute("""create table inspections(inspection_id int, project_id int, kind varchar,
        result varchar, inspected date, floor int)""")
    projects = [(1, "Harbor Point Residences", "Brooklyn", 212, date(2025, 3, 3), 98_000_000),
                (2, "Elm Yard Lofts", "Queens", 96, date(2025, 9, 15), 41_500_000),
                (3, "Riverside Clinic Fitout", "Manhattan", 0, date(2026, 1, 12), 7_200_000)]
    con.executemany("insert into projects values (?,?,?,?,?,?)", projects)
    rfi_id = co_id = insp_id = 0
    for pid, _, _, _, start, _ in projects:
        for _ in range(r.randint(40, 90)):
            rfi_id += 1
            opened = start + timedelta(days=r.randint(0, 300))
            status = r.choices(STATUSES, [2, 3, 5])[0]
            days = r.randint(1, 25)
            answered = None if status == "open" else opened + timedelta(days=days)
            con.execute("insert into rfis values (?,?,?,?,?,?,?,?)",
                        (rfi_id, pid, r.choice(TRADES), f"RFI {rfi_id} clarification",
                         status, opened, answered, None if status == "open" else days))
        for i in range(r.randint(30, 60)):
            sec = r.choice(["033000", "071300", "087100", "230593", "260519", "221116"])
            sub = start + timedelta(days=r.randint(0, 280))
            rd = r.randint(3, 20)
            con.execute("insert into submittals values (?,?,?,?,?,?,?,?)",
                        (f"{sec}-{i:03d}", pid, sec, r.choice(TRADES),
                         r.choices(CODES, [4, 3, 2, 1])[0], sub, sub + timedelta(days=rd), rd))
        for _ in range(r.randint(8, 20)):
            co_id += 1
            approved = r.random() < 0.7
            con.execute("insert into change_orders values (?,?,?,?,?,?,?)",
                        (co_id, pid, r.choice(TRADES),
                         r.choice(["owner request", "unforeseen condition", "design error", "code change"]),
                         r.randint(2, 180) * 1000, approved,
                         start + timedelta(days=r.randint(30, 330)) if approved else None))
        for _ in range(r.randint(20, 40)):
            insp_id += 1
            con.execute("insert into inspections values (?,?,?,?,?,?)",
                        (insp_id, pid, r.choice(["rebar", "concrete", "waterproofing", "framing", "fire stopping"]),
                         r.choices(["pass", "fail"], [4, 1])[0],
                         start + timedelta(days=r.randint(10, 320)), r.randint(1, 12)))
    con.close()


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "data/warehouse.duckdb")

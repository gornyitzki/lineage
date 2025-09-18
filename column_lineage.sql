#!/usr/bin/env python3
"""
Compute column-level lineage for a specific table.column from a large SQL file,
but do it fast by first trimming to only the upstream statements for that table.

Requires: sqllineage>=1.5
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict, deque
from typing import Iterable, List, Set, Tuple

from sqllineage.runner import LineageRunner
from sqllineage.utils.helpers import split as sql_split


# ---------------------------
# Name handling / normalization
# ---------------------------

def _clean_identifier(s: str) -> str:
    """Lowercase, strip quotes/brackets/backticks; collapse whitespace."""
    s = s.strip().lower()
    if s.startswith(("\"", "'", "`", "[")) and s.endswith(("\"", "'", "`", "]")):
        s = s[1:-1]
    return s.replace("\n", " ").replace("\r", " ").strip()


def _table_key_from_str(s: str) -> str:
    """
    Convert a sqllineage table str (e.g., '<default>.foo.bar' or 'db.schema.tbl')
    into a normalized key 'db.schema.tbl' (or 'schema.tbl' / 'tbl' if unqualified).
    """
    s = _clean_identifier(s)
    # Strip the '<default>.' prefix if present
    s = s.replace("<default>.", "")
    return s


def _suffix_matches(candidate: str, target: str) -> bool:
    """
    True if candidate table name matches target by suffix:
    e.g., candidate 'db1.schema1.tableA' matches 'schema1.tablea' or 'tablea'
    """
    c_parts = candidate.split(".")
    t_parts = target.split(".")
    if len(t_parts) > len(c_parts):
        return False
    return c_parts[-len(t_parts):] == t_parts


# ---------------------------
# Table-level indexing
# ---------------------------

def analyze_statement_tables(stmt: str, dialect: str, silent_mode: bool) -> Tuple[Set[str], Set[str]]:
    """
    Return (reads, writes) as sets of normalized table keys for a single statement.
    """
    lr = LineageRunner(stmt, dialect=dialect, silent_mode=silent_mode)
    reads = {_table_key_from_str(str(t)) for t in lr.source_tables}
    writes = {_table_key_from_str(str(t)) for t in lr.target_tables}
    return reads, writes


def build_stmt_index(statements: List[str], dialect: str, silent_mode: bool):
    """
    Build:
      - stmt_reads[i]: set of tables read by statement i
      - stmt_writes[i]: set of tables written by statement i
      - table_to_writing_stmt[table]: list of indices that write that table
    """
    stmt_reads: List[Set[str]] = []
    stmt_writes: List[Set[str]] = []
    table_to_writing_stmt: defaultdict[str, List[int]] = defaultdict(list)

    for i, stmt in enumerate(statements):
        reads, writes = analyze_statement_tables(stmt, dialect, silent_mode)
        stmt_reads.append(reads)
        stmt_writes.append(writes)
        for t in writes:
            table_to_writing_stmt[t].append(i)

    return stmt_reads, stmt_writes, table_to_writing_stmt


# ---------------------------
# Upstream subgraph selection
# ---------------------------

def find_upstream_stmt_indices(
    statements: List[str],
    stmt_reads: List[Set[str]],
    stmt_writes: List[Set[str]],
    table_to_writing_stmt: dict[str, List[int]],
    target_table: str,
) -> List[int]:
    """
    Starting from target_table, walk *backwards*:
    - include any statements that write target_table
    - then, for each included statement, for each source table it reads,
      include statements that write those source tables, and so on.
    """
    target_key = _table_key_from_str(target_table)
    # Pre-compute all known tables for suffix matches
    all_written_tables = list(table_to_writing_stmt.keys())

    def writers_for(table_key: str) -> Iterable[int]:
        # Try exact match first
        if table_key in table_to_writing_stmt:
            yield from table_to_writing_stmt[table_key]
            return
        # Fall back to suffix match (handles unqualified inputs)
        for tk in all_written_tables:
            if _suffix_matches(tk, table_key):
                yield from table_to_writing_stmt[tk]

    # Seed: any statement that writes the target table
    q: deque[int] = deque()
    picked: Set[int] = set()

    for idx in writers_for(target_key):
        picked.add(idx)
        q.append(idx)

    # If nothing writes target_table (e.g., it's only a source), nothing is upstream
    while q:
        i = q.popleft()
        for src_tbl in stmt_reads[i]:
            for j in writers_for(src_tbl):
                if j not in picked:
                    picked.add(j)
                    q.append(j)

    return sorted(picked)


# ---------------------------
# Column-level lineage on trimmed SQL
# ---------------------------

def run_column_lineage(sql_text: str, dialect: str, silent_mode: bool):
    lr = LineageRunner(sql_text, dialect=dialect, silent_mode=silent_mode)
    return lr.get_column_lineage(
        # keep default behavior; you can expose these flags if you like
        exclude_path_ending_in_subquery=True,
        exclude_subquery_columns=False,
    )


def filter_paths_for_target_column(paths, table: str, column: str):
    """
    `paths` is a list of tuples, each a lineage path of Column objects (src..tgt).
    We keep those whose *target* column matches table.column.
    """
    tgt_table_key = _table_key_from_str(table)
    tgt_col_key = _clean_identifier(column)

    def col_matches(col) -> bool:
        # Column has attributes .name and .table (which is a Table)
        col_name = _clean_identifier(col.raw_name if hasattr(col, "raw_name") else col.name)
        tbl = getattr(col, "table", None)
        tbl_str = _table_key_from_str(str(tbl)) if tbl is not None else ""
        # suffix match on table and exact match on column
        return _suffix_matches(tbl_str, tgt_table_key) and (col_name == tgt_col_key)

    return [p for p in paths if p and col_matches(p[-1])]


# ---------------------------
# Glue / CLI
# ---------------------------

def main():
    ap = argparse.ArgumentParser(description="Fast column-lineage for a single table.column on large SQL files.")
    ap.add_argument("sql_file", help="Path to the input SQL file.")
    ap.add_argument("table", help="Target table for upstream pruning, e.g. db.schema.tableA or tableA")
    ap.add_argument("column", help="Target column name on that table, e.g. columnX")
    ap.add_argument("-o", "--out-sql", default=None, help="Write the trimmed upstream SQL here (default: alongside input).")
    ap.add_argument("--dialect", default="ansi", help="SQL dialect for sqllineage (default: ansi)")
    ap.add_argument("--silent", action="store_true", help="Skip analysis for unknown statements instead of raising.")
    args = ap.parse_args()

    with open(args.sql_file, "r", encoding="utf-8") as f:
        full_sql = f.read()

    # 1) Split into statements (sqllineage splitter handles comments etc.)
    statements = [s for s in (sql_split(full_sql.strip()) or []) if s.strip()]
    if not statements:
        print("No SQL statements found.", file=sys.stderr)
        sys.exit(2)

    # 2) Build fast table-level index per statement
    stmt_reads, stmt_writes, table_to_writing_stmt = build_stmt_index(
        statements, dialect=args.dialect, silent_mode=args.silent
    )

    # 3) Backtrack upstream of the target table
    keep_idxs = find_upstream_stmt_indices(
        statements, stmt_reads, stmt_writes, table_to_writing_stmt, target_table=args.table
    )

    if not keep_idxs:
        print(
            "Warning: no upstream statements found that *write* the target table. "
            "Running column lineage on empty subset will return nothing.",
            file=sys.stderr,
        )

    trimmed_sql = ";\n\n".join(statements[i].strip().rstrip(";") for i in keep_idxs) + (";" if keep_idxs else "")

    # 4) Optionally write the subset file
    out_sql = args.out_sql
    if out_sql is None:
        base, ext = os.path.splitext(args.sql_file)
        out_sql = f"{base}.upstream_only{ext or '.sql'}"
    with open(out_sql, "w", encoding="utf-8") as f:
        f.write(trimmed_sql)

    # 5) Run column-level lineage only on the trimmed SQL
    paths = run_column_lineage(trimmed_sql, dialect=args.dialect, silent_mode=args.silent)
    filtered = filter_paths_for_target_column(paths, table=args.table, column=args.column)

    # 6) Pretty print results
    print(f"\n=== Upstream statements written to: {out_sql}")
    print(f"=== Column lineage for {args.table}.{args.column} (on trimmed SQL) ===")
    if not filtered:
        print("(no column-level lineage paths found)")
        return

    for path in filtered:
        # path is (src ... tgt); show src -> ... -> tgt
        print(" -> ".join(str(col) for col in path))


if __name__ == "__main__":
    main()

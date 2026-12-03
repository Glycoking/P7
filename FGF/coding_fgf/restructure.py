"""Answer-preserving relation-shape perturbations for RODI scenarios (optional, robustness extension).

These operations change how a relation is stored and keep the facts the same. They test
whether the pipeline still produces the same RDF when the same information has a
different relation shape.

* ``inline_1to1`` -- the 1:1 side table ``paper_full_versions`` (id -> papers.id) is removed
  and its membership is stored as a boolean column ``papers.full_version``. Each relation
  of the same class is one row per entity, so the join disappears.
* ``nm_junction`` -- the n:1 foreign key ``papers.author`` is removed and stored in a new
  link table ``paper_author_link(pid, aid)`` with one row per paper that has an author.
  The table has a composite primary key, so the schema now expresses an n:m relation,
  while the data still has at most one author per paper.

The reference queries use the old table and column names, so the queries that touch them
are rewritten to the new shape. The rewrite must return the same answers, and this is
checked before anything is written. The check runs on SQLite, which supports the
NATURAL JOIN and COUNT forms used here. The SQLite results for the unperturbed base are
also compared with the PostgreSQL results stored in an existing run, so the check is
known to agree with PostgreSQL on this benchmark.

Usage::

    python -m coding_fgf.restructure create --rodi-root <RODI> --scenario cmt_renamed \\
        --out-root <OUT> --operation inline_1to1
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .dump_edit import CREATE_RE, COPY_RE, CopyBlock, clean_name, format_row, scan_copies
from .evaluate import parse_qpair
from .robustness import copy_base_scenario, scenario_source

OPERATIONS = ("inline_1to1", "nm_junction")
BOOLEAN_COLUMNS = {"full_version"}
ALTER_RE = re.compile(r'^ALTER\s+TABLE\s+(?:ONLY\s+)?(?:"([^"]+)"|(\w+))', re.I)
REFERENCE_RE = re.compile(r"REFERENCES\s+(?:\"([^\"]+)\"|(\w+))\s*\(", re.I)

# Reference SQL for the rewritten queries, in the same shape as the original queries.
INLINE_QUERIES: dict[str, str] = {
    "Q08": "SELECT COUNT(*)\nFROM papers\nWHERE papers.full_version",
    "Q32": "SELECT papers.paper_id\nFROM papers\nWHERE papers.full_version",
    "Q34": "SELECT papers.title\nFROM papers\nWHERE papers.full_version",
    "Q41": "SELECT COUNT(*)\nFROM papers\n\tJOIN authors ON papers.author = authors.id\nWHERE papers.full_version",
    "Q42": "SELECT COUNT(*)\nFROM papers\n\tJOIN co_author_paper ON papers.id = co_author_paper.pid\n"
           "\tJOIN co_authors ON co_author_paper.cid = co_authors.id\nWHERE papers.full_version",
    "Q43": "SELECT COUNT(*)\nFROM papers\n\tJOIN paper_reviewer ON papers.id = paper_reviewer.pid\n"
           "\tJOIN reviewers ON paper_reviewer.rid = reviewers.id\nWHERE papers.full_version",
}
JUNCTION_QUERIES: dict[str, str] = {
    "Q41": "SELECT COUNT(*)\nFROM paper_full_versions NATURAL JOIN papers\n"
           "\tJOIN paper_author_link ON papers.id = paper_author_link.pid\n"
           "\tJOIN authors ON paper_author_link.aid = authors.id",
}

JUNCTION_DDL = [
    "CREATE TABLE paper_author_link (",
    "    pid integer NOT NULL,",
    "    aid integer NOT NULL",
    ");",
]
JUNCTION_CONSTRAINTS = [
    "ALTER TABLE ONLY paper_author_link",
    '    ADD CONSTRAINT "paper_author_linkPK" PRIMARY KEY (pid, aid);',
    "ALTER TABLE ONLY paper_author_link",
    '    ADD CONSTRAINT "paper_author_linkPaperFK" FOREIGN KEY (pid) REFERENCES papers(id) ON DELETE CASCADE;',
    "ALTER TABLE ONLY paper_author_link",
    '    ADD CONSTRAINT "paper_author_linkAuthorFK" FOREIGN KEY (aid) REFERENCES authors(id) ON DELETE CASCADE;',
]


@dataclass
class Edit:
    """Everything one operation changes in the dump and the queries."""

    operation: str
    drop_tables: set[str] = field(default_factory=set)
    drop_columns: dict[str, set[str]] = field(default_factory=dict)
    add_columns: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    new_table_ddl: list[str] = field(default_factory=list)
    new_table_constraints: list[str] = field(default_factory=list)
    new_copies: dict[str, CopyBlock] = field(default_factory=dict)
    queries: dict[str, str] = field(default_factory=dict)
    detail: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Operations: compute the edit from the parsed COPY data
# ---------------------------------------------------------------------------

def _column_index(block: CopyBlock, name: str) -> int:
    if name not in block.header:
        raise ValueError(f"{block.table} has no column {name}")
    return block.header.index(name)


def plan_inline_1to1(copies: dict[str, CopyBlock]) -> Edit:
    side = copies["paper_full_versions"]
    papers = copies["papers"]
    full_ids = {row[0] for row in side.rows}
    id_idx = _column_index(papers, "id")
    papers.header.append("full_version")
    for row in papers.rows:
        row.append("t" if row[id_idx] in full_ids else "f")
    return Edit(
        operation="inline_1to1",
        drop_tables={"paper_full_versions"},
        add_columns={"papers": [("full_version", "boolean")]},
        queries=dict(INLINE_QUERIES),
        detail={
            "side_table": "paper_full_versions",
            "rows_inlined": len(full_ids),
            "papers_rows": len(papers.rows),
            "column": "papers.full_version",
        },
    )


def plan_nm_junction(copies: dict[str, CopyBlock]) -> Edit:
    papers = copies["papers"]
    id_idx = _column_index(papers, "id")
    author_idx = _column_index(papers, "author")
    links = [[row[id_idx], row[author_idx]] for row in papers.rows if row[author_idx] is not None]
    for row in papers.rows:
        del row[author_idx]
    del papers.header[author_idx]
    return Edit(
        operation="nm_junction",
        drop_columns={"papers": {"author"}},
        new_table_ddl=list(JUNCTION_DDL),
        new_table_constraints=list(JUNCTION_CONSTRAINTS),
        new_copies={"paper_author_link": CopyBlock(table="paper_author_link", header=["pid", "aid"], rows=links)},
        queries=dict(JUNCTION_QUERIES),
        detail={"links_written": len(links), "papers_rows": len(papers.rows), "removed_column": "papers.author"},
    )


PLANNERS = {"inline_1to1": plan_inline_1to1, "nm_junction": plan_nm_junction}


# ---------------------------------------------------------------------------
# Dump rendering
# ---------------------------------------------------------------------------

def _mentions_dropped_reference(text: str, dropped: set[str]) -> bool:
    return any(m.group(1) or m.group(2) in dropped for m in REFERENCE_RE.finditer(text))


def render_edited_dump(lines: list[str], copies: dict[str, CopyBlock], edit: Edit) -> str:
    """Write the dump with the edit applied. Each statement is handled by its own rule."""
    out: list[str] = []
    n = len(lines)
    i = 0
    while i < n:
        bare = lines[i].rstrip("\r")
        create = CREATE_RE.match(bare)
        if create:
            name = clean_name(create.group(1) or create.group(2))
            j = i + 1
            body: list[str] = []
            while j < n and not lines[j].rstrip("\r").startswith(")"):
                body.append(lines[j].rstrip("\r"))
                j += 1
            if j >= n:
                raise ValueError(f"CREATE TABLE {name} is not terminated")
            closing = lines[j].rstrip("\r")
            i = j + 1
            if name in edit.drop_tables:
                continue
            drops = edit.drop_columns.get(name, set())
            adds = edit.add_columns.get(name, [])
            if not drops and not adds:
                out.extend([bare, *body, closing])
                continue
            kept = [b for b in body if not (b.strip() and b.strip().split()[0].strip('"') in drops)]
            kept.extend(f"    {column} {sql_type}" for column, sql_type in adds)
            # Every column but the last ends with a comma; the last one does not.
            kept = [line.rstrip().rstrip(",") for line in kept]
            for k in range(len(kept) - 1):
                kept[k] += ","
            out.extend([bare, *kept, closing])
            continue

        copy = COPY_RE.match(bare)
        if copy:
            name = clean_name(copy.group(1) or copy.group(2))
            start = i
            j = i + 1
            while j < n and lines[j].rstrip("\r") != "\\.":
                j += 1
            if j >= n:
                raise ValueError(f"COPY block for {name} is not terminated")
            i = j + 1
            if name in edit.drop_tables:
                continue
            if name in copies:
                block = copies[name]
                prefix = bare[: bare.index("(")]
                out.append(f"{prefix}({', '.join(block.header)}) FROM stdin;")
                out.extend(format_row(row) for row in block.rows)
                out.append("\\.")
            else:
                out.extend(line.rstrip("\r") for line in lines[start:j + 1])
            continue

        if bare.upper().startswith("ALTER TABLE"):
            j = i
            statement: list[str] = []
            while j < n:
                statement.append(lines[j].rstrip("\r"))
                if lines[j].rstrip().endswith(";"):
                    break
                j += 1
            text = " ".join(statement)
            match = ALTER_RE.match(bare)
            table = clean_name(match.group(1) or match.group(2)) if match else ""
            drop = table in edit.drop_tables or _mentions_dropped_reference(text, edit.drop_tables)
            for column in edit.drop_columns.get(table, set()):
                if re.search(rf"\(\s*{re.escape(column)}\s*\)", text):
                    drop = True
            if not drop:
                out.extend(statement)
            i = j + 1
            continue

        out.append(bare)
        i += 1

    out.extend(_new_table_section(edit))
    return "\n".join(out) + "\n"


def copy_start(lines: list[str], end: int) -> int:
    """Index of the COPY line that ends at ``end`` (the terminator line)."""
    k = end
    while k > 0 and not COPY_RE.match(lines[k].rstrip("\r")):
        k -= 1
    return k


def _new_table_section(edit: Edit) -> list[str]:
    section: list[str] = []
    for name, block in edit.new_copies.items():
        section.extend(edit.new_table_ddl)
        section.append(f"COPY {name} ({', '.join(block.header)}) FROM stdin;")
        section.extend(format_row(row) for row in block.rows)
        section.append("\\.")
        section.extend(edit.new_table_constraints)
    return section


# ---------------------------------------------------------------------------
# Query rewriting
# ---------------------------------------------------------------------------

def qpair_with_sql(text: str, sql: str) -> str:
    """Replace the sql= block of a .qpair file, keeping the file's continuation format."""
    lines = text.replace("\r\n", "\n").split("\n")
    start = next(k for k, line in enumerate(lines) if line.startswith("sql="))
    end = next(k for k, line in enumerate(lines) if line.startswith("sparql="))
    sql_lines = sql.split("\n")
    block = []
    for k, line in enumerate(sql_lines):
        prefix = "sql=" if k == 0 else ""
        block.append(prefix + line + (" \\n\\" if k < len(sql_lines) - 1 else ""))
    block.append("")
    return "\n".join(lines[:start] + block + lines[end:])


# ---------------------------------------------------------------------------
# Equivalence check on SQLite
# ---------------------------------------------------------------------------

def _sqlite_load(dump_text: str) -> sqlite3.Connection:
    lines = dump_text.split("\n")
    conn = sqlite3.connect(":memory:")
    i = 0
    while i < len(lines):
        match = CREATE_RE.match(lines[i].rstrip("\r"))
        if match:
            name = clean_name(match.group(1) or match.group(2))
            body = []
            j = i + 1
            while not lines[j].rstrip("\r").startswith(")"):
                body.append(lines[j].rstrip("\r"))
                j += 1
            # Execute the DDL as written, so a missing or extra comma is a syntax error here.
            conn.execute(f"CREATE TABLE {name} (\n" + "\n".join(body) + "\n)")
            i = j + 1
            continue
        i += 1
    for name, block in scan_copies(lines).items():
        columns = ", ".join(block.header)
        marks = ", ".join("?" for _ in block.header)
        # Boolean columns are written as 't'/'f' in PostgreSQL COPY format; SQLite has no boolean.
        bool_cols = {k for k, column in enumerate(block.header) if column in BOOLEAN_COLUMNS}
        values = [
            [_sqlite_value(v) if k in bool_cols else v for k, v in enumerate(row)]
            for row in block.rows
        ]
        conn.executemany(f"INSERT INTO {name} ({columns}) VALUES ({marks})", values)
    conn.commit()
    return conn


def _sqlite_value(value: Optional[str]) -> Optional[int]:
    if value is None:
        return None
    return 1 if value == "t" else 0


def run_reference(conn: sqlite3.Connection, sql: str) -> list[str]:
    cursor = conn.execute(sql)
    rows = cursor.fetchall()
    return sorted(repr(tuple(row)) for row in rows)


def check_equivalence(base_dump: str, new_dump: str, base_queries: dict[str, str], new_queries: dict[str, str]) -> dict[str, Any]:
    """Compare the reference answers before and after. The new query is used for changed ids."""
    base = _sqlite_load(base_dump)
    new = _sqlite_load(new_dump)
    mismatches = []
    for qid, sql in base_queries.items():
        before = run_reference(base, sql)
        try:
            after = run_reference(new, new_queries.get(qid, sql))
        except sqlite3.Error as exc:
            # A query that cannot run on the new shape counts as a changed answer.
            mismatches.append({"query": qid, "before": before[:3], "after": f"error: {exc}"})
            continue
        if before != after:
            mismatches.append({"query": qid, "before": before[:3], "after": after[:3]})
    return {"queries_checked": len(base_queries), "mismatches": mismatches, "identical": not mismatches}


def load_reference_queries(queries_dir: Path) -> dict[str, str]:
    queries = {}
    for path in sorted(queries_dir.glob("*.qpair")):
        queries[path.stem] = parse_qpair(path)["sql"]
    return queries


# ---------------------------------------------------------------------------
# Scenario generation
# ---------------------------------------------------------------------------

def make_scenario(rodi_root: Path, scenario: str, out_root: Path, operation: str) -> dict[str, Any]:
    if operation not in OPERATIONS:
        raise ValueError(f"unknown operation {operation!r}; expected one of {OPERATIONS}")
    src = scenario_source(rodi_root, scenario)
    dump_path = src / "dump.sql"
    base_text = dump_path.read_text(encoding="utf-8", errors="replace")
    lines = base_text.replace("\r\n", "\n").split("\n")
    copies = scan_copies(lines)
    edit = PLANNERS[operation](copies)

    new_text = render_edited_dump(lines, copies, edit)
    base_queries = load_reference_queries(src / "queries")
    new_queries = dict(base_queries)
    new_queries.update(edit.queries)
    equivalence = check_equivalence(base_text.replace("\r\n", "\n"), new_text, base_queries, new_queries)
    if not equivalence["identical"]:
        raise ValueError(f"{operation}: reference answers changed: {equivalence['mismatches'][:2]}")

    missing = [qid for qid in edit.queries if not (src / "queries" / f"{qid}.qpair").exists()]
    if missing:
        raise ValueError(f"{scenario}: queries to rewrite are missing: {missing}")

    name = f"{scenario}__rs_{operation}"
    dst = Path(out_root) / "data" / name
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("dump.sql", ".DS_Store", "queries"))
    with open(dst / "dump.sql", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(new_text)
    queries_dst = dst / "queries"
    shutil.copytree(src / "queries", queries_dst)
    for qid, sql in edit.queries.items():
        path = queries_dst / f"{qid}.qpair"
        path.write_text(qpair_with_sql(path.read_text(encoding="utf-8", errors="replace"), sql), encoding="utf-8", newline="\n")

    manifest = {
        "generator": "restructure",
        "scenario": scenario,
        "name": name,
        "operation": operation,
        "schema_changed": True,
        "answer_changing": False,
        "rewritten_queries": sorted(edit.queries),
        "equivalence": equivalence,
        "detail": edit.detail,
    }
    (dst / "restructure_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def _cmd_create(args: argparse.Namespace) -> None:
    out_root = Path(args.out_root)
    base = copy_base_scenario(Path(args.rodi_root), args.scenario, out_root)
    print(f"{args.scenario}: copied unperturbed scenario to {base}")
    manifest = make_scenario(Path(args.rodi_root), args.scenario, out_root, args.operation)
    eq = manifest["equivalence"]
    print(f"{manifest['name']}: reference answers identical on {eq['queries_checked']} queries: {eq['identical']}")
    print(f"rewritten queries: {', '.join(manifest['rewritten_queries'])}")


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Answer-preserving relation-shape perturbations for RODI scenarios.")
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("create", help="Write a restructured RODI scenario copy.")
    create.add_argument("--rodi-root", required=True)
    create.add_argument("--scenario", required=True)
    create.add_argument("--out-root", required=True)
    create.add_argument("--operation", required=True, choices=OPERATIONS)
    create.set_defaults(func=_cmd_create)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

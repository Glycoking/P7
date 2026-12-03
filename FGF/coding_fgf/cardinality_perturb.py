"""Cardinality-changing perturbations for RODI scenarios (optional, robustness extension).

The KROWN and Dr.Spider generators change values, widths and names. They never change how
many rows a relation links per entity, so they cannot test relation shape. This module adds
operations that do.

Implemented operation:

* ``coauthor_fanout`` -- for a fraction of the papers that already have co-authors, one extra
  co-author link is added to ``co_author_paper``. Every paper with a co-author link gets a
  second one for that fraction, so the co-author relation has more links per paper. The
  schema, the other tables and the ontology are unchanged. The reference SQL is executed
  against the perturbed data, so the reference answers follow the new links.

  This is an answer-changing perturbation: the set of facts grows. Read it with the
  answer-count ratio, not with F1 alone.

Not implemented, and why: the 1:1 inline and n:1-to-junction operations change the schema.
The fixed reference queries use ``papers.title``, ``paper_full_versions`` and
``papers.author`` by name, so those operations would break the reference SQL unless the
queries are rewritten or a view layer is added. That is a separate change.

Each generated scenario applies one operation at one level. The data seed is fixed, so a
given (scenario, operation, level) always yields the same database.

Usage::

    python -m coding_fgf.cardinality_perturb create --rodi-root <RODI> --scenario cmt_renamed \\
        --out-root <OUT> --spec coauthor_fanout:0.2
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Optional

from .dump_edit import CopyBlock, render_dump, scan_copies
from .robustness import copy_base_scenario, scenario_source
from .schema import parse_sql_dump

OPERATIONS = ("coauthor_fanout",)
DATA_SEED = 0
LINK_TABLE = "co_author_paper"
PERSON_TABLE = "co_authors"
PAPER_TABLE = "papers"


def validate_spec(operation: str, level: float) -> tuple[str, float]:
    if operation not in OPERATIONS:
        raise ValueError(f"unknown operation {operation!r}; expected one of {OPERATIONS}")
    value = float(level)
    if not 0.0 < value <= 1.0:
        raise ValueError(f"{operation} level must be in (0, 1], got {level!r}")
    return operation, value


def parse_spec(text: str) -> tuple[str, float]:
    operation, sep, raw = text.partition(":")
    if not sep:
        raise ValueError(f"spec must look like operation:level, got {text!r}")
    return validate_spec(operation, float(raw))


def level_tag(level: float) -> str:
    return f"p{round(level * 100)}"


def scenario_name(scenario: str, operation: str, level: float) -> str:
    return f"{scenario}__card_{operation}_{level_tag(level)}"


def _fanout_coauthors(copies: dict[str, CopyBlock], fraction: float, rng: random.Random) -> dict[str, Any]:
    """Add one extra co-author link to ``fraction`` of the papers that already have one."""
    link = copies[LINK_TABLE]
    persons = {row[copies[PERSON_TABLE].header.index("id")] for row in copies[PERSON_TABLE].rows}
    papers = {row[copies[PAPER_TABLE].header.index("id")] for row in copies[PAPER_TABLE].rows}
    lidx = {c: i for i, c in enumerate(link.header)}
    existing = {(row[lidx["cid"]], row[lidx["pid"]]) for row in link.rows}
    links_before = Counter(pid for _, pid in existing)

    eligible = sorted(pid for pid in links_before if pid in papers)
    chosen = sorted(rng.sample(eligible, round(fraction * len(eligible))))
    candidates = sorted(c for c in persons if c is not None)

    added = []
    skipped = 0
    for pid in chosen:
        options = [c for c in candidates if (c, pid) not in existing]
        if not options:
            skipped += 1
            continue
        cid = rng.choice(options)
        existing.add((cid, pid))
        added.append((cid, pid))
    for cid, pid in added:
        row: list[Optional[str]] = [None] * len(link.header)
        row[lidx["cid"]] = cid
        row[lidx["pid"]] = pid
        link.rows.append(row)

    links_after = Counter(pid for _, pid in existing)
    return {
        "papers_with_links_before": len(links_before),
        "papers_targeted": len(chosen),
        "links_added": len(added),
        "papers_skipped_no_free_person": skipped,
        "links_per_paper_before": dict(Counter(links_before.values())),
        "links_per_paper_after": dict(Counter(links_after.values())),
    }


def check_integrity(copies: dict[str, CopyBlock]) -> list[str]:
    """Return a list of violated constraints. Empty means the perturbed data is consistent."""
    problems: list[str] = []
    link = copies[LINK_TABLE]
    lidx = {c: i for i, c in enumerate(link.header)}
    persons = {row[copies[PERSON_TABLE].header.index("id")] for row in copies[PERSON_TABLE].rows}
    papers = {row[copies[PAPER_TABLE].header.index("id")] for row in copies[PAPER_TABLE].rows}
    seen: set[tuple[Optional[str], Optional[str]]] = set()
    for row in link.rows:
        key = (row[lidx["cid"]], row[lidx["pid"]])
        if key in seen:
            problems.append(f"duplicate primary key {key} in {LINK_TABLE}")
        seen.add(key)
        if row[lidx["cid"]] not in persons:
            problems.append(f"{LINK_TABLE}.cid {row[lidx['cid']]} has no {PERSON_TABLE} row")
        if row[lidx["pid"]] not in papers:
            problems.append(f"{LINK_TABLE}.pid {row[lidx['pid']]} has no {PAPER_TABLE} row")
    return problems


def make_scenario(rodi_root: Path, scenario: str, out_root: Path, operation: str, level: float) -> dict[str, Any]:
    """Write ``out_root/data/<name>`` and return its manifest."""
    operation, level = validate_spec(operation, level)
    src = scenario_source(rodi_root, scenario)
    dump_path = src / "dump.sql"
    text = dump_path.read_text(encoding="utf-8", errors="replace")
    tables = parse_sql_dump(dump_path)
    lines = text.split("\n")
    copies = scan_copies(lines)
    for required in (LINK_TABLE, PERSON_TABLE, PAPER_TABLE):
        if required not in copies:
            raise ValueError(f"{scenario}: no COPY data for {required}")
    for name in copies:
        if name not in tables:
            raise ValueError(f"COPY data for {name} has no CREATE TABLE in the dump")

    rng = random.Random(f"{scenario}|{operation}|{level_tag(level)}|{DATA_SEED}")
    detail = _fanout_coauthors(copies, level, rng)
    problems = check_integrity(copies)
    if problems:
        raise ValueError(f"perturbed data violates constraints: {problems[:5]}")

    name = scenario_name(scenario, operation, level)
    rendered = render_dump(lines, copies, {})
    dst = Path(out_root) / "data" / name
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("dump.sql", ".DS_Store"))
    with open(dst / "dump.sql", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(rendered)

    manifest = {
        "generator": "cardinality_perturb",
        "scenario": scenario,
        "name": name,
        "operation": operation,
        "level": level,
        "data_seed": DATA_SEED,
        "schema_changed": False,
        "answer_changing": True,
        "detail": detail,
    }
    (dst / "cardinality_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def _cmd_create(args: argparse.Namespace) -> None:
    specs = [parse_spec(s) for s in args.spec]
    out_root = Path(args.out_root)
    base = copy_base_scenario(Path(args.rodi_root), args.scenario, out_root)
    print(f"{args.scenario}: copied unperturbed scenario to {base}")
    for operation, level in specs:
        manifest = make_scenario(Path(args.rodi_root), args.scenario, out_root, operation, level)
        d = manifest["detail"]
        print(f"{manifest['name']}: added {d['links_added']} links to {d['papers_targeted']} papers")


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Cardinality-changing perturbations for RODI scenarios.")
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("create", help="Write cardinality-perturbed RODI scenario copies.")
    create.add_argument("--rodi-root", required=True)
    create.add_argument("--scenario", required=True)
    create.add_argument("--out-root", required=True)
    create.add_argument("--spec", action="append", default=[], required=True,
                        help="operation:level, repeatable. Operations: " + ", ".join(OPERATIONS))
    create.set_defaults(func=_cmd_create)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

"""Data-level cardinality for every relation in a RODI dump, and before/after comparisons.

Two comparisons, both optional and independent of the pipeline:

* ``compare_dumps`` -- does a perturbation change the cardinality of the data? For every
  relation with data, record the declared class (from the schema shape), the measured class
  (from the rows), the largest number of links per entity on each side, and the link set
  itself. Comparing a base dump with a perturbed dump shows whether the perturbation changed
  what it was meant to change, and nothing else. No LLM call is needed.

* ``compare_runs`` -- does the pipeline's output change? Given the ``cardinality.json`` report
  of several base repeats and of one perturbed run, report the difference in link recall and
  precision per relation, and whether it exceeds the noise floor (the largest difference
  between base repeats). This is the rule used for Table 4.1 in the report.

Class labels use the convention of ``cardinality.classify``: ``L:R`` where ``L`` is ``n`` if
one left entity has more than one right entity, and ``R`` is ``n`` if one right entity has
more than one left entity. So ``1:n`` means "one paper has one author, one author has many
papers". The declared class follows the same convention.

Usage::

    python -m coding_fgf.cardinality_data dump --dump <RODI>/data/cmt_renamed/dump.sql --output base.json
    python -m coding_fgf.cardinality_data compare-dumps --base <base.dump.sql> --arm <arm.dump.sql> --output diff.json
    python -m coding_fgf.cardinality_data compare-runs --base r1.json --base r2.json --arm arm.json --output delta.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from .cardinality import classify
from .schema import parse_copy_data

Pair = tuple[str, str]
Rows = dict[str, list[dict[str, Optional[str]]]]


def _pairs(rows: Rows, table: str, left: str, right: str) -> set[Pair]:
    return {(str(r[left]), str(r[right])) for r in rows.get(table, []) if r.get(left) and r.get(right)}


def _has_column(rows: Rows, table: str, column: str) -> bool:
    return any(column in r for r in rows.get(table, []))


# ---------------------------------------------------------------------------
# Relations: link set and declared class, read from whichever shape the dump has
# ---------------------------------------------------------------------------

def pairs_paper_author(rows: Rows) -> set[Pair]:
    if _has_column(rows, "papers", "author"):
        return {(str(r["id"]), str(r["author"])) for r in rows["papers"] if r.get("id") and r.get("author")}
    return _pairs(rows, "paper_author_link", "pid", "aid")


def declared_paper_author(rows: Rows) -> str:
    # n:1 foreign key from papers: one author per paper, many papers per author.
    return "1:n" if _has_column(rows, "papers", "author") else "n:m"


def pairs_paper_coauthor(rows: Rows) -> set[Pair]:
    return _pairs(rows, "co_author_paper", "pid", "cid")


def pairs_paper_reviewer(rows: Rows) -> set[Pair]:
    return _pairs(rows, "paper_reviewer", "pid", "rid")


def pairs_review_reviewer(rows: Rows) -> set[Pair]:
    return _pairs(rows, "reviews", "id", "written")


def pairs_conference_member(rows: Rows) -> set[Pair]:
    return _pairs(rows, "conference_members", "conference", "conference_member")


def pairs_pc_member(rows: Rows) -> set[Pair]:
    return _pairs(rows, "program_committee_members", "program_committee", "program_committee_member")


def pairs_paper_full_version(rows: Rows) -> set[Pair]:
    # 1:1 side table; after inline_1to1 the same membership is the boolean papers.full_version.
    if "paper_full_versions" in rows:
        return {(str(r["id"]), str(r["id"])) for r in rows["paper_full_versions"] if r.get("id")}
    return {(str(r["id"]), str(r["id"])) for r in rows.get("papers", []) if r.get("full_version") == "t"}


def pairs_paper_abstract(rows: Rows) -> set[Pair]:
    return {(str(r["id"]), str(r["id"])) for r in rows.get("paper_abstracts", []) if r.get("id")}


@dataclass(frozen=True)
class DataRelation:
    name: str
    pairs: Callable[[Rows], set[Pair]]
    declared: Callable[[Rows], str]
    description: str


def _fixed(label: str) -> Callable[[Rows], str]:
    return lambda rows: label


DATA_RELATIONS: tuple[DataRelation, ...] = (
    DataRelation("paper_author", pairs_paper_author, declared_paper_author, "paper -> author"),
    DataRelation("paper_coauthor", pairs_paper_coauthor, _fixed("n:m"), "paper <-> co-author (junction)"),
    DataRelation("paper_reviewer", pairs_paper_reviewer, _fixed("n:m"), "paper <-> reviewer (junction)"),
    DataRelation("review_reviewer", pairs_review_reviewer, _fixed("1:n"), "review -> reviewer (n:1 FK)"),
    DataRelation("conference_member", pairs_conference_member, _fixed("n:m"), "conference <-> member (junction)"),
    DataRelation("pc_member", pairs_pc_member, _fixed("n:m"), "program committee <-> member (junction)"),
    DataRelation("paper_full_version", pairs_paper_full_version, _fixed("1:1"), "paper -> full version (1:1)"),
    DataRelation("paper_abstract", pairs_paper_abstract, _fixed("1:1"), "paper -> abstract (1:1)"),
)


# ---------------------------------------------------------------------------
# Measures
# ---------------------------------------------------------------------------

def measure_rows(rows: Rows) -> dict[str, dict[str, Any]]:
    """Declared and measured cardinality of every relation in ``DATA_RELATIONS``."""
    result: dict[str, dict[str, Any]] = {}
    for relation in DATA_RELATIONS:
        pairs = relation.pairs(rows)
        measured = classify(pairs)
        per_left = Counter(left for left, _ in pairs)
        per_right = Counter(right for _, right in pairs)
        result[relation.name] = {
            "description": relation.description,
            "declared_class": relation.declared(rows),
            "measured_class": measured["measured_class"],
            "links": len(pairs),
            "max_right_per_left": max(per_left.values(), default=0),
            "max_left_per_right": max(per_right.values(), default=0),
            "pairs": sorted([list(p) for p in pairs]),
        }
    return result


def measure_dump(dump: Path) -> dict[str, dict[str, Any]]:
    return measure_rows(parse_copy_data(dump).rows)


def compare_dumps(base: Path, arm: Path) -> dict[str, Any]:
    """Per relation: what changed between the base and the perturbed dump."""
    before = measure_dump(base)
    after = measure_dump(arm)
    relations = []
    for name in before:
        b, a = before[name], after[name]
        relations.append({
            "relation": name,
            "declared_before": b["declared_class"],
            "declared_after": a["declared_class"],
            "measured_before": b["measured_class"],
            "measured_after": a["measured_class"],
            "links_before": b["links"],
            "links_after": a["links"],
            "max_right_per_left_before": b["max_right_per_left"],
            "max_right_per_left_after": a["max_right_per_left"],
            "max_left_per_right_before": b["max_left_per_right"],
            "max_left_per_right_after": a["max_left_per_right"],
            "same_links": b["pairs"] == a["pairs"],
            "declared_changed": b["declared_class"] != a["declared_class"],
            "measured_changed": b["measured_class"] != a["measured_class"],
        })
    return {"base": str(base), "arm": str(arm), "relations": relations}


# ---------------------------------------------------------------------------
# Pipeline-level comparison
# ---------------------------------------------------------------------------

METRICS = ("recall", "precision")


def _mean(values: list[Optional[float]]) -> Optional[float]:
    present = [v for v in values if v is not None]
    return sum(present) / len(present) if present else None


def compare_runs(base_reports: list[dict[str, Any]], arm_report: dict[str, Any]) -> list[dict[str, Any]]:
    """Compare one perturbed run with several base repeats, relation by relation.

    The noise floor for a metric is the largest difference between any two base repeats. A
    difference is reported as an effect only when it is larger than that floor. With one base
    repeat there is no noise estimate, so the verdict is "no noise estimate".
    """
    if not base_reports:
        raise ValueError("at least one base report is required")
    base_by_name = [{r["relation"]: r for r in report["relations"]} for report in base_reports]
    arm_by_name = {r["relation"]: r for r in arm_report["relations"]}
    rows = []
    for name, arm in arm_by_name.items():
        base_rows = [b[name] for b in base_by_name if name in b]
        if not base_rows:
            continue
        entry: dict[str, Any] = {"relation": name, "base_repeats": len(base_rows)}
        for metric in METRICS:
            base_values = [r[metric] for r in base_rows]
            base_mean = _mean(base_values)
            arm_value = arm[metric]
            present = [v for v in base_values if v is not None]
            noise = (max(present) - min(present)) if len(present) >= 2 else None
            delta = None if (base_mean is None or arm_value is None) else arm_value - base_mean
            if delta is None:
                verdict = "N/A"
            elif noise is None:
                verdict = "no noise estimate"
            else:
                verdict = "exceeds noise" if abs(delta) > noise else "within noise"
            entry[metric] = {"base_mean": base_mean, "arm": arm_value, "delta": delta,
                             "noise_floor": noise, "verdict": verdict}
        rows.append(entry)
    return rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _write(path: Optional[Path], payload: Any) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True)
    if path is None:
        print(text)
    else:
        path.write_text(text, encoding="utf-8")


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Data-level cardinality and before/after comparisons.")
    sub = parser.add_subparsers(dest="command", required=True)

    d = sub.add_parser("dump", help="measure every relation in one dump")
    d.add_argument("--dump", type=Path, required=True)
    d.add_argument("--output", type=Path, default=None)

    c = sub.add_parser("compare-dumps", help="what a perturbation changed in the data")
    c.add_argument("--base", type=Path, required=True)
    c.add_argument("--arm", type=Path, required=True)
    c.add_argument("--output", type=Path, default=None)

    r = sub.add_parser("compare-runs", help="pipeline output change against the noise floor")
    r.add_argument("--base", type=Path, action="append", required=True, help="cardinality.json of a base repeat")
    r.add_argument("--arm", type=Path, required=True, help="cardinality.json of the perturbed run")
    r.add_argument("--output", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.command == "dump":
        _write(args.output, measure_dump(args.dump))
    elif args.command == "compare-dumps":
        _write(args.output, compare_dumps(args.base, args.arm))
    else:
        base = [json.loads(p.read_text(encoding="utf-8")) for p in args.base]
        arm = json.loads(args.arm.read_text(encoding="utf-8"))
        _write(args.output, compare_runs(base, arm))


if __name__ == "__main__":
    main()

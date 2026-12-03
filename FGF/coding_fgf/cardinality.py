"""Link-level cardinality measurement for generated RDF (optional, robustness extension).

For a relation between two entity sets, this module compares the links that the database
contains with the links that the generated RDF contains. Ground truth comes from the
database dump (COPY rows), so it does not depend on any SPARQL query. Both sides are
reduced to pairs of entity keys ``(paper, person)``, and the comparison is made per link,
not per query answer.

Measures reported per relation:

* ``recall``     -- true links that appear in the RDF.
* ``precision``  -- RDF links that are real database links.
* ``recall_fanout_1`` / ``recall_fanout_gt1`` -- recall split by how many links the
  paper has in the database. A pipeline that emits only one author per paper has high
  recall on the first and low recall on the second.
* ``mean_fanout_error`` / ``mean_abs_fanout_error`` -- predicted minus true links per
  paper. A positive bias means the pipeline invents links (for example duplicate or
  self-referencing triples).
* ``measured_class`` -- the cardinality class read from the data, ``<persons per
  paper>:<papers per person>`` with ``1`` or ``n`` on each side, see ``classify``.
* ``unresolved`` -- RDF triples that cannot be mapped to a (paper, person) pair. Self-loops
  (a person linked to itself) are counted separately.

Keys: a paper is identified by ``papers.id`` (the output stores it as the ``paperID``
literal, which equals the junction ``pid``). A person is identified by the key in the
IRI ``<prefix>persons/<key>``.

Usage::

    python -m coding_fgf.cardinality measure --rodi-root <RODI> --scenario cmt_renamed \\
        --ttl <run>/import.ttl --output cardinality.json

The module needs rdflib (already a project dependency).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import rdflib

from .robustness import scenario_source
from .schema import parse_copy_data

NS = rdflib.Namespace("http://cmt#")
PAPER_ID_PROPERTY = NS["paperID"]
Pair = tuple[str, str]  # (paper key, person key)
Rows = dict[str, list[dict[str, Optional[str]]]]


@dataclass(frozen=True)
class Relation:
    """One relation to measure: its ontology property and how the database states its links."""

    name: str
    predicate: str
    truth: Callable[[Rows], set[Pair]]
    description: str


def truth_paper_author(rows: Rows) -> set[Pair]:
    """Paper-to-author links: papers.author (n:1) or, after the n:1-to-junction operation,
    the paper_author_link junction. The two are never both present in one dump."""
    if any("author" in r for r in rows.get("papers", [])):
        return {(r["id"], r["author"]) for r in rows.get("papers", []) if r.get("id") and r.get("author")}
    return {(r["pid"], r["aid"]) for r in rows.get("paper_author_link", []) if r.get("pid") and r.get("aid")}


def truth_paper_coauthor(rows: Rows) -> set[Pair]:
    """co_author_paper(cid, pid): a junction, so a paper can have many co-authors."""
    return {(r["pid"], r["cid"]) for r in rows.get("co_author_paper", []) if r.get("pid") and r.get("cid")}


RELATIONS: tuple[Relation, ...] = (
    Relation("paper_author", "hasAuthor", truth_paper_author, "papers.author (n:1 from papers)"),
    Relation("paper_coauthor", "hasCo-author", truth_paper_coauthor, "co_author_paper (n:m junction)"),
)


# ---------------------------------------------------------------------------
# Ground truth and predictions
# ---------------------------------------------------------------------------

def _person_key(node: Any, prefix: str) -> Optional[str]:
    """Return the key of a ``<prefix>persons/<key>`` IRI, or None if the node is another kind."""
    text = str(node)
    marker = f"{prefix}persons/"
    if text.startswith(marker):
        return text[len(marker):]
    return None


def paper_key(subject: rdflib.term.Node, graph: rdflib.Graph, prefix: str) -> Optional[str]:
    """Return the ``papers.id`` of the paper a subject stands for.

    The generated output identifies papers in two ways, and both are checked in
    ``paper_id_convention``:

    * a subject that is itself a document IRI (``<prefix>documents/<id>``) is identified by
      that IRI key, which equals ``papers.id``;
    * otherwise the ``paperID`` literal is used. In the cmt output this literal equals
      ``papers.id`` for junction rows but ``papers.paper_id`` for document rows.
    """
    text = str(subject)
    marker = f"{prefix}documents/"
    if text.startswith(marker):
        return text[len(marker):]
    literal = graph.value(subject, PAPER_ID_PROPERTY)
    return str(literal) if literal is not None else None


def predicted_pairs(graph: rdflib.Graph, predicate: str, prefix: str) -> tuple[set[Pair], dict[str, int]]:
    """Map the RDF triples of one object property to (paper, person) pairs.

    A triple is resolved when its subject maps to a paper (see ``paper_key``) and its object
    is a person IRI. The counts distinguish self-loops, where the subject and object are the
    same person, from other unresolved triples.
    """
    pairs: set[Pair] = set()
    unresolved = {"self_loop": 0, "no_paper": 0, "not_person": 0}
    for subject, obj in graph.subject_objects(NS[predicate]):
        paper = paper_key(subject, graph, prefix)
        person = _person_key(obj, prefix)
        if paper is not None and person is not None:
            pairs.add((paper, person))
        elif str(subject) == str(obj):
            unresolved["self_loop"] += 1
        elif paper is None:
            unresolved["no_paper"] += 1
        else:
            unresolved["not_person"] += 1
    unresolved["total"] = sum(unresolved.values())
    return pairs, unresolved


def paper_id_convention(graph: rdflib.Graph, predicate: str, rows: Rows, prefix: str) -> dict[str, int]:
    """Count which ``papers`` column each ``paperID`` literal equals, for the given predicate.

    ``papers_id`` means the literal equals ``papers.id``; ``papers_paper_id`` means it equals
    ``papers.paper_id``. A mapping that uses both conventions shows up as a mix here. When
    a number is valid under both columns it is counted as ``papers_id``, so the split is a
    lower bound for ``papers_paper_id`` when the two ID ranges overlap.
    """
    by_id = {r["id"] for r in rows.get("papers", []) if r.get("id")}
    by_paper_id = {r["paper_id"] for r in rows.get("papers", []) if r.get("paper_id")}
    counts = {"papers_id": 0, "papers_paper_id": 0, "neither": 0}
    for subject, _ in graph.subject_objects(NS[predicate]):
        literal = graph.value(subject, PAPER_ID_PROPERTY)
        if literal is None:
            continue
        if str(literal) in by_id:
            counts["papers_id"] += 1
        elif str(literal) in by_paper_id:
            counts["papers_paper_id"] += 1
        else:
            counts["neither"] += 1
    return counts


# ---------------------------------------------------------------------------
# Measures
# ---------------------------------------------------------------------------

def classify(truth: set[Pair]) -> dict[str, Any]:
    """Read the cardinality class of a set of links from the data.

    ``persons_per_paper`` is the largest number of persons linked to one paper.
    ``papers_per_person`` is the largest number of papers linked to one person. The class
    string is ``<1|n>:<1|n>`` in that order, so ``1:n`` means each paper has one person but
    a person can have many papers.
    """
    per_paper = Counter(p for p, _ in truth)
    per_person = Counter(q for _, q in truth)
    max_pp = max(per_paper.values(), default=0)
    max_pq = max(per_person.values(), default=0)
    if not truth:
        # No links: the class cannot be read from the data, so do not report one.
        return {"measured_class": "none", "max_persons_per_paper": 0, "max_papers_per_person": 0}
    left = "n" if max_pp > 1 else "1"
    right = "n" if max_pq > 1 else "1"
    label = "n:m" if left == right == "n" else f"{left}:{right}"
    return {
        "measured_class": label,
        "max_persons_per_paper": max_pp,
        "max_papers_per_person": max_pq,
    }


def _ratio(numerator: int, denominator: int) -> Optional[float]:
    return numerator / denominator if denominator else None


def evaluate_relation(relation: Relation, rows: Rows, graph: rdflib.Graph, prefix: str) -> dict[str, Any]:
    """Compare the database links of one relation with the RDF links for the same predicate."""
    truth = relation.truth(rows)
    predicted, unresolved = predicted_pairs(graph, relation.predicate, prefix)
    matched = truth & predicted

    truth_per_paper = Counter(p for p, _ in truth)
    pred_per_paper = Counter(p for p, _ in predicted)
    papers = set(truth_per_paper) | set(pred_per_paper)
    errors = [pred_per_paper[p] - truth_per_paper[p] for p in papers]

    single = {pair for pair in truth if truth_per_paper[pair[0]] == 1}
    multi = truth - single

    result: dict[str, Any] = {
        "relation": relation.name,
        "predicate": relation.predicate,
        "description": relation.description,
        "truth_links": len(truth),
        "predicted_links": len(predicted),
        "matched_links": len(matched),
        "recall": _ratio(len(matched), len(truth)),
        "precision": _ratio(len(matched), len(predicted)),
        "truth_links_fanout_1": len(single),
        "truth_links_fanout_gt1": len(multi),
        "recall_fanout_1": _ratio(len(single & predicted), len(single)),
        "recall_fanout_gt1": _ratio(len(multi & predicted), len(multi)),
        "mean_fanout_error": (sum(errors) / len(errors)) if errors else None,
        "mean_abs_fanout_error": (sum(abs(e) for e in errors) / len(errors)) if errors else None,
        "unresolved": unresolved,
        "paper_id_convention": paper_id_convention(graph, relation.predicate, rows, prefix),
    }
    result.update(classify(truth))
    return result


def measure(rodi_root: Path, scenario: str, ttl: Path, prefix: Optional[str] = None) -> dict[str, Any]:
    """Measure every relation in ``RELATIONS`` for one scenario and one generated RDF file."""
    source = scenario_source(rodi_root, scenario)
    rows = parse_copy_data(source / "dump.sql").rows
    graph = rdflib.Graph()
    graph.parse(ttl, format="turtle")
    iri_prefix = prefix if prefix is not None else f"urn:coding-fgf:source:{scenario}/"
    return {
        "scenario": scenario,
        "ttl": str(ttl),
        "relations": [evaluate_relation(rel, rows, graph, iri_prefix) for rel in RELATIONS],
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _format_table(report: dict[str, Any]) -> str:
    def fmt(value: Any) -> str:
        if value is None:
            return "N/A"
        if isinstance(value, float):
            return f"{value:.3f}"
        return str(value)

    header = ["relation", "class", "truth", "pred", "recall", "precision", "recall f=1", "recall f>1",
              "fan-out bias", "unresolved", "paperID"]
    lines = [" | ".join(header)]
    for rel in report["relations"]:
        conv = rel["paper_id_convention"]
        lines.append(" | ".join([
            rel["relation"], rel["measured_class"], fmt(rel["truth_links"]), fmt(rel["predicted_links"]),
            fmt(rel["recall"]), fmt(rel["precision"]), fmt(rel["recall_fanout_1"]),
            fmt(rel["recall_fanout_gt1"]), fmt(rel["mean_fanout_error"]),
            fmt(rel["unresolved"]["total"]),
            f"id={conv['papers_id']} paper_id={conv['papers_paper_id']} neither={conv['neither']}",
        ]))
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Link-level cardinality measure for generated RDF")
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("measure", help="measure link recall, precision and fan-out per relation")
    m.add_argument("--rodi-root", type=Path, required=True)
    m.add_argument("--scenario", required=True)
    m.add_argument("--ttl", type=Path, required=True, help="generated RDF, e.g. runs/<scenario>/import.ttl")
    m.add_argument("--prefix", default=None, help="IRI prefix of source entities (default derived from scenario)")
    m.add_argument("--output", type=Path, default=None, help="write the full report as JSON")
    args = parser.parse_args(argv)

    report = measure(args.rodi_root, args.scenario, args.ttl, args.prefix)
    print(_format_table(report))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

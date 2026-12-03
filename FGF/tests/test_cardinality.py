from __future__ import annotations

import json
from pathlib import Path

import rdflib

from coding_fgf.cardinality import (
    RELATIONS,
    classify,
    evaluate_relation,
    measure,
    paper_id_convention,
    paper_key,
    predicted_pairs,
    truth_paper_author,
    truth_paper_coauthor,
)

PREFIX = "urn:coding-fgf:source:cmt_renamed/"
TTL_HEADER = "@prefix ns1: <http://cmt#> .\n"


def _graph(body: str) -> rdflib.Graph:
    g = rdflib.Graph()
    g.parse(data=TTL_HEADER + body, format="turtle")
    return g


def _write_dump(path: Path, papers: list[tuple], co_author: list[tuple]) -> None:
    """Write a minimal dump with the COPY blocks the measure reads (tab separated, \\N = NULL)."""
    lines = ["COPY papers (id, paper_id, author) FROM stdin;"]
    lines += ["\t".join(str(v) if v is not None else r"\N" for v in row) for row in papers]
    lines += [r"\.", "COPY co_author_paper (cid, pid) FROM stdin;"]
    lines += ["\t".join(str(v) for v in row) for row in co_author]
    lines += [r"\."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Ground truth from the database rows
# ---------------------------------------------------------------------------

def test_truth_paper_author_skips_null_authors():
    rows = {"papers": [{"id": "1", "author": "7"}, {"id": "2", "author": None}]}
    assert truth_paper_author(rows) == {("1", "7")}


def test_truth_paper_coauthor_is_junction_pairs():
    rows = {"co_author_paper": [{"cid": "7", "pid": "1"}, {"cid": "8", "pid": "1"}]}
    assert truth_paper_coauthor(rows) == {("1", "7"), ("1", "8")}


# ---------------------------------------------------------------------------
# Cardinality class
# ---------------------------------------------------------------------------

def test_classify_each_class():
    assert classify({("1", "a")})["measured_class"] == "1:1"
    assert classify({("1", "a"), ("2", "a")})["measured_class"] == "1:n"      # one person, many papers
    assert classify({("1", "a"), ("1", "b")})["measured_class"] == "n:1"      # one paper, many persons
    assert classify({("1", "a"), ("1", "b"), ("2", "a")})["measured_class"] == "n:m"


def test_classify_reports_maxima():
    result = classify({("1", "a"), ("1", "b"), ("2", "a")})
    assert result["max_persons_per_paper"] == 2
    assert result["max_papers_per_person"] == 2


def test_classify_empty_is_none_not_a_class():
    assert classify(set())["measured_class"] == "none"


# ---------------------------------------------------------------------------
# Paper key and predicted pairs
# ---------------------------------------------------------------------------

def test_paper_key_uses_document_iri_when_subject_is_document():
    g = _graph(f'<{PREFIX}documents/10> ns1:paperID "36" ; ns1:hasAuthor <{PREFIX}persons/14> .')
    subject = rdflib.URIRef(PREFIX + "documents/10")
    assert paper_key(subject, g, PREFIX) == "10"


def test_paper_key_uses_literal_for_junction_rows():
    g = _graph(f'<{PREFIX}co_author_paper/7_1> ns1:paperID "1" ; ns1:hasCo-author <{PREFIX}persons/7> .')
    subject = rdflib.URIRef(PREFIX + "co_author_paper/7_1")
    assert paper_key(subject, g, PREFIX) == "1"


def test_predicted_pairs_counts_self_loops_and_unresolved():
    body = (
        f'<{PREFIX}co_author_paper/7_1> ns1:paperID "1" ; ns1:hasCo-author <{PREFIX}persons/7> .\n'
        f'<{PREFIX}persons/9> ns1:hasCo-author <{PREFIX}persons/9> .\n'  # self-loop, no paper
        f'<{PREFIX}persons/8> ns1:hasCo-author <{PREFIX}persons/7> .\n'  # no paper, not a self-loop
    )
    pairs, unresolved = predicted_pairs(_graph(body), "hasCo-author", PREFIX)
    assert pairs == {("1", "7")}
    assert unresolved == {"self_loop": 1, "no_paper": 1, "not_person": 0, "total": 2}


def test_paper_id_convention_counts_which_column_matches():
    rows = {"papers": [{"id": "1", "paper_id": "36"}, {"id": "2", "paper_id": "5"}]}
    body = (
        f'<{PREFIX}co_author_paper/7_1> ns1:paperID "1" ; ns1:hasCo-author <{PREFIX}persons/7> .\n'
        f'<{PREFIX}documents/2> ns1:paperID "36" ; ns1:hasCo-author <{PREFIX}persons/7> .\n'
        f'<{PREFIX}documents/9> ns1:paperID "999" ; ns1:hasCo-author <{PREFIX}persons/7> .\n'
    )
    counts = paper_id_convention(_graph(body), "hasCo-author", rows, PREFIX)
    assert counts == {"papers_id": 1, "papers_paper_id": 1, "neither": 1}


# ---------------------------------------------------------------------------
# Link measures
# ---------------------------------------------------------------------------

def _relation(name: str):
    return next(r for r in RELATIONS if r.name == name)


def test_recall_precision_and_fanout_bias():
    # Truth: paper 1 has persons a and b; paper 2 has person a.
    rows = {"co_author_paper": [{"cid": "a", "pid": "1"}, {"cid": "b", "pid": "1"}, {"cid": "a", "pid": "2"}]}
    # Prediction: paper 1 emits only a, paper 2 emits a, plus an invented link (paper 2, b).
    body = (
        f'<{PREFIX}co_author_paper/a_1> ns1:paperID "1" ; ns1:hasCo-author <{PREFIX}persons/a> .\n'
        f'<{PREFIX}co_author_paper/a_2> ns1:paperID "2" ; ns1:hasCo-author <{PREFIX}persons/a> .\n'
        f'<{PREFIX}co_author_paper/b_2> ns1:paperID "2" ; ns1:hasCo-author <{PREFIX}persons/b> .\n'
    )
    result = evaluate_relation(_relation("paper_coauthor"), rows, _graph(body), PREFIX)
    assert result["truth_links"] == 3
    assert result["predicted_links"] == 3
    assert result["matched_links"] == 2
    assert result["recall"] == 2 / 3
    assert result["precision"] == 2 / 3
    # Fan-out 1 truth link: (2, a) -> recovered. Fan-out >1 links: (1, a), (1, b) -> one recovered.
    assert result["truth_links_fanout_1"] == 1
    assert result["recall_fanout_1"] == 1.0
    assert result["truth_links_fanout_gt1"] == 2
    assert result["recall_fanout_gt1"] == 0.5
    # Per paper: paper 1 predicted 1 vs true 2 (-1); paper 2 predicted 2 vs true 1 (+1); mean 0.
    assert result["mean_fanout_error"] == 0.0
    assert result["mean_abs_fanout_error"] == 1.0
    assert result["measured_class"] == "n:m"


def test_empty_truth_gives_none_not_zero():
    result = evaluate_relation(_relation("paper_coauthor"), {}, _graph(""), PREFIX)
    assert result["recall"] is None
    assert result["precision"] is None
    assert result["mean_fanout_error"] is None


# ---------------------------------------------------------------------------
# End to end on a small scenario directory
# ---------------------------------------------------------------------------

def test_measure_end_to_end(tmp_path: Path):
    rodi = tmp_path / "RODI"
    scen = rodi / "data" / "toy"
    scen.mkdir(parents=True)
    _write_dump(
        scen / "dump.sql",
        papers=[(1, 101, 7), (2, 102, None)],
        co_author=[(8, 1)],
    )
    ttl = tmp_path / "import.ttl"
    ttl.write_text(
        TTL_HEADER
        + f'<{PREFIX.replace("cmt_renamed", "toy")}documents/1> ns1:paperID "101" ; ns1:hasAuthor '
        + f'<{PREFIX.replace("cmt_renamed", "toy")}persons/7> .\n'
        + f'<{PREFIX.replace("cmt_renamed", "toy")}co_author_paper/8_1> ns1:paperID "1" ; '
        + f'ns1:hasCo-author <{PREFIX.replace("cmt_renamed", "toy")}persons/8> .\n',
        encoding="utf-8",
    )
    report = measure(rodi, "toy", ttl)
    by_name = {r["relation"]: r for r in report["relations"]}
    assert by_name["paper_author"]["recall"] == 1.0
    assert by_name["paper_author"]["precision"] == 1.0
    assert by_name["paper_coauthor"]["recall"] == 1.0
    assert by_name["paper_coauthor"]["precision"] == 1.0
    # JSON round-trip works, so the report can be saved and compared later.
    json.dumps(report)


def test_truth_paper_author_reads_junction_shape_too():
    """After nm_junction the same links live in paper_author_link; the truth must not change."""
    base = {"papers": [{"id": "1", "author": "7"}, {"id": "2", "author": None}]}
    restructured = {"papers": [{"id": "1"}, {"id": "2"}], "paper_author_link": [{"pid": "1", "aid": "7"}]}
    assert truth_paper_author(base) == truth_paper_author(restructured) == {("1", "7")}

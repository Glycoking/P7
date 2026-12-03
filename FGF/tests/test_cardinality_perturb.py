from __future__ import annotations

import json
from pathlib import Path

import pytest

from coding_fgf.cardinality import truth_paper_coauthor
from coding_fgf.cardinality_perturb import (
    check_integrity,
    make_scenario,
    parse_spec,
)
from coding_fgf.dump_edit import scan_copies
from coding_fgf.schema import parse_copy_data

REAL_RODI = Path(__file__).resolve().parents[2] / "RODI"


def _write_toy(scen: Path) -> None:
    """Four papers, four persons. Paper 1 has two co-authors, paper 2 has one, paper 3 none."""
    scen.mkdir(parents=True)
    lines = [
        "CREATE TABLE papers (", "    id integer NOT NULL,", "    paper_id integer,", "    author integer", ");",
        "CREATE TABLE co_authors (", "    id integer NOT NULL", ");",
        "CREATE TABLE co_author_paper (", "    cid integer NOT NULL,", "    pid integer NOT NULL", ");",
        "COPY papers (id, paper_id, author) FROM stdin;",
        "1\t101\t7", "2\t102\t8", "3\t103\t\\N", r"\.",
        "COPY co_authors (id) FROM stdin;",
        "7", "8", "9", "10", r"\.",
        "COPY co_author_paper (cid, pid) FROM stdin;",
        "8\t1", "9\t1", "9\t2", r"\.",
    ]
    (scen / "dump.sql").write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture()
def toy(tmp_path: Path) -> tuple[Path, str]:
    rodi = tmp_path / "RODI"
    _write_toy(rodi / "data" / "toy")
    return rodi, "toy"


def test_parse_spec_accepts_known_operation():
    assert parse_spec("coauthor_fanout:0.2") == ("coauthor_fanout", 0.2)


@pytest.mark.parametrize("spec", ["unknown:0.2", "coauthor_fanout:0", "coauthor_fanout:1.5", "coauthor_fanout"])
def test_parse_spec_rejects_bad_input(spec):
    with pytest.raises(ValueError):
        parse_spec(spec)


def test_fanout_adds_links_and_keeps_schema(toy, tmp_path: Path):
    rodi, scenario = toy
    out = tmp_path / "out"
    manifest = make_scenario(rodi, scenario, out, "coauthor_fanout", 1.0)
    detail = manifest["detail"]
    # Two papers have co-authors; at level 1.0 both get one extra link.
    assert detail["papers_targeted"] == 2
    assert detail["links_added"] == 2
    assert manifest["schema_changed"] is False

    dump = out / "data" / manifest["name"] / "dump.sql"
    rows = parse_copy_data(dump).rows
    assert len(truth_paper_coauthor(rows)) == 3 + 2
    assert [c for c in rows if c not in ("papers", "co_authors", "co_author_paper")] == []


def test_new_links_never_duplicate_an_existing_pair(toy, tmp_path: Path):
    rodi, scenario = toy
    out = tmp_path / "out"
    make_scenario(rodi, scenario, out, "coauthor_fanout", 1.0)
    rows = parse_copy_data(out / "data" / "toy__card_coauthor_fanout_p100" / "dump.sql").rows
    pairs = [(r["cid"], r["pid"]) for r in rows["co_author_paper"]]
    assert len(pairs) == len(set(pairs))


def test_output_is_deterministic(toy, tmp_path: Path):
    rodi, scenario = toy
    a = make_scenario(rodi, scenario, tmp_path / "a", "coauthor_fanout", 0.5)
    b = make_scenario(rodi, scenario, tmp_path / "b", "coauthor_fanout", 0.5)
    assert a["detail"] == b["detail"]
    assert (tmp_path / "a" / "data" / a["name"] / "dump.sql").read_text() == \
        (tmp_path / "b" / "data" / b["name"] / "dump.sql").read_text()


def test_manifest_written_and_lf_line_endings(toy, tmp_path: Path):
    rodi, scenario = toy
    out = tmp_path / "out"
    manifest = make_scenario(rodi, scenario, out, "coauthor_fanout", 0.5)
    folder = out / "data" / manifest["name"]
    assert json.loads((folder / "cardinality_manifest.json").read_text())["operation"] == "coauthor_fanout"
    assert b"\r\n" not in (folder / "dump.sql").read_bytes()


def test_integrity_check_flags_dangling_foreign_keys():
    copies = scan_copies([
        "COPY papers (id, paper_id, author) FROM stdin;", "1\t101\t7", r"\.",
        "COPY co_authors (id) FROM stdin;", "7", r"\.",
        "COPY co_author_paper (cid, pid) FROM stdin;", "7\t99", r"\.",
    ])
    problems = check_integrity(copies)
    assert any("pid 99" in p for p in problems)


@pytest.mark.skipif(not (REAL_RODI / "data" / "cmt_renamed" / "dump.sql").exists(), reason="RODI data not present")
def test_real_scenario_fanout_keeps_constraints_and_counts(tmp_path: Path):
    out = tmp_path / "out"
    manifest = make_scenario(REAL_RODI, "cmt_renamed", out, "coauthor_fanout", 0.2)
    rows = parse_copy_data(out / "data" / manifest["name"] / "dump.sql").rows
    base = parse_copy_data(REAL_RODI / "data" / "cmt_renamed" / "dump.sql").rows
    assert len(truth_paper_coauthor(base)) == 612
    assert len(truth_paper_coauthor(rows)) == 612 + manifest["detail"]["links_added"]
    assert check_integrity(scan_copies(
        (out / "data" / manifest["name"] / "dump.sql").read_text(encoding="utf-8").split("\n"))) == []

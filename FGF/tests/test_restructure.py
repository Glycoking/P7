from __future__ import annotations

from pathlib import Path

import pytest

from coding_fgf.dump_edit import scan_copies
from coding_fgf.evaluate import parse_qpair
from coding_fgf.restructure import (
    INLINE_QUERIES,
    JUNCTION_QUERIES,
    _sqlite_load,
    check_equivalence,
    make_scenario,
    plan_inline_1to1,
    plan_nm_junction,
    qpair_with_sql,
    render_edited_dump,
    run_reference,
)

REAL_RODI = Path(__file__).resolve().parents[2] / "RODI"

TOY_DUMP = "\n".join([
    "CREATE TABLE papers (",
    "    id integer NOT NULL,",
    "    paper_id integer,",
    "    author integer,",
    "    title character varying(101)",
    ");",
    "CREATE TABLE authors (",
    "    id integer NOT NULL",
    ");",
    "CREATE TABLE paper_full_versions (",
    "    id integer NOT NULL",
    ");",
    "COPY papers (id, paper_id, author, title) FROM stdin;",
    "1\t101\t7\tfirst",
    "2\t102\t\\N\tsecond",
    "3\t103\t8\tthird",
    "\\.",
    "COPY authors (id) FROM stdin;",
    "7", "8", "\\.",
    "COPY paper_full_versions (id) FROM stdin;",
    "1", "3", "\\.",
    "ALTER TABLE ONLY papers",
    '    ADD CONSTRAINT "FKPaperhasAuthor" FOREIGN KEY (author) REFERENCES authors(id) ON DELETE CASCADE;',
    "ALTER TABLE ONLY paper_full_versions",
    '    ADD CONSTRAINT "FKPaperFullVersionURI" FOREIGN KEY (id) REFERENCES papers(id) ON DELETE CASCADE;',
    "",
])

TOY_QUERIES = {
    "Q08": "SELECT COUNT(*) FROM paper_full_versions",
    "Q34": "SELECT papers.title FROM papers NATURAL JOIN paper_full_versions",
    "Q41": "SELECT COUNT(*) FROM papers JOIN authors ON papers.author = authors.id",
}


def _copies() -> dict:
    return scan_copies(TOY_DUMP.split("\n"))


def test_inline_sets_flag_from_membership():
    copies = _copies()
    edit = plan_inline_1to1(copies)
    papers = copies["papers"]
    flag = papers.header.index("full_version")
    assert [row[flag] for row in papers.rows] == ["t", "f", "t"]
    assert edit.drop_tables == {"paper_full_versions"}


def test_inline_removes_side_table_and_its_constraints():
    copies = _copies()
    edit = plan_inline_1to1(copies)
    text = render_edited_dump(TOY_DUMP.split("\n"), copies, edit)
    assert "paper_full_versions" not in text
    assert "full_version boolean" in text


def test_junction_writes_one_row_per_author_link():
    copies = _copies()
    edit = plan_nm_junction(copies)
    link = edit.new_copies["paper_author_link"]
    assert link.header == ["pid", "aid"]
    assert link.rows == [["1", "7"], ["3", "8"]]  # paper 2 has no author, so no row


def test_junction_removes_author_column_and_foreign_key():
    copies = _copies()
    edit = plan_nm_junction(copies)
    text = render_edited_dump(TOY_DUMP.split("\n"), copies, edit)
    papers_block = text[text.index("CREATE TABLE papers ("):]
    papers_block = papers_block[:papers_block.index(");")]
    assert "author integer" not in papers_block
    assert "FKPaperhasAuthor" not in text
    assert "CREATE TABLE paper_author_link (" in text
    assert "paper_author_linkPK" in text


def test_no_comma_is_lost_when_last_column_is_added():
    copies = _copies()
    edit = plan_inline_1to1(copies)
    text = render_edited_dump(TOY_DUMP.split("\n"), copies, edit)
    # The column before the added one must keep its comma, or the DDL is invalid.
    assert "    title character varying(101)," in text
    _sqlite_load(text)  # raises on invalid DDL


def test_sqlite_loader_executes_ddl_as_written():
    """Negative control: a dropped comma between columns must be a load error."""
    broken = TOY_DUMP.replace("    paper_id integer,", "    paper_id integer", 1)
    with pytest.raises(Exception):
        _sqlite_load(broken)


def test_equivalence_passes_for_a_correct_rewrite():
    copies = _copies()
    edit = plan_inline_1to1(copies)
    text = render_edited_dump(TOY_DUMP.split("\n"), copies, edit)
    new_queries = dict(TOY_QUERIES)
    new_queries.update({
        "Q08": "SELECT COUNT(*) FROM papers WHERE papers.full_version",
        "Q34": "SELECT papers.title FROM papers WHERE papers.full_version",
    })
    result = check_equivalence(TOY_DUMP, text, TOY_QUERIES, new_queries)
    assert result["identical"], result["mismatches"]


def test_equivalence_catches_a_wrong_rewrite():
    """Negative control: a rewrite that drops the flag filter must be reported as a change."""
    copies = _copies()
    edit = plan_inline_1to1(copies)
    text = render_edited_dump(TOY_DUMP.split("\n"), copies, edit)
    wrong = dict(TOY_QUERIES)
    wrong["Q34"] = "SELECT papers.title FROM papers WHERE papers.full_version"  # correct rewrite
    wrong["Q08"] = "SELECT COUNT(*) FROM papers"  # counts all 3 papers instead of the 2 full versions
    result = check_equivalence(TOY_DUMP, text, TOY_QUERIES, wrong)
    assert not result["identical"]
    assert [m["query"] for m in result["mismatches"]] == ["Q08"]


def test_run_reference_counts_match_expected():
    conn = _sqlite_load(TOY_DUMP)
    assert run_reference(conn, "SELECT COUNT(*) FROM paper_full_versions") == ["(2,)"]


def test_qpair_rewrite_round_trips_through_parser(tmp_path: Path):
    original = "\n".join([
        "name=Q08 (Papers)", "orderNum=1", "", "sql=SELECT COUNT(*) \\n\\", "FROM paper_full_versions", "",
        "sparql=prefix : <http://cmt#> \\n\\", "SELECT (COUNT(*) AS ?cnt) WHERE {?p a :Paper}", "",
        "categories=other", "",
    ])
    path = tmp_path / "Q08.qpair"
    path.write_text(qpair_with_sql(original, INLINE_QUERIES["Q08"]), encoding="utf-8")
    parsed = parse_qpair(path)
    assert " ".join(parsed["sql"].split()) == " ".join(INLINE_QUERIES["Q08"].split())
    assert "SELECT (COUNT(*) AS ?cnt)" in parsed["sparql"]


def test_query_rewrites_cover_the_queries_that_touch_changed_shapes():
    assert set(INLINE_QUERIES) == {"Q08", "Q32", "Q34", "Q41", "Q42", "Q43"}
    assert set(JUNCTION_QUERIES) == {"Q41"}


@pytest.mark.skipif(not (REAL_RODI / "data" / "cmt_renamed" / "dump.sql").exists(), reason="RODI data not present")
@pytest.mark.parametrize("operation", ["inline_1to1", "nm_junction"])
def test_real_scenario_keeps_reference_answers(tmp_path: Path, operation: str):
    manifest = make_scenario(REAL_RODI, "cmt_renamed", tmp_path, operation)
    assert manifest["equivalence"]["identical"]
    assert manifest["equivalence"]["queries_checked"] == 29
    text = (tmp_path / "data" / manifest["name"] / "dump.sql").read_text(encoding="utf-8")
    _sqlite_load(text)  # the perturbed DDL and data load without errors

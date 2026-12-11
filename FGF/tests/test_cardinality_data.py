from __future__ import annotations

from pathlib import Path

import pytest

from coding_fgf.cardinality import classify
from coding_fgf.cardinality_data import (
    DATA_RELATIONS,
    compare_dumps,
    compare_runs,
    measure_rows,
)
from coding_fgf.cardinality_perturb import make_scenario as make_fanout
from coding_fgf.restructure import make_scenario as make_restructure

REAL_RODI = Path(__file__).resolve().parents[2] / "RODI"
REAL_DUMP = REAL_RODI / "data" / "cmt_renamed" / "dump.sql"
needs_real = pytest.mark.skipif(not REAL_DUMP.exists(), reason="RODI data not present")


# ---------------------------------------------------------------------------
# Classes on synthetic rows
# ---------------------------------------------------------------------------

def test_classify_reports_per_side_maxima_generically():
    result = classify({("1", "a"), ("1", "b"), ("2", "a")})
    assert result["measured_class"] == "n:m"


def test_empty_relation_is_none_and_zero():
    measured = measure_rows({})
    assert all(v["measured_class"] == "none" and v["links"] == 0 for v in measured.values())


def test_paper_author_declared_class_follows_shape():
    base = {"papers": [{"id": "1", "author": "7"}]}
    junction = {"papers": [{"id": "1"}], "paper_author_link": [{"pid": "1", "aid": "7"}]}
    assert measure_rows(base)["paper_author"]["declared_class"] == "1:n"
    assert measure_rows(junction)["paper_author"]["declared_class"] == "n:m"
    assert measure_rows(base)["paper_author"]["pairs"] == measure_rows(junction)["paper_author"]["pairs"]


def test_full_version_pairs_read_from_flag_after_inline():
    before = {"paper_full_versions": [{"id": "1"}, {"id": "3"}]}
    after = {"papers": [{"id": "1", "full_version": "t"}, {"id": "2", "full_version": "f"}, {"id": "3", "full_version": "t"}]}
    assert measure_rows(before)["paper_full_version"]["pairs"] == measure_rows(after)["paper_full_version"]["pairs"]


def test_every_relation_has_a_declared_class():
    assert {r.name for r in DATA_RELATIONS} >= {"paper_author", "paper_coauthor", "paper_reviewer", "review_reviewer",
                                               "conference_member", "pc_member", "paper_full_version", "paper_abstract"}


# ---------------------------------------------------------------------------
# Real base dump: the classes reported in the last analysis
# ---------------------------------------------------------------------------

@needs_real
def test_real_base_classes_match_the_analysis():
    from coding_fgf.cardinality_data import measure_dump
    m = measure_dump(REAL_DUMP)
    expected = {
        "paper_author": "1:n",         # papers.author, up to 6 papers per author
        "paper_coauthor": "n:m",
        "paper_reviewer": "n:m",
        "review_reviewer": "1:n",      # reviews.written
        "conference_member": "n:m",
        "pc_member": "n:m",
        "paper_full_version": "1:1",
        "paper_abstract": "1:1",
    }
    for name, cls in expected.items():
        assert m[name]["measured_class"] == cls, name
    assert m["paper_coauthor"]["links"] == 612
    assert m["paper_author"]["links"] == 367
    assert m["paper_full_version"]["links"] == 367


# ---------------------------------------------------------------------------
# Expected change for each real perturbation (generated, then compared with the base)
# ---------------------------------------------------------------------------

def _changed(result: dict, name: str) -> dict:
    return next(r for r in result["relations"] if r["relation"] == name)


@needs_real
def test_coauthor_fanout_changes_only_co_author_links(tmp_path: Path):
    manifest = make_fanout(REAL_RODI, "cmt_renamed", tmp_path, "coauthor_fanout", 0.2)
    arm = tmp_path / "data" / manifest["name"] / "dump.sql"
    diff = compare_dumps(REAL_DUMP, arm)

    co = _changed(diff, "paper_coauthor")
    assert co["links_before"] == 612
    assert co["links_after"] == 612 + manifest["detail"]["links_added"]
    assert co["max_right_per_left_before"] == 2
    assert co["max_right_per_left_after"] == 3
    assert co["measured_changed"] is False          # still n:m
    assert co["same_links"] is False                # more links, as intended

    for other in diff["relations"]:
        if other["relation"] != "paper_coauthor":
            assert other["same_links"], other["relation"]
            assert not other["measured_changed"], other["relation"]


@needs_real
def test_inline_1to1_keeps_links_and_class(tmp_path: Path):
    manifest = make_restructure(REAL_RODI, "cmt_renamed", tmp_path, "inline_1to1")
    arm = tmp_path / "data" / manifest["name"] / "dump.sql"
    diff = compare_dumps(REAL_DUMP, arm)

    full = _changed(diff, "paper_full_version")
    assert full["same_links"] is True
    assert full["measured_before"] == full["measured_after"] == "1:1"
    assert full["links_after"] == 367

    for other in diff["relations"]:
        assert other["same_links"], other["relation"]
        assert not other["measured_changed"], other["relation"]


@needs_real
def test_nm_junction_changes_declared_class_but_not_data(tmp_path: Path):
    manifest = make_restructure(REAL_RODI, "cmt_renamed", tmp_path, "nm_junction")
    arm = tmp_path / "data" / manifest["name"] / "dump.sql"
    diff = compare_dumps(REAL_DUMP, arm)

    author = _changed(diff, "paper_author")
    assert author["declared_before"] == "1:n"
    assert author["declared_after"] == "n:m"        # the schema now allows many authors per paper
    assert author["declared_changed"] is True
    assert author["measured_before"] == author["measured_after"] == "1:n"  # the data did not change
    assert author["same_links"] is True
    assert author["links_after"] == 367

    for other in diff["relations"]:
        if other["relation"] != "paper_author":
            assert other["same_links"], other["relation"]
            assert not other["declared_changed"], other["relation"]


# ---------------------------------------------------------------------------
# Pipeline-level comparison
# ---------------------------------------------------------------------------

def _report(recall: float, precision: float) -> dict:
    return {"relations": [{"relation": "paper_coauthor", "recall": recall, "precision": precision}]}


def test_difference_inside_noise_is_not_an_effect():
    base = [_report(0.90, 0.95), _report(0.92, 0.95), _report(0.91, 0.94)]
    rows = compare_runs(base, _report(0.915, 0.945))
    assert rows[0]["recall"]["verdict"] == "within noise"
    assert rows[0]["recall"]["noise_floor"] == pytest.approx(0.02)


def test_difference_larger_than_noise_is_an_effect():
    base = [_report(0.90, 0.95), _report(0.92, 0.95), _report(0.91, 0.94)]
    rows = compare_runs(base, _report(0.60, 0.95))
    assert rows[0]["recall"]["verdict"] == "exceeds noise"
    assert rows[0]["recall"]["delta"] == pytest.approx(0.60 - 0.91)


def test_single_base_run_has_no_noise_estimate():
    rows = compare_runs([_report(0.9, 0.9)], _report(0.5, 0.9))
    assert rows[0]["recall"]["verdict"] == "no noise estimate"


def test_missing_arm_value_is_not_applicable():
    rows = compare_runs([_report(0.9, 0.9)], _report(None, 0.9))
    assert rows[0]["recall"]["verdict"] == "N/A"


def test_compare_runs_requires_a_base():
    with pytest.raises(ValueError):
        compare_runs([], _report(0.5, 0.5))

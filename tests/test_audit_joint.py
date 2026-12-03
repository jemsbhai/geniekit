"""The stronger reader: a joint table that the reader requires for a group of variables.

The reader of a release links two tables through the counts that both state, and through nothing else. With
``joint`` it also requires, for a group of variables of the cohort, that one table of all of them exists,
whose margins are the counts with fewer of these variables. For three variables of which each pair has a
two-way table in the release, that is a three-way table whose two-way margins agree with those tables. The
counts that are judged stay the same, so the two readers can be compared count by count.

The releases below are written by hand or drawn from a seeded generator. The drawn ones are compared with a
listing of every joint table, which the tests make on their own. No cohort, synthetic or real, is read.
"""

from __future__ import annotations

import random

import pandas as pd
import pytest

from geniekit.aggregate import audit, model, policies, release

from .test_audit_filter import STATED, by_sex_and_stage, listing, make, stage_of_women, stated
from .test_audit_policies import cell, two_way

pytest.importorskip("scipy.optimize", reason="the audit solves integer programs with SciPy")

TWO = ("1", "2")
ABC = [("a", "b", "c")]


# ----------------------------------------------------------------------------- constructed releases
def three(a_by_c: list[list], **settings) -> release.Release:
    """Forty patients by three variables of two levels each: a by b, b by c, and a by c as it is given.

    Behind the tables is one table of the forty patients, in which 3 of them have a=2 and c=1.
    """
    populations = {"all": release.Population("All patients", {"a": TWO, "b": TWO, "c": TWO})}
    tables = {
        "a_by_b": two_way("all", "a", TWO, "b", TWO, [[11, 9, 20], [9, 11, 20], [20, 20, 40]]),
        "b_by_c": two_way("all", "b", TWO, "c", TWO, [[13, 7, 20], [7, 13, 20], [20, 20, 40]]),
        "a_by_c": two_way("all", "a", TWO, "c", TWO, a_by_c),
    }
    return make(tables, populations, **({"policy": "sdctable", "hidden": (0, None)} | settings))


HIDDEN = [[None, None, 20], [None, None, 20], [20, 20, 40]]
SMALL = cell("all", a="2", c="1")


# ----------------------------------------------------------------------------- what the option changes
def test_a_joint_table_narrows_what_shared_margins_leave_open():
    shown = three(HIDDEN)
    first = release.audit(shown, values="all")
    # the four cells of a by c are hidden, and their margins leave every value from 0 to 20 open
    assert first.result[SMALL].feasible == set(range(21)) and first.passes is True and first.joint == ()
    assert audit.outcome(first.result[SMALL], true=3, k=5) == "protected"
    # a table of a, b and c with these three tables as its margins leaves 2 to 16 patients in that cell
    strong = release.audit(shown, joint=ABC, values="all")
    assert strong.result[SMALL].feasible == set(range(2, 17))
    assert audit.outcome(strong.result[SMALL], true=3, k=5) == "narrowed"
    assert strong.passes is False and strong.joint == (("a", "b", "c"),)
    # the cells beside it hold 4 to 18 patients, so that of the small values only 4 is left for them
    assert strong.result[cell("all", a="1", c="1")].feasible == set(range(4, 19))
    assert set(strong.result.failing) == {cell("all", a=a, c=c) for a in TWO for c in TWO}
    brief = release.audit(shown, joint=ABC)
    assert brief.result[SMALL].sensitive == {2, 3, 4} and brief.result.failing == strong.result.failing


def test_the_same_counts_are_judged_with_a_joint_table_and_without():
    shown = three(HIDDEN)
    first, strong = release.audit(shown), release.audit(shown, joint=ABC)
    assert list(strong.result.findings) == list(first.result.findings)
    # the eight cells of the joint table carry relations: they are part of every assignment, and not judged
    inner = cell("all", a="2", b="1", c="1")
    with pytest.raises(KeyError):
        strong.result[inner]
    witness = strong.result.witness(SMALL, 3)
    assert witness[SMALL] == 3 == witness[inner] + witness[cell("all", a="2", b="2", c="1")]
    assert len(witness) == len(first.result.witness(SMALL, 3)) + 8
    held = release.reader(shown, joint=ABC)
    assert len(held.keys) == len(release.reader(shown).keys) + 8
    # the option says what was required, in the audit and in its summary
    assert "joint tables required: a by b by c" in strong.summary().splitlines()
    assert "joint" not in first.summary()
    several = release.audit(shown, joint=[("a", "b"), ["b", "c", "a"]])
    assert several.joint == (("a", "b"), ("b", "c", "a"))
    assert "joint tables required: a by b; b by c by a" in several.summary().splitlines()
    assert dict(several.result.findings) == dict(strong.result.findings)


def test_a_joint_table_of_two_variables_adds_nothing():
    shown = three(HIDDEN)
    first = release.audit(shown, values="all")
    for pair in (("a", "c"), ("c", "a"), ("a", "b")):
        assert dict(release.audit(shown, joint=[pair], values="all").result.findings) == dict(
            first.result.findings
        )


def test_tables_that_agree_in_pairs_need_not_come_from_one_table():
    # a and b always agree, b and c always agree, and a and c never do
    populations = {"all": release.Population("All patients", {"a": TWO, "b": TWO, "c": TWO})}
    same, other = [[10, 0, 10], [0, 10, 10], [10, 10, 20]], [[0, 10, 10], [10, 0, 10], [10, 10, 20]]
    tables = {
        "a_by_b": two_way("all", "a", TWO, "b", TWO, same),
        "b_by_c": two_way("all", "b", TWO, "c", TWO, same),
        "a_by_c": two_way("all", "a", TWO, "c", TWO, other),
    }
    shown = make(tables, populations, policy="primary", hidden=(1, 4))
    first = release.audit(shown)
    assert first.result.consistent is True and first.passes is True
    strong = release.audit(shown, joint=ABC)
    assert strong.result.consistent is False and strong.passes is False and strong.exit_code == 1
    # with a and c in agreement as well, one table of the three exists
    tables["a_by_c"] = two_way("all", "a", TWO, "c", TWO, same)
    assert release.audit(make(tables, populations, policy="primary", hidden=(1, 4)), joint=ABC).passes is True


def test_a_pair_without_a_table_is_tied_through_counts_that_are_not_judged():
    # a by b and b by c alone: a table of the three exists for every such pair, so nothing is gained
    shown = three(HIDDEN)
    tables = {name: table for name, table in shown.tables.items() if name != "a_by_c"}
    two = make(tables, shown.populations, policy="sdctable", hidden=(0, None))
    first, strong = release.audit(two, values="all"), release.audit(two, joint=ABC, values="all")
    assert dict(strong.result.findings) == dict(first.result.findings)
    with pytest.raises(KeyError):
        strong.result[SMALL]  # a by c is in no table of this release, and the option does not judge it
    assert strong.result.witness("all", 40)[SMALL] in range(2, 17)


def test_a_joint_table_changes_nothing_where_a_filter_ties_the_cells_already():
    first, second = by_sex_and_stage(), stage_of_women([None, 60, None, 280, 394])
    plain = release.audit(first, second, cohort_size=720)
    joined = release.audit(first, second, cohort_size=720, joint=[("sex", "stage")])
    # the cells of sex by stage were brought in by the filtered population, and they stay judged
    assert dict(joined.result.findings) == dict(plain.result.findings)
    assert cell("all", sex="Male", stage="III") in joined.result.findings


def test_groups_that_cannot_be_joined_are_refused():
    shown = three(HIDDEN)
    for joint in ("abc", ["abc"], [("a", "b"), "c"], [("a", 1)], [(1, 2)]):
        with pytest.raises(TypeError):
            release.audit(shown, joint=joint)
        with pytest.raises(TypeError):
            release.reader(shown, joint=joint)
    for joint in ([("a",)], [()], [("a", "a")], [("a", "b", "a")], [("a", "d")], [("a", "b"), ("b", "sex")]):
        with pytest.raises(ValueError):
            release.audit(shown, joint=joint)
        with pytest.raises(ValueError):
            release.reader(shown, joint=joint)
    assert release.audit(shown, joint=[]).joint == () == release.audit(shown, joint=iter(())).joint
    assert release.audit(shown, joint=iter([iter("ab")])).joint == (("a", "b"),)


# ----------------------------------------------------------------------------- against a listing
LEVELS = {"a": ("a1", "a2"), "b": ("b1", "b2"), "f": ("f1", "f2")}
GROUP = [("a", "b", "f")]
PAIRS = (("a", "b"), ("a", "f"), ("b", "f"))


def drawn(rng: random.Random) -> tuple[release.Release, int, int, int]:
    """One-way and two-way tables of all patients, counted from one drawn table of patients by a, b and f.

    In half of the draws all three two-way tables are there, and the cells of one of them are hidden while
    every other count is shown: that is where a joint table can tell more than the margins do. In the other
    half each two-way table is there with a probability of 0.8, and the counts are hidden by one of the
    three rules, with further counts hidden at random.
    """
    k = rng.choice((3, 5))
    size = rng.randint(8, 14)  # keeps the listing short
    weights = {name: [rng.choice((1, 2, 6)) for _ in listed] for name, listed in LEVELS.items()}
    rows = [
        {name: rng.choices(listed, weights[name])[0] for name, listed in LEVELS.items()} for _ in range(size)
    ]
    frame = pd.DataFrame(rows)
    frame.insert(0, "record_id", [f"P{number}" for number in range(size)])
    layouts = {name: release.Table("all", name) for name in LEVELS}
    block = rng.random() < 0.5
    crossed = list(PAIRS) if block else [pair for pair in PAIRS if rng.random() < 0.8]
    layouts |= {f"{row}_by_{column}": release.Table("all", row, column) for row, column in crossed}
    truth = model.tabulate(frame, layouts, cohort="DRAWN")
    if not block:
        return stated(truth, rng.choice(STATED), k, rng), size, k, len(crossed)
    row, column = rng.choice(PAIRS)
    cells = [count for count in truth.tables[f"{row}_by_{column}"].counts if "&" in count]
    return policies.from_pattern(truth, cells, policy="drawn", k=k, hidden=(0, None)), size, k, 3


DRAWN = range(40)


@pytest.mark.parametrize("seed", DRAWN)
def test_the_stronger_reader_agrees_with_a_listing_of_every_joint_table(seed):
    shown, size, k, _ = drawn(random.Random(seed))
    first = release.audit(shown, k=k, cohort_size=size, values="all")
    strong = release.audit(shown, k=k, cohort_size=size, joint=GROUP, values="all")
    brief = release.audit(shown, k=k, cohort_size=size, joint=GROUP)
    listed = listing([shown], size, list(strong.result.findings))
    assert all(listed.values())  # the table of patients that was drawn is one of the joint tables
    assert list(first.result.findings) == list(strong.result.findings) == list(brief.result.findings)
    small = set(range(1, k))
    for count, values in listed.items():
        # with the joint table the reader finds what the listing finds, and without it no less
        assert strong.result[count].feasible == values, count
        assert first.result[count].feasible >= values, count
        finding = brief.result[count]
        assert finding.sensitive == values & small, count
        assert finding.zero is (0 in values) and finding.above is any(v >= k for v in values), count
    for report in (first, strong, brief):
        assert report.result.consistent is True and report.result.unsettled == 0
    assert strong.passes is all(values & small in (set(), small) for values in listed.values())


def test_the_drawn_tables_put_the_joint_table_to_work():
    """The comparison above is only worth its name if the joint table makes a difference in some draws."""
    seen = {"three tables": 0, "fewer tables": 0, "narrower": 0, "the same": 0}
    for seed in DRAWN:
        shown, size, k, crossed = drawn(random.Random(seed))
        first = release.audit(shown, k=k, cohort_size=size, values="all")
        strong = release.audit(shown, k=k, cohort_size=size, joint=GROUP, values="all")
        narrower = any(
            strong.result[count].feasible < first.result[count].feasible for count in first.result.findings
        )
        seen["three tables" if crossed == 3 else "fewer tables"] += 1
        seen["narrower" if narrower else "the same"] += 1
        assert narrower or dict(strong.result.findings) == dict(first.result.findings)
        assert crossed == 3 or not narrower  # a pair without a table leaves the joint table free
    assert all(count >= 3 for count in seen.values()), seen

"""The policy that hides further counts until the audit passes, on constructed truths.

``audited-suppression`` starts from the small counts and hides more, one round after another, until the
reader of the release can no longer narrow a small count. It comes with two reader rules. With zeros shown,
a hidden count is at least 1 and a zero is never hidden: a small total with two or more parts that are not
zero can then never pass, because the reader knows that it is at least 2. With zeros hideable, a hidden
count is zero or more and a zero is chosen like any other count. No cohort is read.
"""

from __future__ import annotations

import pytest

from geniekit.aggregate import audit, model, policies, release

from .test_audit_policies import AB, SEX, STAGE, cell, one_way, true_for, twelve, two_way

pytest.importorskip("scipy.optimize", reason="the audit solves integer programs with SciPy")

LINE = ("a", "b", "c", "d")


def line(*counts: int) -> model.Truth:
    """One table of a variable with four levels."""
    return model.Truth(
        cohort="TEST v1",
        unit="patient",
        populations={"all": release.Population("All patients", {"v": LINE})},
        tables={"v": one_way("all", "v", LINE, [*counts, sum(counts)])},
    )


def square() -> model.Truth:
    """A two-by-two table of 78 patients with one small cell."""
    populations = {"all": release.Population("All patients", {"r": AB, "c": AB})}
    table = two_way("all", "r", AB, "c", AB, [[3, 20, 23], [15, 40, 55], [18, 60, 78]])
    return model.Truth("TEST v1", "patient", populations, {"r_by_c": table})


def test_a_further_count_is_hidden_until_the_small_count_is_protected():
    # 3, 17, 17 and 50 of 87 patients: the 3 alone would follow from the total
    truth = line(3, 17, 17, 50)
    assert release.audit(policies.primary(truth, 5), cohort_size=87).passes is False
    shown, report = policies.audited_suppression(truth, 5, cohort_size=87)
    # the count with the fewest patients is hidden as well, and of two such the one whose key comes first
    assert shown.tables["v"] == one_way("all", "v", LINE, [None, None, 17, 50, 87])
    assert shown.policy == "audited-suppression" and shown.k == 5 and shown.rounding is None
    assert shown.hidden == (1, None)  # a hidden count is at least 1, and which of them is small is not said
    assert isinstance(report, release.Audit) and report.passes is True and report.cohort_size == 87
    assert report.result[cell("all", v="a")].sensitive == {1, 2, 3, 4}
    assert audit.outcome(report.result[cell("all", v="a")], 3, 5) == "protected"
    assert true_for(shown, truth, 87) and truth == line(3, 17, 17, 50)
    # the release that comes back is the one that was audited, and the same call gives it again
    assert release.audit(shown, cohort_size=87).result.findings == report.result.findings
    assert policies.audited_suppression(truth, 5, cohort_size=87)[0] == shown
    # the total of the table is printed, so the outcome is the same without a published cohort size
    assert policies.audited_suppression(truth, 5)[0] == shown
    # a release that passes as it is has nothing more hidden
    large, report = policies.audited_suppression(line(30, 17, 17, 50), 5, cohort_size=114)
    assert large.tables == line(30, 17, 17, 50).tables and report.passes is True


def test_with_zeros_shown_a_zero_is_never_hidden():
    truth = line(3, 0, 17, 50)
    shown, report = policies.audited_suppression(truth, 5, cohort_size=70, zeros="shown")
    assert shown.tables["v"] == one_way("all", "v", LINE, [None, 0, None, 50, 70])
    assert shown.hidden == (1, None) and report.passes is True
    assert policies.audited_suppression(truth, 5, cohort_size=70)[0] == shown  # this is the rule of the plan


def test_with_zeros_hideable_a_zero_is_chosen_like_any_other_count():
    truth = line(3, 0, 17, 50)
    shown, report = policies.audited_suppression(truth, 5, cohort_size=70, zeros="hideable")
    # the zero has the fewest patients and is hidden first; that does not help, and the 17 follows
    assert shown.tables["v"] == one_way("all", "v", LINE, [None, None, None, 50, 70])
    assert shown.hidden == (0, None) and shown.policy == "audited-suppression" and report.passes is True
    assert report.result[cell("all", v="a")].sensitive == {1, 2, 3, 4}
    assert report.result[cell("all", v="a")].zero is True  # a hidden count may be zero for this reader
    assert true_for(shown, truth, 70)
    for zeros in ("hidden", "", None, True):
        with pytest.raises(ValueError):
            policies.audited_suppression(truth, 5, cohort_size=70, zeros=zeros)


def test_a_small_total_with_two_parts_cannot_pass_while_zeros_are_shown():
    # every stage of the twelve patients has a woman and a man: each total of a stage is at least 2
    truth = twelve()
    shown, report = policies.audited_suppression(truth, 5, cohort_size=12, zeros="shown")
    assert report.passes is False and shown.hidden == (1, None) and true_for(shown, truth, 12)
    failing = set(report.result.failing)
    assert {cell("all", stage=stage) for stage in STAGE} <= failing
    for stage in STAGE:
        assert 1 not in report.result[cell("all", stage=stage)].sensitive
    # the published cohort size is never hidden, however long the search goes on
    assert shown.tables["sex"].counts["all"] == 12 and shown.tables["sex_by_stage"].counts["all"] == 12
    # no small count is shown, and the policy ends although the release does not pass
    for key, value in truth.counts.items():
        if 1 <= value <= 4:
            assert any(key in table.counts and table.counts[key] is None for table in shown.tables.values())
    # with zeros hideable the small counts alone pass
    hideable, report = policies.audited_suppression(truth, 5, cohort_size=12, zeros="hideable")
    small = [key for key, value in truth.counts.items() if 1 <= value <= 4]
    assert hideable == policies.from_pattern(
        truth, small, policy="audited-suppression", k=5, hidden=(0, None)
    )
    assert report.passes is True and true_for(hideable, truth, 12)
    # audited rounding meets the same limit: with zeros shown the twelve patients do not pass
    assert policies.audited_rounding(truth, 5, cohort_size=12, zeros="shown")[1].passes is False


def test_the_search_goes_on_beyond_the_line_of_the_count():
    # one small cell in a two-by-two table: its line and its column do not suffice, and the fourth cell
    # shares no sum with it
    truth = square()
    for zeros, lower in (("shown", 1), ("hideable", 0)):
        shown, report = policies.audited_suppression(truth, 5, cohort_size=78, zeros=zeros)
        assert report.passes is True and shown.hidden == (lower, None), zeros
        counts = shown.tables["r_by_c"].counts
        assert all(counts[cell("all", r=row, c=column)] is None for row in AB for column in AB)
        assert counts["all"] == 78 and counts[cell("all", r="b")] == 55 and counts[cell("all", c="b")] == 60
        assert report.result[cell("all", r="a", c="a")].sensitive == {1, 2, 3, 4}
        assert true_for(shown, truth, 78)


def test_a_second_release_is_made_so_that_the_pair_passes():
    # sex of 100 patients, and of the 95 of them who are outside one institution
    sex = {"sex": SEX}
    whole = {"all": release.Population("All patients", sex)}
    parts = {**whole, "rest": release.Population("Patients outside one institution", sex, "all")}
    first_truth = model.Truth("TEST v1", "patient", whole, {"sex": one_way("all", "sex", SEX, [40, 60, 100])})
    second_truth = model.Truth(
        "TEST v1", "patient", parts, {"sex_rest": one_way("rest", "sex", SEX, [37, 58, 95])}
    )
    first, report = policies.audited_suppression(first_truth, 5, cohort_size=100)
    assert first.tables == first_truth.tables and report.passes is True
    # on its own the second release passes as well, and the pair gives the three women away
    alone, report = policies.audited_suppression(second_truth, 5, cohort_size=100)
    assert alone.tables == second_truth.tables and report.passes is True
    assert release.audit(first, alone, cohort_size=100).passes is False
    # with the first release standing, the two levels of the part are hidden and its size is shown
    second, report = policies.audited_suppression(second_truth, 5, cohort_size=100, standing=[first])
    assert second.tables == {"sex_rest": one_way("rest", "sex", SEX, [None, None, 95])}
    assert report.passes is True and report.releases == 2
    assert report.result["all-rest|sex=Female"].sensitive == {1, 2, 3, 4}
    assert audit.outcome(report.result["all-rest|sex=Female"], 3, 5) == "protected"
    assert release.audit(first, second, cohort_size=100).passes is True
    assert first.tables == first_truth.tables  # the standing release is left as it is


def test_open_questions_and_wrong_arguments():
    truth = line(3, 17, 17, 50)

    def stuck(program, time_limit):
        return audit.LIMIT, None

    # a solver that settles nothing: the policy stops, hides nothing further and passes nothing
    shown, report = policies.audited_suppression(truth, 5, cohort_size=87, solver=stuck)
    assert report.passes is None and report.verdict == "unsettled"
    assert shown.tables["v"] == one_way("all", "v", LINE, [None, 17, 17, 50, 87])
    limits = []

    def recording(program, time_limit):
        limits.append(time_limit)
        return audit.highs(program, time_limit)

    policies.audited_suppression(truth, 5, cohort_size=87, time_limit=2.5, solver=recording)
    assert set(limits) == {2.5}
    with pytest.raises(ValueError):
        policies.audited_suppression(truth, 2, cohort_size=87)
    with pytest.raises(ValueError):
        policies.audited_suppression(policies.primary(truth, 5), 5, cohort_size=87)  # not a truth

"""The measure of group disclosure: what a release tells about every patient of a group.

A pair of a group and a row variable is counted in the true tables when every patient of the group has the
same value of the variable, other than a missing one. The reader has established the pair when every other
cell of the line of the group has 0 as its only possible value. The tests write small truths and releases by
hand, work out by hand what follows from each release, and compare.

No real cohort is read. The last test counts the pairs of synthetic cohorts a second time from the table of
patients, apart from the package.
"""

from __future__ import annotations

import dataclasses

import pytest

from geniekit import aggregate, harmonize, synthetic
from geniekit.aggregate import audit, measures, model, policies, release
from geniekit.aggregate.measures import GroupDisclosure
from geniekit.releases import COHORTS

from .test_audit_policies import cell, one_way, two_way

pytest.importorskip("scipy.optimize", reason="the audit solves integer programs with SciPy")

SEX = ("Female", "Male")
STAGE = ("I", "II", "IV")
SITE = ("A", "B", "C")
GRADE = ("high", "low")


# ----------------------------------------------------------------------------- constructed truths
def truth(tables: dict, **variables: tuple[str, ...]) -> model.Truth:
    """A truth of the test cohort, whose one population is the cohort."""
    return model.Truth("TEST v1", "patient", {"all": release.Population("All patients", variables)}, tables)


def sex_by_stage(lines: list[list]) -> release.Table:
    return two_way("all", "sex", SEX, "stage", STAGE, lines)


def men_at_one_stage() -> model.Truth:
    """Sex by stage of 140 patients: the 40 men are all at stage IV, and the 100 women are at three stages."""
    lines = [[20, 30, 50, 100], [0, 0, 40, 40], [20, 30, 90, 140]]
    return truth({"sex_by_stage": sex_by_stage(lines)}, sex=SEX, stage=STAGE)


def by_hand(lines: list[list], **settings) -> release.Release:
    """A release of sex by stage that is written by hand: a hidden count is 0 or more, and k is 5."""
    settings = {
        "cohort": "TEST v1",
        "unit": "patient",
        "policy": "by-hand",
        "k": 5,
        "hidden": (0, None),
    } | settings
    populations = {"all": release.Population("All patients", {"sex": SEX, "stage": STAGE})}
    return release.Release(populations=populations, tables={"sex_by_stage": sex_by_stage(lines)}, **settings)


def measured(lines: list[list], **options) -> GroupDisclosure:
    """The measure of the men at one stage, for a release written by hand and audited with 140 patients."""
    report = release.audit(by_hand(lines), cohort_size=140, **options)
    return measures.group_disclosure(men_at_one_stage(), report)


def stuck(program, time_limit):
    """A solver that settles nothing."""
    return audit.LIMIT, None


# ----------------------------------------------------------------------------- the pairs and the reader
def test_a_pair_is_counted_in_the_truth_and_established_from_shown_zeros():
    assert measures.GROUPS == ("sex", "institution", "race_ethnicity")
    whole = men_at_one_stage()
    shown = policies.primary(whole, 5)  # no count is from 1 to 4, so every count is shown
    assert shown.tables == whole.tables
    report = release.audit(shown, cohort_size=140)
    # every man is at stage IV: one pair. The release shows 0 men at stage I and 0 at stage II
    measure = measures.group_disclosure(whole, report)
    assert measure == GroupDisclosure(pairs=1, established=1, unsettled=0, variables=("sex",))
    # the outcome holds numbers and the names of group variables, and nothing else
    assert dataclasses.asdict(measure) == {
        "pairs": 1,
        "established": 1,
        "unsettled": 0,
        "variables": ("sex",),
    }
    with pytest.raises(dataclasses.FrozenInstanceError):
        measure.pairs = 2
    # with stage as a group variable the table is read both ways: stage I and stage II hold women only
    both = measures.group_disclosure(whole, report, groups=("sex", "stage"))
    assert both == GroupDisclosure(pairs=3, established=3, unsettled=0, variables=("sex", "stage"))
    only = measures.group_disclosure(whole, report, groups=["stage"])
    assert only == GroupDisclosure(pairs=2, established=2, unsettled=0, variables=("stage",))
    # the audit can hold more than the release of this truth
    other = truth({"sex": one_way("all", "sex", SEX, [100, 40, 140])}, sex=SEX)
    together = release.audit(shown, policies.primary(other, 5), cohort_size=140)
    assert measures.group_disclosure(whole, together) == measure


def test_a_zero_that_follows_from_other_counts_establishes_a_pair():
    # the two zeros of the men are hidden: the 40 men and the 40 men at stage IV are shown, so both follow
    assert measured([[20, 30, 50, 100], [None, None, 40, 40], [20, 30, 90, 140]]) == GroupDisclosure(
        pairs=1, established=1, unsettled=0, variables=("sex",)
    )
    # the whole line of the men is hidden, with its margin: the columns and the women still give it
    assert measured([[20, 30, 50, 100], [None, None, None, None], [20, 30, 90, 140]]).established == 1
    # a block of four cells is hidden, at stages I and IV: up to 20 men can be at stage I
    block = [[None, 30, None, 100], [None, 0, None, 40], [20, 30, 90, 140]]
    assert measured(block) == GroupDisclosure(pairs=1, established=0, unsettled=0, variables=("sex",))
    # the reader does not have to know that the group holds a patient: the zeros of the men are shown, and
    # the number of men, which is their number at stage IV, could be any from 0 to 90
    unknown = [[20, 30, None, None], [0, 0, None, None], [20, 30, 90, 140]]
    report = release.audit(by_hand(unknown), cohort_size=140)
    assert report.result.findings[cell("all", sex="Male")].zero is True
    assert measures.group_disclosure(men_at_one_stage(), report).established == 1


def test_a_release_that_rounds_can_establish_a_pair():
    whole = men_at_one_stage()
    for policy in (policies.round_independent, policies.round_summed):
        rounded = policy(whole, 5)
        counts = rounded.tables["sex_by_stage"].counts
        assert counts[cell("all", sex="Male", stage="I")] == 0 and rounded.rounding == (5, 7)
        report = release.audit(rounded, cohort_size=140)
        # a shown 0 is a 0 under rounding as well
        assert measures.group_disclosure(whole, report) == GroupDisclosure(1, 1, 0, ("sex",))


def test_a_pair_is_unsettled_while_a_question_about_its_line_is_open():
    hidden_zeros = [[20, 30, 50, 100], [None, None, 40, 40], [20, 30, 90, 140]]
    # the solver settles nothing: whether the hidden counts of the men are 0 stays open
    assert measured(hidden_zeros, solver=stuck) == GroupDisclosure(
        pairs=1, established=0, unsettled=1, variables=("sex",)
    )
    assert measured(hidden_zeros, solver=stuck, arithmetic=False).unsettled == 1
    # a shown 0 needs no question
    shown = [[20, 30, 50, 100], [0, 0, 40, 40], [20, 30, 90, 140]]
    assert measured(shown, solver=stuck) == GroupDisclosure(1, 1, 0, ("sex",))
    # while it is open whether a man can be at stage I, the pair is unsettled; once the solver has answered,
    # a value above 0 is known to be possible, and the pair is not established
    block = [[None, 30, None, 100], [None, 0, None, 40], [20, 30, 90, 140]]
    assert measured(block, solver=stuck) == GroupDisclosure(1, 0, 1, ("sex",))
    assert measured(block) == GroupDisclosure(1, 0, 0, ("sex",))
    # the same holds when the values from 1 to 4 are ruled out and the question about 5 and more is open
    report = release.audit(by_hand(hidden_zeros), cohort_size=140)
    count = cell("all", sex="Male", stage="I")
    finding = dataclasses.replace(report.result.findings[count], above=None, passes=None)
    result = dataclasses.replace(report.result, findings={**report.result.findings, count: finding})
    left_open = dataclasses.replace(report, result=result)
    assert measures.group_disclosure(men_at_one_stage(), report) == GroupDisclosure(1, 1, 0, ("sex",))
    assert measures.group_disclosure(men_at_one_stage(), left_open) == GroupDisclosure(1, 0, 1, ("sex",))


# ----------------------------------------------------------------------------- groups and values
def test_patients_without_a_value_are_a_group_and_not_a_value():
    sexes, stages = (*SEX, model.MISSING), ("I", "II", model.MISSING)
    lines = [[10, 20, 5, 35], [0, 0, 12, 12], [0, 6, 0, 6], [10, 26, 17, 53]]
    whole = truth(
        {"sex_by_stage": two_way("all", "sex", sexes, "stage", stages, lines)}, sex=sexes, stage=stages
    )
    report = release.audit(policies.primary(whole, 5), cohort_size=53)
    # the 6 patients without a sex are all at stage II: a pair. The 12 men all have no stage: not a pair
    assert measures.group_disclosure(whole, report) == GroupDisclosure(1, 1, 0, ("sex",))
    # read the other way, stage I holds women only, and the patients without a stage are a group as well:
    # they are women and men, so they give no pair
    assert measures.group_disclosure(whole, report, groups=("stage",)).pairs == 1


def test_a_level_without_a_patient_is_no_group():
    lines = [[20, 30, 50, 100], [0, 0, 0, 0], [20, 30, 50, 100]]
    whole = truth({"sex_by_stage": sex_by_stage(lines)}, sex=SEX, stage=STAGE)
    report = release.audit(policies.primary(whole, 5), cohort_size=100)
    assert measures.group_disclosure(whole, report) == GroupDisclosure(0, 0, 0, ("sex",))


def test_two_group_variables_are_read_both_ways():
    # the 50 women are at sites A and B, and the 25 men are all at site C
    lines = [[30, 20, 0, 50], [0, 0, 25, 25], [30, 20, 25, 75]]
    table = two_way("all", "sex", SEX, "institution", SITE, lines)
    whole = truth({"sex_by_institution": table}, sex=SEX, institution=SITE)
    report = release.audit(policies.primary(whole, 5), cohort_size=75)
    # the men with their site, and each of the three sites with its one sex
    assert measures.group_disclosure(whole, report) == GroupDisclosure(4, 4, 0, ("sex", "institution"))
    assert measures.group_disclosure(whole, report, groups=("institution",)).pairs == 3
    # the same table under another name, turned, adds nothing
    turned = two_way(
        "all", "institution", SITE, "sex", SEX, [[30, 0, 30], [20, 0, 20], [0, 25, 25], [50, 25, 75]]
    )
    twice = dataclasses.replace(whole, tables={**whole.tables, "institution_by_sex": turned})
    again = release.audit(policies.primary(twice, 5), cohort_size=75)
    assert measures.group_disclosure(twice, again) == GroupDisclosure(4, 4, 0, ("sex", "institution"))


def test_a_truth_without_a_table_by_a_group_variable_has_no_pair():
    # stage by grade: neither is a group variable, although every patient at stage I has a high grade
    lines = [[20, 0, 20], [10, 30, 40], [5, 5, 10], [35, 35, 70]]
    by_grade = two_way("all", "stage", STAGE, "grade", GRADE, lines)
    whole = truth({"stage_by_grade": by_grade}, stage=STAGE, grade=GRADE)
    report = release.audit(policies.primary(whole, 5), cohort_size=70)
    assert measures.group_disclosure(whole, report) == GroupDisclosure(0, 0, 0, ())
    assert measures.group_disclosure(whole, report, groups=("stage",)).pairs == 1
    # a one-way table by a group variable is not a table of pairs
    alone = truth({"sex": one_way("all", "sex", SEX, [100, 40, 140])}, sex=SEX)
    report = release.audit(policies.primary(alone, 5), cohort_size=140)
    assert measures.group_disclosure(alone, report) == GroupDisclosure(0, 0, 0, ())
    # a table of a part of the cohort is not looked at: the pairs are those of all patients
    populations = {
        "all": release.Population("All patients", {"sex": SEX, "stage": STAGE}),
        "known": release.Population("Patients with a known status", {"sex": SEX, "stage": STAGE}, "all"),
    }
    part = two_way(
        "known", "sex", SEX, "stage", STAGE, [[20, 30, 50, 100], [0, 0, 40, 40], [20, 30, 90, 140]]
    )
    nested = model.Truth("TEST v1", "patient", populations, {"sex_by_stage_known": part})
    report = release.audit(policies.primary(nested, 5), cohort_size=200)
    assert measures.group_disclosure(nested, report) == GroupDisclosure(0, 0, 0, ())


# ----------------------------------------------------------------------------- what is refused
def test_an_audit_that_is_not_of_a_release_of_the_truth_is_refused():
    whole = men_at_one_stage()
    # an audit without a finding for a cell of the line
    other = truth({"sex": one_way("all", "sex", SEX, [100, 40, 140])}, sex=SEX)
    elsewhere = release.audit(policies.primary(other, 5), cohort_size=140)
    with pytest.raises(ValueError, match="no finding") as refused:
        measures.group_disclosure(whole, elsewhere)
    assert "Male" not in str(refused.value) and "sex_by_stage" in str(refused.value)
    # an audit of a release that shows 3 men at stage I, where the truth holds none
    untrue = release.audit(by_hand([[20, 30, 50, 100], [3, 0, 37, 40], [23, 30, 87, 140]]), cohort_size=140)
    with pytest.raises(ValueError, match="rules out the true value") as refused:
        measures.group_disclosure(whole, untrue)
    assert "Male" not in str(refused.value)
    # what is no audit, and groups given as one text
    report = release.audit(policies.primary(whole, 5), cohort_size=140)
    for what in (policies.primary(whole, 5), report.result, None):
        with pytest.raises(TypeError, match="audit"):
            measures.group_disclosure(whole, what)
    with pytest.raises(TypeError, match="groups"):
        measures.group_disclosure(whole, report, groups="sex")
    # a truth whose counts do not add up
    lines = [[20, 30, 50, 100], [0, 0, 40, 41], [20, 30, 90, 140]]
    with pytest.raises(ValueError):
        measures.group_disclosure(truth({"sex_by_stage": sex_by_stage(lines)}, sex=SEX, stage=STAGE), report)


# ----------------------------------------------------------------------------- synthetic cohorts
def pairs_of(table, rows: list[str], group: str) -> int:
    """The pairs of one group variable, counted from the table of patients with pandas alone."""

    def without_value(column):
        return column.isna() | (column.astype(object) == "")

    groups = table[group].astype(object).where(~without_value(table[group]), "no value")
    found = 0
    for variable in rows:
        if variable == group:
            continue
        nothing = without_value(table[variable])
        for _, members in table.groupby(groups, sort=False).groups.items():
            values = table.loc[members, variable]
            if not nothing.loc[members].any() and values.nunique() == 1:
                found += 1
    return found


@pytest.mark.parametrize("cohort", COHORTS)
def test_the_pairs_of_a_synthetic_cohort(cohort):
    data = harmonize.harmonize(synthetic.generate(cohort, n_patients=200, seed=3))
    table = aggregate.first_index_cancers(aggregate.analytic_table(data))
    routine = model.routine(table)
    whole = model.tabulate(table, routine, cohort=f"{cohort} synthetic")
    rows = [layout.rows for layout in routine.values() if layout.columns is None]
    used = tuple(name for name in measures.GROUPS if name in rows)
    expected = sum(pairs_of(table, rows, group) for group in used)
    # primary hides the counts from 1 to 4 and shows every 0, so the reader establishes every pair
    shown = policies.primary(whole, 5)
    report = release.audit(shown, cohort_size=len(table))
    measure = measures.group_disclosure(whole, report)
    assert measure == GroupDisclosure(pairs=expected, established=expected, unsettled=0, variables=used)
    assert expected > 0
    if cohort == "Prostate":  # the synthetic prostate cohort holds men only, so sex is no row variable
        assert "sex" not in used

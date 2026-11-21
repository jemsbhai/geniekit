"""The release policies that need no search, on constructed truths and on synthetic cohorts.

A policy turns the true tables of a cohort into a release. The rule that it applies to a count taken alone
is tested first, then the releases that the policies make of constructed truths, then the entry point that
builds a release from a given set of counts to hide. Every release has to be true for its truth: the true
value of each count lies within what the reader of the release is told about it. No real cohort is read.
"""

from __future__ import annotations

import dataclasses

import pandas as pd
import pytest

from geniekit import aggregate, harmonize, synthetic
from geniekit.aggregate import audit, model, policies, release

SEX = ("Female", "Male")
STAGE = ("I", "II", "IV", "Missing")
AB = ("a", "b")


# ----------------------------------------------------------------------------- constructed truths
def cell(population: str, **terms: str) -> str:
    """The key of a count: the population, then its variable=level terms in the order of the names."""
    if not terms:
        return population
    return population + "|" + "&".join(f"{name}={level}" for name, level in sorted(terms.items()))


def one_way(population: str, variable: str, levels: tuple[str, ...], printed: list) -> release.Table:
    """A one-way table from its numbers, the total last. None stands for a hidden count."""
    *values, total = printed
    counts = {
        cell(population, **{variable: level}): value for level, value in zip(levels, values, strict=True)
    }
    counts[population] = total
    return release.Table(population, variable, None, counts)


def two_way(
    population: str,
    rows: str,
    row_levels: tuple[str, ...],
    columns: str,
    column_levels: tuple[str, ...],
    printed: list[list],
) -> release.Table:
    """A two-way table from its lines: each line ends with its margin, and the totals come last."""
    counts = {}
    *body, totals = printed
    for row, line in zip(row_levels, body, strict=True):
        *values, margin = line
        for column, value in zip(column_levels, values, strict=True):
            counts[cell(population, **{rows: row, columns: column})] = value
        counts[cell(population, **{rows: row})] = margin
    *values, total = totals
    for column, value in zip(column_levels, values, strict=True):
        counts[cell(population, **{columns: column})] = value
    counts[population] = total
    return release.Table(population, rows, columns, counts)


def twelve() -> model.Truth:
    """Sex, and sex by stage, of twelve patients: seven women and five men."""
    by_stage = two_way(
        "all", "sex", SEX, "stage", STAGE, [[2, 1, 3, 1, 7], [1, 2, 1, 1, 5], [3, 3, 4, 2, 12]]
    )
    return model.Truth(
        cohort="TEST v1",
        unit="patient",
        populations={"all": release.Population("All patients", {"sex": SEX, "stage": STAGE})},
        tables={"sex": one_way("all", "sex", SEX, [7, 5, 12]), "sex_by_stage": by_stage},
    )


def two_levels(first: int, second: int) -> model.Truth:
    """One table of a variable with the levels a and b."""
    return model.Truth(
        cohort="TEST v1",
        unit="patient",
        populations={"all": release.Population("All patients", {"v": AB})},
        tables={"v": one_way("all", "v", AB, [first, second, first + second])},
    )


def nested() -> model.Truth:
    """Sex of the twelve patients, and of the ten of them who are outside one site."""
    sex = {"sex": SEX}
    return model.Truth(
        cohort="TEST v1",
        unit="patient",
        populations={
            "all": release.Population("All patients", sex),
            "rest": release.Population("Patients outside one site", sex, "all"),
        },
        tables={
            "sex": one_way("all", "sex", SEX, [7, 5, 12]),
            "sex_rest": one_way("rest", "sex", SEX, [6, 4, 10]),
        },
    )


def true_for(shown: release.Release, truth: model.Truth, cohort_size: int | None = None) -> bool:
    """Whether every true count lies within what the reader of a release is told about that count."""
    held = release.reader(shown, cohort_size=cohort_size)
    for key, value in truth.counts.items():
        low, high = held.bounds(key)
        if value < low or (high is not None and value > high):
            return False
    return True


# ----------------------------------------------------------------------------- the rule for one count
def test_the_rule_of_primary_hides_small_counts_only():
    for k in (3, 5, 11):
        rule = policies.rule("primary", k)
        assert isinstance(rule, policies.Rule) and rule.policy == "primary" and rule.k == k
        assert rule.hidden == (1, k - 1) and rule.rounding is None
        assert [rule.show(count) for count in range(k + 3)] == [0, *[None] * (k - 1), k, k + 1, k + 2]
    assert policies.rule("primary", 5) == policies.rule("primary", 5) != policies.rule("primary", 11)
    with pytest.raises(ValueError):
        policies.rule("primary", 2)  # the sensitive range holds two values or more
    with pytest.raises(ValueError):
        policies.rule("primary", 5, base=5)  # this rule rounds nothing
    with pytest.raises(ValueError):
        policies.rule("noise", 5)
    for k in (5.0, "5", True, None):
        with pytest.raises(TypeError):
            policies.rule("primary", k)


def test_the_rule_of_rounding_hides_counts_up_to_its_limit_and_rounds_the_others():
    # at k = 5: base 5, and the counts from 1 to 7 are hidden, because 5 would stand for 3 to 7
    five = policies.rule("round-independent", 5)
    assert five.policy == "round-independent" and five.hidden == (1, 7) and five.rounding == (5, 7)
    assert [five.show(count) for count in range(19)] == [0, *[None] * 7, *[10] * 5, *[15] * 5, 20]
    # at k = 11: base 10 with halves up, and the counts from 1 to 14 are hidden
    eleven = policies.rule("round-independent", 11)
    assert eleven.hidden == (1, 14) and eleven.rounding == (10, 14)
    assert [eleven.show(count) for count in (0, 1, 10, 14, 15, 24, 25, 104, 105)] == [
        0,
        None,
        None,
        None,
        20,
        20,
        30,
        100,
        110,
    ]
    # a shown count is a multiple of the base, and the counts that it stands for hold none from 1 to k-1
    for rule in (five, eleven, policies.rule("round-independent", 11, base=5)):
        base, limit = rule.rounding
        for count in range(limit + 1, 200):
            shown = rule.show(count)
            assert shown % base == 0 and shown - base // 2 <= count <= shown + (base - 1) // 2
            assert max(shown - base // 2, limit + 1) >= rule.k
    # the plan fixes the base for these two thresholds only; elsewhere it has to be given
    with pytest.raises(ValueError):
        policies.rule("round-independent", 7)
    assert policies.rule("round-independent", 7, base=5).rounding == (5, 7)
    # the limit is the largest count whose rounded value could stand for a count from 1 to k-1
    assert policies.rule("round-independent", 5, base=10).rounding == (10, 4)  # 10 stands for 5 to 14
    assert policies.rule("round-independent", 11, base=5).rounding == (5, 12)  # 10 stands for 8 to 12
    assert policies.rule("round-independent", 5, base=5) == five
    for base in (1, 0, -5):
        with pytest.raises(ValueError):
            policies.rule("round-independent", 5, base=base)
    for value in (2.5, 7.0, "7", None, True):
        with pytest.raises(TypeError):
            five.show(value)
    with pytest.raises(ValueError):
        five.show(-1)


# ----------------------------------------------------------------------------- the two policies
def test_primary_hides_the_small_counts_of_every_table():
    truth = twelve()
    shown = policies.primary(truth, 5)
    # every cell of sex by stage is from 1 to 4, and so is every total of a stage
    by_stage = two_way(
        "all", "sex", SEX, "stage", STAGE, [[None] * 4 + [7], [None] * 4 + [5], [None] * 4 + [12]]
    )
    assert shown == release.Release(
        cohort="TEST v1",
        unit="patient",
        policy="primary",
        k=5,
        hidden=(1, 4),
        populations=truth.populations,
        tables={"sex": one_way("all", "sex", SEX, [7, 5, 12]), "sex_by_stage": by_stage},
    )
    assert list(shown.tables) == ["sex", "sex_by_stage"] and shown.rounding is None
    release.check(shown)
    # at k = 11 the seven women and the five men are small counts as well, and the twelve patients are not
    eleven = policies.primary(truth, 11)
    assert eleven.k == 11 and eleven.hidden == (1, 10)
    assert eleven.tables["sex"] == one_way("all", "sex", SEX, [None, None, 12])
    assert truth == twelve()  # the truth is left as it is


def test_round_independent_rounds_every_count_on_its_own():
    def printed(first: int, second: int, k: int = 5, **options) -> release.Table:
        return policies.round_independent(two_levels(first, second), k, **options).tables["v"]

    # the total is rounded like any other count, and is not the sum of what is printed above it
    assert printed(1, 43) == one_way("all", "v", AB, [None, 45, 45])
    assert printed(3, 40) == one_way("all", "v", AB, [None, 40, 45])
    # round-summed prints the same cells, and its total is the sum of the cells that are shown
    assert policies.round_summed(two_levels(3, 40), 5).tables["v"] == one_way("all", "v", AB, [None, 40, 40])
    assert printed(0, 12) == one_way("all", "v", AB, [0, 10, 10])
    assert printed(394, 326) == one_way("all", "v", AB, [395, 325, 720])
    assert printed(15, 105, 11) == one_way("all", "v", AB, [20, 110, 120])
    assert printed(14, 30, 11) == one_way("all", "v", AB, [None, 30, 40])
    assert printed(6, 9, 5, base=10) == one_way("all", "v", AB, [10, 10, 20])
    shown = policies.round_independent(two_levels(1, 43), 5)
    assert shown.policy == "round-independent" and shown.k == 5
    assert shown.hidden == (1, 7) and shown.rounding == (5, 7)
    assert shown.cohort == "TEST v1" and shown.unit == "patient"
    assert shown.populations == two_levels(1, 43).populations
    tens = policies.round_independent(two_levels(15, 105), 11)
    assert tens.hidden == (1, 14) and tens.rounding == (10, 14)
    with pytest.raises(ValueError):
        policies.round_independent(two_levels(1, 43), 7)  # no base is fixed for this threshold


def test_a_policy_keeps_the_declarations_of_a_nested_truth():
    truth = nested()
    shown = policies.primary(truth, 5)
    assert shown.populations == truth.populations and list(shown.populations) == ["all", "rest"]
    assert shown.tables == {
        "sex": one_way("all", "sex", SEX, [7, 5, 12]),
        "sex_rest": one_way("rest", "sex", SEX, [6, None, 10]),
    }
    # each population is protected on its own, so the one woman who is left out is found
    pytest.importorskip("scipy.optimize", reason="the audit solves integer programs with SciPy")
    report = release.audit(shown, cohort_size=12)
    assert report.result["all-rest|sex=Female"].sensitive == {1} and report.passes is False


def test_what_is_not_a_truth_that_adds_up_is_refused():
    shown = policies.primary(twelve(), 5)
    old = twelve().tables["sex"]
    wrong = release.Table("all", "sex", None, {**old.counts, cell("all", sex="Female"): 8})
    broken = dataclasses.replace(twelve(), tables={**twelve().tables, "sex": wrong})
    for make in (policies.primary, policies.round_independent):
        with pytest.raises(ValueError):
            make(shown, 5)  # a release is not a truth
        with pytest.raises(ValueError):
            make(broken, 5)  # eight women and five men are not twelve patients
        with pytest.raises(ValueError):
            make(twelve(), 2)
    with pytest.raises(ValueError):
        policies.from_pattern(broken, [], policy="primary", k=5, hidden=(1, 4))


# ----------------------------------------------------------------------------- a given pattern
def test_a_release_is_built_from_a_given_pattern():
    truth = twelve()
    small = [key for key, value in truth.counts.items() if 1 <= value <= 4]
    assert len(small) == 12  # eight cells and four totals
    assert policies.from_pattern(truth, small, policy="primary", k=5, hidden=(1, 4)) == policies.primary(
        truth, 5
    )
    # an outside tool hid the two levels of sex as well; all it says of a hidden count is that it is a count
    more = [*small, cell("all", sex="Female"), cell("all", sex="Male")]
    tool = policies.from_pattern(truth, more, policy="sdctable", k=5, hidden=(0, None))
    assert tool.policy == "sdctable" and tool.k == 5 and tool.hidden == (0, None) and tool.rounding is None
    assert tool.tables["sex"] == one_way("all", "sex", SEX, [None, None, 12])
    # a count is hidden in every table that holds it
    assert tool.tables["sex_by_stage"].counts[cell("all", sex="Female")] is None
    assert tool.tables["sex_by_stage"].counts["all"] == 12
    release.check(tool)
    # the pattern is any collection of keys, each named once or more than once
    assert policies.from_pattern(truth, {*more}, policy="sdctable", k=5, hidden=(0, None)) == tool
    assert policies.from_pattern(truth, [*more, *more], policy="sdctable", k=5, hidden=(0, None)) == tool
    # with nothing to hide, every count is shown as it is
    assert policies.from_pattern(truth, [], policy="none", k=5, hidden=(1, 4)).tables == truth.tables
    # with rounding, the counts that are not hidden are rounded
    one_and_many = two_levels(1, 43)
    rounded = policies.from_pattern(
        one_and_many, [cell("all", v="a")], policy="round-independent", k=5, hidden=(1, 7), rounding=(5, 7)
    )
    assert rounded == policies.round_independent(one_and_many, 5)
    assert rounded.tables["v"] == one_way("all", "v", AB, [None, 45, 45])


def test_a_pattern_that_would_make_the_release_untrue_is_refused():
    truth = twelve()
    women = cell("all", sex="Female")
    # seven women are hidden, and a hidden count is said to be from 1 to 4
    with pytest.raises(ValueError) as refused:
        policies.from_pattern(truth, [women], policy="primary", k=5, hidden=(1, 4))
    assert women in str(refused.value) and "7" not in str(refused.value)  # the count is named, not shown
    # a zero is hidden, and a hidden count is said to be at least 1
    with pytest.raises(ValueError):
        policies.from_pattern(
            two_levels(0, 12), [cell("all", v="a")], policy="audited-suppression", k=5, hidden=(1, None)
        )
    assert policies.from_pattern(
        two_levels(0, 12), [cell("all", v="a")], policy="sdctable", k=5, hidden=(0, None)
    ).tables["v"] == one_way("all", "v", AB, [None, 12, 12])
    # under rounding a count of 3 is left to be shown, and no rounded value may stand for it
    with pytest.raises(ValueError) as refused:
        policies.from_pattern(
            two_levels(3, 40), [], policy="round-independent", k=5, hidden=(1, 7), rounding=(5, 7)
        )
    assert cell("all", v="a") in str(refused.value) and "3" not in str(refused.value)
    # a key that is not a count of the truth
    with pytest.raises(KeyError):
        policies.from_pattern(truth, [cell("all", sex="Other")], policy="primary", k=5, hidden=(1, 4))
    # settings that the release format does not take
    for settings in (
        {"policy": "primary", "k": 2, "hidden": (1, 1)},
        {"policy": "primary", "k": 5, "hidden": (4, 1)},
        {"policy": "", "k": 5, "hidden": (1, 4)},
        {"policy": "round-independent", "k": 5, "hidden": (1, 7), "rounding": (1, 7)},
    ):
        with pytest.raises(ValueError):
            policies.from_pattern(truth, [], **settings)


# ----------------------------------------------------------------------------- true releases
def test_every_release_is_true_for_its_truth():
    made = []
    for truth, size in ((twelve(), 12), (nested(), 12), (two_levels(1, 43), 44), (two_levels(0, 12), 12)):
        for k in (5, 11):
            for shown in (policies.primary(truth, k), policies.round_independent(truth, k)):
                release.check(shown)
                assert true_for(shown, truth) and true_for(shown, truth, size), (shown.policy, k)
                made.append((shown, truth, size, k))
    # a release that says of the twelve patients that they are from 1 to 4 would not be true
    hidden_total = {"sex": one_way("all", "sex", SEX, [7, 5, None])}
    assert not true_for(dataclasses.replace(policies.primary(twelve(), 5), tables=hidden_total), twelve())
    # and the reader of a release never rules its truth out
    pytest.importorskip("scipy.optimize", reason="the audit solves integer programs with SciPy")
    for shown, truth, size, k in made:
        report = release.audit(shown, cohort_size=size)
        assert report.result.consistent is True, (shown.policy, k)
        for key, value in truth.counts.items():
            audit.outcome(report.result[key], value, k)  # an error if the reader rules the true value out


def test_primary_does_not_pass_the_audit_of_twelve_patients():
    pytest.importorskip("scipy.optimize", reason="the audit solves integer programs with SciPy")
    report = release.audit(policies.primary(twelve(), 5), cohort_size=12)
    # the total of a stage is hidden with the two cells under it, each at least 1: the total is not 1
    for stage in STAGE:
        assert report.result[cell("all", stage=stage)].sensitive == {2, 3, 4}
    assert report.passes is False


# ----------------------------------------------------------------------------- files
def test_levels_with_a_comma_or_a_quotation_mark_are_written_and_read_back(tmp_path):
    timing = ["yes, timing unknown"] * 3 + ['the "first" line'] * 8 + ["none"] * 9
    table = pd.DataFrame(
        {
            "record_id": [f"P{number:02d}" for number in range(20)],
            "timing": timing,
            "sex": ["Female", "Male"] * 10,
        }
    )
    truth = model.tabulate(
        table,
        {
            "timing": release.Table("all", "timing"),
            "timing_by_sex": release.Table("all", "timing", "sex"),
            "sex_by_timing": release.Table("all", "sex", "timing"),
        },
        cohort="TEST v1",
    )
    levels = ("none", 'the "first" line', "yes, timing unknown")
    assert truth.populations["all"].variables["timing"] == levels
    plain, rounded = policies.primary(truth, 5), policies.round_independent(truth, 5)
    assert plain.tables["timing"] == one_way("all", "timing", levels, [9, 8, None, 20])
    assert rounded.tables["timing"] == one_way("all", "timing", levels, [10, 10, None, 20])
    for shown in (plain, rounded):
        folder = tmp_path / shown.policy
        release.write(shown, folder)
        assert release.read(folder) == shown
        lines = (folder / "tables" / "timing.csv").read_text(encoding="utf-8").splitlines()
        assert lines[0] == "timing,count" and lines[1].startswith("none,")
        assert lines[2].startswith('"the ""first"" line",') and lines[3].startswith('"yes, timing unknown",')
        across = (folder / "tables" / "sex_by_timing.csv").read_text(encoding="utf-8").splitlines()
        assert across[0] == 'sex,none,"the ""first"" line","yes, timing unknown",total'
    # a file of statistics is written and read back, and a line that rests on a hidden count is withheld
    rests = {"none": (cell("all", timing="none"),), "unknown": (cell("all", timing="yes, timing unknown"),)}
    age = release.Statistics("Age", ("median, in years",), rests, {"none": ("61.2",), "unknown": ("58.0",)})
    made = policies.primary(dataclasses.replace(truth, statistics={"age": age}), 5)
    release.write(made, tmp_path / "statistics")
    read = release.read(tmp_path / "statistics").statistics["age"]
    assert read.values == {"none": ("61.2",), "unknown": None}


@pytest.mark.parametrize("cohort", ["CRC", "Prostate"])
def test_the_policies_on_the_routine_tables_of_a_synthetic_cohort(cohort, tmp_path):
    data = harmonize.harmonize(synthetic.generate(cohort, n_patients=200, seed=3))
    table = aggregate.first_index_cancers(aggregate.analytic_table(data))
    truth = model.tabulate(table, model.routine(table), cohort=f"{cohort} synthetic")
    for k in (5, 11):
        shown = policies.primary(truth, k)
        for name, counted in truth.tables.items():
            for key, value in counted.counts.items():
                printed = shown.tables[name].counts[key]
                assert printed == (None if 1 <= value < k else value), (name, key)
        rounded = policies.round_independent(truth, k)
        base, limit = rounded.rounding
        for name, counted in truth.tables.items():
            for key, value in counted.counts.items():
                printed = rounded.tables[name].counts[key]
                assert (printed is None) == (1 <= value <= limit), (name, key)
                assert printed is None or (printed % base == 0 and abs(printed - value) <= base // 2)
        for made in (shown, rounded):
            assert true_for(made, truth, cohort_size=200), (made.policy, k)
            folder = tmp_path / f"{made.policy}-{k}"
            release.write(made, folder)
            assert release.read(folder) == made

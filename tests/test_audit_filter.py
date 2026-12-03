"""Filtered populations: how a release declares one, and what the reader makes of the declaration.

A filtered population is the patients of a cohort who have chosen levels of one or more variables. A release
declares it as a part of the cohort with a definition, ``where``. The reader then states each of its counts
as a sum of cells of the cohort and ties those cells to their margins, so that a table of all patients and a
table of some of them are held together through the counts that they share.

The releases and truths below are written by hand or drawn from a seeded generator. The drawn ones are
compared with a listing of every joint table of the variables in play, which the tests make on their own,
apart from the package. No real cohort is read, and the last test alone counts a synthetic one.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import random

import numpy as np
import pandas as pd
import pytest

from geniekit import aggregate, harmonize, synthetic
from geniekit.aggregate import audit, model, policies, release

from .test_audit_model import patients
from .test_audit_policies import cell, one_way, true_for, twelve, two_way

pytest.importorskip("scipy.optimize", reason="the audit solves integer programs with SciPy")

SEX = ("Female", "Male")
STAGE = ("I", "II", "III", "IV")
EARLY = ("I", "II")
SITE = ("A", "B", "C")


# ----------------------------------------------------------------------------- constructed releases
def everyone(**variables: tuple[str, ...]) -> release.Population:
    """The cohort, by default with sex and four stages."""
    return release.Population("All patients", variables or {"sex": SEX, "stage": STAGE})


def women(stage: tuple[str, ...] = STAGE) -> release.Population:
    """The patients whose sex is Female: a part of the cohort that says by what it is defined."""
    return release.Population("Women", {"stage": stage}, "all", {"sex": ("Female",)})


def make(tables: dict, populations: dict, **settings) -> release.Release:
    """A release of the test cohort; unless said otherwise further counts are hidden and k is 5."""
    settings = {
        "cohort": "TEST v1",
        "unit": "patient",
        "policy": "audited-suppression",
        "k": 5,
        "hidden": (1, None),
    } | settings
    return release.Release(populations=populations, tables=tables, **settings)


def by_sex_and_stage() -> release.Release:
    """Sex by stage of 720 patients. Four cells are hidden, around the 3 women at stage I."""
    table = two_way(
        "all",
        "sex",
        SEX,
        "stage",
        STAGE,
        [[None, None, 51, 280, 394], [None, None, 22, 280, 326], [9, 78, 73, 560, 720]],
    )
    return make({"sex_by_stage": table}, {"all": everyone()})


def stage_of_women(printed: list, part: release.Population | None = None) -> release.Release:
    """Stage among the 394 women, of whom 3, 60, 51 and 280 are at the four stages."""
    populations = {"all": everyone(), "women": women() if part is None else part}
    return make({"stage_women": one_way("women", "stage", STAGE, printed)}, populations)


def stage_truth() -> model.Truth:
    """The true table of stage among the 394 women."""
    return model.Truth(
        cohort="TEST v1",
        unit="patient",
        populations={"all": everyone(), "women": women()},
        tables={"stage_women": one_way("women", "stage", STAGE, [3, 60, 51, 280, 394])},
    )


def of(report: release.Audit, population: str) -> list[str]:
    """The judged counts of one population, without the differences."""
    return [count for count in report.result.findings if count.partition("|")[0] == population]


# ----------------------------------------------------------------------------- the declaration
def test_a_filtered_population_is_declared_in_the_log(tmp_path):
    shown = stage_of_women([None, 60, None, 280, 394])
    release.check(shown)
    assert shown.populations["women"].where == {"sex": ("Female",)}
    release.write(shown, tmp_path / "slice")
    log = json.loads((tmp_path / "slice" / "release.json").read_text(encoding="utf-8"))
    assert log["format"] == "geniekit-release/1"
    assert log["populations"]["women"] == {
        "label": "Women",
        "subset_of": "all",
        "where": {"sex": ["Female"]},
        "variables": {"stage": list(STAGE)},
    }
    assert "where" not in log["populations"]["all"]
    assert release.read(tmp_path / "slice") == shown
    # a release without a filtered population is written as before, without the field
    release.write(by_sex_and_stage(), tmp_path / "whole")
    assert "where" not in (tmp_path / "whole" / "release.json").read_text(encoding="utf-8")
    assert release.read(tmp_path / "whole") == by_sex_and_stage()
    # the levels may be given as a list, and they are kept in the order of the cohort
    listed = release.Population("Patients at sites A and B", {"sex": SEX}, "all", {"site": ["A", "B"]})
    assert listed.where == {"site": ("A", "B")} and release.Population("All patients").where == {}


def site_part(**changes) -> dict[str, release.Population]:
    """The cohort with sex, stage and site, and the patients at sites A and B, with something changed."""
    part = {"label": "Patients at sites A and B", "variables": {"stage": EARLY}, "subset_of": "all"}
    part["where"] = {"site": ("A", "B")}
    return {
        "all": everyone(sex=SEX, stage=EARLY, site=SITE),
        "some": release.Population(**(part | changes)),
    }


UNFIT = {
    "a variable that the cohort does not declare": site_part(where={"age": ("old",)}),
    "a level that the cohort does not list": site_part(where={"site": ("A", "D")}),
    "every level": site_part(where={"site": SITE}),
    "no level": site_part(where={"site": ()}),
    "levels in another order than the cohort lists them": site_part(where={"site": ("B", "A")}),
    "a level chosen twice": site_part(where={"site": ("A", "A")}),
    "levels that are one text": site_part(where={"site": "A"}),
    "a definition that is not a mapping": site_part(where=["site"]),
    "a filter variable that also classifies the population": site_part(
        variables={"stage": EARLY, "site": SITE}
    ),
    "a definition of the cohort itself": {
        "all": release.Population("All patients", {"sex": SEX, "site": SITE}, None, {"site": ("A",)}),
    },
    "a part of a part with a definition": site_part()
    | {"fewer": release.Population("Women at sites A and B", {"stage": EARLY}, "some", {"sex": ("Female",)})},
}


@pytest.mark.parametrize("what", UNFIT)
def test_a_definition_that_does_not_fit_the_cohort_is_refused(what):
    fits = make({"stage_some": one_way("some", "stage", EARLY, [27, 38, 65])}, site_part(), hidden=(1, 4))
    release.check(fits)
    populations = UNFIT[what]
    name = "some" if "some" in populations else "all"
    variable = "stage" if name == "some" else "sex"
    levels = populations[name].variables[variable]
    table = one_way(name, variable, levels, [27, 38, 65])
    with pytest.raises(release.FormatError):
        release.check(make({"table": table}, populations, hidden=(1, 4)))


@pytest.mark.parametrize(
    "where",
    [{}, ["sex"], {"sex": "Female"}, {"sex": []}, {"sex": ["Male", "Female"]}, None],
    ids=str,
)
def test_a_log_with_a_malformed_definition_is_refused(where, tmp_path):
    folder = tmp_path / "slice"
    release.write(stage_of_women([None, 60, None, 280, 394]), folder)
    path = folder / "release.json"
    log = json.loads(path.read_text(encoding="utf-8"))
    log["populations"]["women"]["where"] = where
    path.write_text(json.dumps(log), encoding="utf-8")
    with pytest.raises(release.FormatError):
        release.read(folder)
    with pytest.raises(release.FormatError):
        release.audit(folder)


def test_two_releases_must_define_a_population_alike():
    first, second = stage_of_women([None, 60, None, 280, 394]), stage_of_women([3, 60, 51, 280, 394])
    assert release.audit(first, second, k=5).releases == 2  # one definition, stated twice
    men = dataclasses.replace(women(), where={"sex": ("Male",)})
    undefined = release.Population("Women", {"stage": STAGE}, "all")
    for other in (men, undefined):
        differently = stage_of_women([3, 60, 51, 280, 394], other)
        release.check(differently)  # a release in its own right
        with pytest.raises(release.FormatError, match="declared differently"):
            release.audit(first, differently)


# ----------------------------------------------------------------------------- what the reader makes of it
def test_the_counts_of_a_slice_are_cells_of_the_cohort():
    held = release.reader(stage_of_women([3, 60, 51, 280, 394]), cohort_size=720)
    # the population and its table, the difference to the cohort, then the cells of the cohort that the
    # definition brings in: sex, stage, and sex by stage, with the size of the cohort
    cohort_counts = [count for count in held.keys if count.partition("|")[0] == "all"]
    assert len(cohort_counts) == (2 + 1) * (4 + 1) and len(held.keys) == 5 + 1 + 15
    assert held.bounds("all") == (720, 720) and held.bounds("women") == (394, 394)
    assert held.bounds(cell("all", sex="Female", stage="II")) == (0, None)  # stated by no table
    report = release.audit(stage_of_women([3, 60, 51, 280, 394]), cohort_size=720, values="all", k=5)
    assert report.result[cell("all", sex="Female", stage="II")].feasible == {60}
    assert report.result[cell("all", sex="Female")].feasible == {394}
    assert report.result[cell("all", sex="Male")].feasible == {326} == report.result["all-women"].feasible
    assert report.result[cell("all", sex="Male", stage="II")].feasible == set(range(327))
    assert report.result[cell("all", stage="II")].feasible == set(range(60, 387))
    # the 3 women at stage I are shown, so the release fails on them, under both of their names. It also
    # fails on all patients at stage I: they are at least 3, which rules out 1 and 2 and leaves 3 and 4
    assert report.result[cell("all", stage="I")].feasible == set(range(3, 330))
    assert set(report.result.failing) == {
        cell("women", stage="I"),
        cell("all", sex="Female", stage="I"),
        cell("all", stage="I"),
    }


def test_a_slice_shows_what_a_table_of_all_patients_hid():
    first, second = by_sex_and_stage(), stage_of_women([None, 60, None, 280, 394])
    # each release passes on its own: the 3 women at stage I are hidden beside another count of their line
    assert release.audit(first, cohort_size=720).passes is True
    assert release.audit(second, cohort_size=720).passes is True
    # held together they do not. The first tells that stages I and II hold 63 women, the second shows 60.
    together = release.audit(first, second, cohort_size=720)
    small = together.result[cell("all", sex="Female", stage="I")]
    assert small.sensitive == {3} and small.zero is False and small.above is False
    assert audit.outcome(small, true=3, k=5) == "exact"
    assert together.result[cell("women", stage="I")].sensitive == {3}
    assert set(together.result.failing) == {cell("all", sex="Female", stage="I"), cell("women", stage="I")}
    assert together.passes is False and together.releases == 2
    again = release.audit(second, first, cohort_size=720)
    assert set(again.result.failing) == set(together.result.failing)
    assert set(again.result.findings) == set(together.result.findings)
    # without the definition the same two tables pass: nothing says that the women of the second are the
    # women of the first, and the differences to the cohort do not give the count away
    undefined = stage_of_women(
        [None, 60, None, 280, 394], release.Population("Women", {"stage": STAGE}, "all")
    )
    assert release.audit(first, undefined, cohort_size=720).passes is True


def test_a_complement_is_held_with_the_table_of_all_patients():
    # stage of 70 patients, and of the 65 of them who are outside site C
    whole = {"all": everyone(stage=EARLY)}
    rest = release.Population("Patients outside site C", {"stage": EARLY}, "all", {"site": ("A", "B")})
    parts = {"all": everyone(stage=EARLY, site=SITE), "rest": rest}
    first = make(
        {"stage": one_way("all", "stage", EARLY, [30, 40, 70])}, whole, policy="primary", hidden=(1, 4)
    )
    second = make(
        {"stage_rest": one_way("rest", "stage", EARLY, [27, 38, 65])}, parts, policy="primary", hidden=(1, 4)
    )
    assert release.audit(first, cohort_size=70).passes is True
    alone = release.audit(second, cohort_size=70, values="all", k=5)
    # the 5 patients at site C follow from the second release and the size of the cohort, their stages not
    assert alone.passes is True and alone.result[cell("all", site="C")].feasible == {5}
    assert alone.result[cell("all", site="C", stage="I")].feasible == {0, 1, 2, 3, 4, 5}
    assert alone.result[cell("all", site="A", stage="I")].feasible == set(range(28))
    together = release.audit(first, second, cohort_size=70)
    # the level that is left out is the difference of the two tables, and the reader holds it as both
    for stage, count in (("I", 3), ("II", 2)):
        assert together.result[cell("all", site="C", stage=stage)].sensitive == {count}
        assert together.result[f"all-rest|stage={stage}"].sensitive == {count}
    assert set(together.result.failing) == {
        cell("all", site="C", stage="I"),
        cell("all", site="C", stage="II"),
        "all-rest|stage=I",
        "all-rest|stage=II",
    }
    # a table of all patients by site and stage that does not add up to the second release cannot be true
    by_site = two_way(
        "all", "site", SITE, "stage", EARLY, [[10, 20, 30], [15, 18, 33], [5, 2, 7], [30, 40, 70]]
    )
    crossed = make({"site_by_stage": by_site}, parts, policy="primary", hidden=(1, 4))
    report = release.audit(crossed, second, cohort_size=70)
    assert report.result.consistent is False and report.passes is False  # 10 and 15 are not 27


def test_several_filters_take_one_cell_for_each_combination():
    # stage among the women at sites A and B, 32 of 100 patients
    some = release.Population(
        "Women at sites A and B", {"stage": EARLY}, "all", {"sex": ("Female",), "site": ("A", "B")}
    )
    populations = {"all": everyone(sex=SEX, site=SITE, stage=EARLY), "some": some}
    shown = make(
        {"stage_some": one_way("some", "stage", EARLY, [12, 20, 32])},
        populations,
        policy="primary",
        hidden=(1, 4),
    )
    report = release.audit(shown, cohort_size=100, values="all", k=5)
    # the cells of the cohort over stage, sex and site, with every margin and the size of the cohort
    assert len(of(report, "all")) == (2 + 1) * (2 + 1) * (3 + 1)
    assert len(report.result.findings) == 3 + 1 + 36  # with the population, its two cells and its difference
    result = report.result
    # 12 women at stage I are at site A or at site B, and nothing says how many at each
    assert result[cell("all", sex="Female", site="A", stage="I")].feasible == set(range(13))
    assert result[cell("all", sex="Female", site="B", stage="I")].feasible == set(range(13))
    assert result[cell("all", sex="Female", site="A")].feasible == set(range(33))
    assert result[cell("all", sex="Female", stage="I")].feasible == set(range(12, 81))
    assert result[cell("all", sex="Male", site="C", stage="II")].feasible == set(range(69))
    assert result["all-some"].feasible == {68} and report.passes is True
    # with the women at site A shown as well, those at site B follow
    women_at_a = release.Population(
        "Women at site A", {"stage": EARLY}, "all", {"sex": ("Female",), "site": ("A",)}
    )
    both = make(
        {
            "stage_some": one_way("some", "stage", EARLY, [12, 20, 32]),
            "stage_a": one_way("a", "stage", EARLY, [9, 14, 23]),
        },
        {**populations, "a": women_at_a},
        policy="primary",
        hidden=(1, 4),
    )
    report = release.audit(both, cohort_size=100)
    assert report.result[cell("all", sex="Female", site="B", stage="I")].sensitive == {3}
    assert cell("all", sex="Female", site="B", stage="I") in report.result.failing


def test_a_count_that_no_table_states_is_judged():
    # stage among the 17 women of 20 patients: the size of the slice gives the 3 men away
    populations = {"all": everyone(sex=SEX), "women": women(EARLY)}
    truth = model.Truth(
        "TEST v1", "patient", populations, {"stage_women": one_way("women", "stage", EARLY, [5, 12, 17])}
    )
    plain = policies.primary(truth, 5)
    assert plain.tables == truth.tables and plain.populations == truth.populations
    report = release.audit(plain, cohort_size=20)
    assert report.result[cell("all", sex="Male")].sensitive == {3}
    assert report.result[cell("all", sex="Male", stage="I")].sensitive == {1, 2, 3}
    assert set(report.result.failing) == {
        "all-women",
        cell("all", sex="Male"),
        cell("all", sex="Male", stage="I"),
        cell("all", sex="Male", stage="II"),
    }
    # without the published size of the cohort nothing is known about the men
    assert release.audit(plain).passes is True


# ----------------------------------------------------------------------------- against a listing
LEVELS = {"a": ("a1", "a2"), "b": ("b1", "b2"), "f": ("f1", "f2", "f3")}
STATED = ("small only", "at least one", "any")
# the most patients for each number of cells of the joint table, which keeps the listing short
MOST = {4: 30, 6: 20, 8: 12, 12: 8}


def stated(truth: model.Truth, how: str, k: int, rng: random.Random) -> release.Release:
    """A release of a truth under one of three rules for a hidden count, with further counts hidden."""
    counts = truth.counts
    small = {count for count, value in counts.items() if 1 <= value < k}
    if how == "small only":
        return policies.primary(truth, k)
    lower = 1 if how == "at least one" else 0
    further = {count for count, value in counts.items() if value >= lower and rng.random() < 0.4}
    return policies.from_pattern(truth, small | further, policy="drawn", k=k, hidden=(lower, None))


def drawn(rng: random.Random) -> tuple[list[release.Release], int, int, dict]:
    """Tables of all patients and a table of a filtered population, both of one drawn table of patients.

    The patients are classified by ``a`` and by the filter variable ``f``, and in half of the draws by ``b``
    as well. The levels are drawn with uneven weights, so that small counts and empty cells occur.
    """
    k = rng.choice((3, 5))
    crossed = rng.random() < 0.5
    levels = {"a": LEVELS["a"], "f": LEVELS["f"][: rng.choice((2, 3))]}
    if crossed:
        levels["b"] = LEVELS["b"]
    cells = 1
    for listed in levels.values():
        cells *= len(listed)
    size = rng.randint(MOST[cells] // 2, MOST[cells])
    weights = {name: [rng.choice((1, 2, 6)) for _ in listed] for name, listed in levels.items()}
    rows = [
        {name: rng.choices(listed, weights[name])[0] for name, listed in levels.items()} for _ in range(size)
    ]
    for row, level in zip(rows, levels["f"], strict=False):
        row["f"] = level  # every level of the filter variable has a patient
    frame = pd.DataFrame(rows)
    frame.insert(0, "record_id", [f"P{number}" for number in range(size)])
    possible = {
        "a": release.Table("all", "a"),
        "f": release.Table("all", "f"),
        "a_by_f": release.Table("all", "a", "f"),
    }
    if crossed:
        possible |= {"b": release.Table("all", "b"), "a_by_b": release.Table("all", "a", "b")}
    names = [name for name in possible if rng.random() < 0.5] or ["a"]
    whole = model.tabulate(frame, {name: possible[name] for name in names}, cohort="DRAWN")
    kind = "complement" if len(levels["f"]) == 3 and rng.random() < 0.5 else "slice"
    left = rng.choice(levels["f"])
    chosen = [level for level in levels["f"] if (level != left) == (kind == "complement")]
    layout = release.Table("part", "a", "b" if crossed and rng.random() < 0.5 else None)
    part = model.tabulate(
        frame, {"part": layout}, cohort="DRAWN", filtered={"part": ("Some patients", {"f": chosen})}
    )
    releases = [stated(whole, rng.choice(STATED), k, rng), stated(part, rng.choice(STATED), k, rng)]
    return releases, size, k, {"kind": kind, "two_way": layout.columns is not None}


def listing(releases: list[release.Release], size: int, counts: list[str]) -> dict[str, set[int]]:
    """The values that each count takes over every joint table that agrees with the releases.

    Nothing here comes from the reader of the package. The joint tables are all the ways to place ``size``
    patients in the cells of the variables that the releases declare. A count is read off a joint table by
    its key: the patients who have its levels and, for a filtered population, a chosen level of every
    filter variable. A difference is the count of the cohort less that of the part.
    """
    levels: dict[str, tuple[str, ...]] = {}
    where: dict[str, dict[str, tuple[str, ...]]] = {}
    for made in releases:
        for name, population in made.populations.items():
            if population.subset_of is None:
                levels.update(population.variables)
            where.setdefault(name, dict(population.where))
        for population in made.populations.values():
            for variable, listed in population.variables.items():
                levels.setdefault(variable, listed)
    names = list(levels)
    cells = list(itertools.product(*levels.values()))

    def holds(count: str) -> np.ndarray:
        """One weight per cell: 1 where the patients of the cell are counted, -1 where they are taken off."""
        head, _, rest = count.partition("|")
        terms = dict(term.split("=", 1) for term in rest.split("&")) if rest else {}
        if "-" in head:
            whole, part = head.split("-")
            tail = "|" + rest if rest else ""
            return holds(whole + tail) - holds(part + tail)
        wanted = {**{name: (level,) for name, level in terms.items()}, **where[head]}
        return np.array(
            [all(cell[names.index(name)] in ok for name, ok in wanted.items()) for cell in cells], dtype=int
        )

    bars = itertools.combinations(range(size + len(cells) - 1), len(cells) - 1)
    edges = np.array([(-1, *chosen, size + len(cells) - 1) for chosen in bars])
    joint = np.diff(edges, axis=1) - 1  # every way to place the patients in the cells
    agrees = np.ones(len(joint), dtype=bool)
    for made in releases:
        low, high = made.hidden
        for table in made.tables.values():
            for count, printed in table.counts.items():
                values = joint @ holds(count)
                if printed is not None:
                    agrees &= values == printed
                else:
                    agrees &= values >= low
                    if high is not None:
                        agrees &= values <= high
    return {count: set((joint[agrees] @ holds(count)).tolist()) for count in counts}


DRAWN = range(60)


@pytest.mark.parametrize("seed", DRAWN)
def test_the_reader_agrees_with_a_listing_of_every_joint_table(seed):
    releases, size, k, _ = drawn(random.Random(seed))
    complete = release.audit(*releases, k=k, cohort_size=size, values="all")
    brief = release.audit(*releases, k=k, cohort_size=size)
    listed = listing(releases, size, list(complete.result.findings))
    assert all(listed.values())  # the table of patients that was drawn is one of the joint tables
    small = set(range(1, k))
    for report in (complete, brief):
        result = report.result
        assert result.consistent is True and result.unsettled == 0 and result.rejected == 0
        assert set(result.findings) == set(listed)
        for count, values in listed.items():
            finding = result[count]
            assert finding.sensitive == values & small, count
            assert finding.zero is (0 in values) and finding.above is any(v >= k for v in values), count
            assert finding.passes is (values & small in (set(), small)), count
        assert report.passes is all(values & small in (set(), small) for values in listed.values())
    for count, values in listed.items():
        assert complete.result[count].feasible == values, count


def test_the_drawn_releases_cover_what_they_are_meant_to():
    """The comparison above is only worth its name if the draws are varied."""
    seen = {"slice": 0, "complement": 0, "one-way": 0, "two-way": 0, "passes": 0, "fails": 0, "pair only": 0}
    brought = 0
    for seed in DRAWN:
        releases, size, k, drawing = drawn(random.Random(seed))
        together = release.audit(*releases, k=k, cohort_size=size)
        apart = [release.audit(made, k=k, cohort_size=size).passes for made in releases]
        seen[drawing["kind"]] += 1
        seen["two-way" if drawing["two_way"] else "one-way"] += 1
        seen["passes" if together.passes else "fails"] += 1
        seen["pair only"] += all(apart) and together.passes is False
        stated_counts = {
            count for made in releases for table in made.tables.values() for count in table.counts
        }
        brought += any(count not in stated_counts for count in of(together, "all"))
    assert all(count >= 3 for count in seen.values()), seen
    assert brought >= 30  # at least half of the pairs bring in a cell of the cohort that no table states


# ----------------------------------------------------------------------------- policies
def test_a_slice_is_made_so_that_it_passes_with_the_table_that_stands():
    first, truth = by_sex_and_stage(), stage_truth()
    # on its own the policy hides the 3 women at stage I and, beside them, the count with the fewest patients
    alone, report = policies.audited_suppression(truth, 5, cohort_size=720)
    assert alone.tables["stage_women"] == one_way("women", "stage", STAGE, [None, 60, None, 280, 394])
    assert report.passes is True and alone.populations == truth.populations
    assert release.audit(first, alone, cohort_size=720).passes is False
    # with the first release standing it also hides the 60 that the first hid, and the pair passes
    second, report = policies.audited_suppression(truth, 5, cohort_size=720, standing=[first])
    assert second.tables["stage_women"] == one_way("women", "stage", STAGE, [None, None, None, 280, 394])
    assert report.passes is True and report.releases == 2
    assert report.result[cell("all", sex="Female", stage="I")].sensitive == {1, 2, 3, 4}
    assert audit.outcome(report.result[cell("women", stage="I")], 3, 5) == "protected"
    assert release.audit(first, second, cohort_size=720).passes is True
    assert first == by_sex_and_stage()  # the standing release is left as it is
    assert true_for(second, truth, 720)
    # audited rounding redacts until the pair passes as well
    rounded, report = policies.audited_rounding(truth, 5, cohort_size=720, zeros="hideable", standing=[first])
    assert report.passes is True and report.releases == 2 and rounded.margins == release.SUMMED
    assert rounded.tables["stage_women"].counts[cell("women", stage="I")] is None


def test_a_count_that_no_table_states_is_protected():
    # stage among the 17 women of 20 patients, as above: the policy hides the size of the slice and a cell
    populations = {"all": everyone(sex=SEX), "women": women(EARLY)}
    truth = model.Truth(
        "TEST v1", "patient", populations, {"stage_women": one_way("women", "stage", EARLY, [5, 12, 17])}
    )
    for zeros, lower in (("shown", 1), ("hideable", 0)):
        shown, report = policies.audited_suppression(truth, 5, cohort_size=20, zeros=zeros)
        assert shown.tables["stage_women"] == one_way("women", "stage", EARLY, [None, 12, None]), zeros
        assert report.passes is True and shown.hidden == (lower, None), zeros
        assert report.result[cell("all", sex="Male")].sensitive == {1, 2, 3, 4}, zeros
        assert true_for(shown, truth, 20), zeros


# ----------------------------------------------------------------------------- counting
def test_a_filtered_population_is_counted_from_the_table_of_patients():
    layouts = {
        "sex": release.Table("all", "sex"),
        "stage_women": release.Table("women", "stage"),
        "stage_by_sex_ab": release.Table("ab", "stage", "sex"),
    }
    filtered = {
        "women": ("Women", {"sex": "Female"}),  # one level may be given as a text
        "ab": ("Patients at sites A and B", {"site": ["B", "A"]}),
    }
    truth = model.tabulate(patients(), layouts, cohort="TEST v1", filtered=filtered)
    with_missing = ("I", "II", "IV", "Missing")
    assert truth.populations == {
        "all": release.Population("All patients", {"sex": SEX, "site": SITE}),
        "women": release.Population("Women", {"stage": with_missing}, "all", {"sex": ("Female",)}),
        "ab": release.Population(
            "Patients at sites A and B", {"stage": with_missing, "sex": SEX}, "all", {"site": ("A", "B")}
        ),
    }
    assert truth.tables["stage_women"] == one_way("women", "stage", with_missing, [2, 1, 3, 1, 7])
    assert truth.tables["stage_by_sex_ab"] == two_way(
        "ab", "stage", with_missing, "sex", SEX, [[2, 1, 3], [1, 2, 3], [2, 0, 2], [1, 1, 2], [6, 4, 10]]
    )
    model.check(truth)
    # the same patients as a part given by its members count the same, and say nothing of the definition
    members = patients()["sex"] == "Female"
    by_members = model.tabulate(
        patients(),
        {"stage_women": layouts["stage_women"]},
        cohort="TEST v1",
        parts={"women": ("Women", members)},
    )
    assert by_members.tables["stage_women"] == truth.tables["stage_women"]
    assert by_members.populations["women"].where == {}
    # two filters: the women at sites A and B
    both = model.tabulate(
        patients(),
        {"stage": release.Table("some", "stage")},
        cohort="TEST v1",
        filtered={"some": ("Women at sites A and B", {"site": ("A", "B"), "sex": ("Female",)})},
    )
    assert both.tables["stage"] == one_way("some", "stage", with_missing, [2, 1, 2, 1, 6])
    assert both.populations["some"].where == {"site": ("A", "B"), "sex": ("Female",)}
    assert both.populations["all"].variables == {"site": SITE, "sex": SEX}


def test_a_filtered_population_that_cannot_be_counted_is_refused():
    layouts = {"stage": release.Table("some", "stage")}

    def count(definition, tables=layouts, **more):
        return model.tabulate(
            patients(), tables, cohort="TEST v1", filtered={"some": ("Some patients", definition)}, **more
        )

    assert count({"site": ["A"]}).tables["stage"].counts["some"] == 5
    with pytest.raises(KeyError):
        count({"age": ["old"]})  # not a column of the table of patients
    for definition in (
        {"site": ["D"]},  # not a level of the variable
        {"site": ["A", "A"]},  # a level chosen twice
        {"site": ["A", "B", "C"]},  # every level
        {"site": []},  # no level
        {"site": [1]},  # a level is a text
        {},  # no variable
    ):
        with pytest.raises(ValueError):
            count(definition)
    with pytest.raises(ValueError, match="cannot classify"):
        count({"site": ["A"]}, {"site": release.Table("some", "site")})
    with pytest.raises(ValueError, match="cannot classify"):
        count({"site": ["A"]}, {"stage_by_site": release.Table("some", "stage", "site")})
    with pytest.raises(ValueError, match="declared twice"):
        count({"site": ["A"]}, parts={"some": ("Women", patients()["sex"] == "Female")})
    for spec in (
        "Some patients",
        ("Some patients",),
        ("Some patients", ["site"]),
        ("Some patients", {}, "all"),
    ):
        with pytest.raises(ValueError):
            model.tabulate(patients(), layouts, cohort="TEST v1", filtered={"some": spec})


def test_a_truth_whose_filtered_counts_do_not_fit_the_cohort_is_refused():
    whole = twelve()  # sex, and sex by stage, of twelve patients
    stages = whole.populations["all"].variables["stage"]
    populations = {**whole.populations, "women": women(stages)}

    def with_slice(printed: list) -> model.Truth:
        tables = {**whole.tables, "stage_women": one_way("women", "stage", stages, printed)}
        return dataclasses.replace(whole, populations=populations, tables=tables)

    model.check(with_slice([2, 1, 3, 1, 7]))
    with pytest.raises(ValueError, match="not the sum of the cells"):
        model.check(with_slice([2, 1, 2, 2, 7]))  # the women at two stages are not those of the cohort
    with pytest.raises(ValueError, match="not the sum of the cells"):
        model.check(with_slice([2, 1, 2, 1, 6]))  # nor is their number
    # where the truth does not hold the cells of the cohort, there is nothing to compare with
    alone = dataclasses.replace(
        whole,
        populations=populations,
        tables={"stage_women": one_way("women", "stage", stages, [2, 1, 2, 1, 6])},
    )
    model.check(alone)


# ----------------------------------------------------------------------------- a synthetic cohort
def test_a_table_of_a_part_of_a_synthetic_cohort_is_held_with_the_tables_of_all(tmp_path):
    data = harmonize.harmonize(synthetic.generate("CRC", n_patients=200, seed=3))
    table = aggregate.first_index_cancers(aggregate.analytic_table(data))
    size = len(table)
    whole = model.tabulate(
        table,
        {
            "stage_dx": release.Table("all", "stage_dx"),
            "sex_by_stage_dx": release.Table("all", "sex", "stage_dx"),
        },
        cohort="CRC synthetic",
    )
    sites, _ = model.classify(table["institution"])
    smallest = model.smallest(table["institution"])
    part = model.tabulate(
        table,
        {"stage_dx_rest": release.Table("rest", "stage_dx")},
        cohort="CRC synthetic",
        filtered={
            "rest": (
                "Patients outside the smallest institution",
                {"institution": [s for s in sites if s != smallest]},
            )
        },
    )
    assert part.populations["rest"].where == {"institution": tuple(s for s in sites if s != smallest)}
    first, report = policies.audited_suppression(whole, 5, cohort_size=size, zeros="hideable")
    assert report.passes is True
    second, report = policies.audited_suppression(
        part, 5, cohort_size=size, zeros="hideable", standing=[first]
    )
    assert report.passes is True and report.releases == 2
    assert true_for(first, whole, size) and true_for(second, part, size)
    # the reader rules out no true count, of a table or of the cells of the cohort that were brought in
    levels = {name: model.classify(table[name])[1] for name in ("stage_dx", "sex", "institution")}
    outside = [level != smallest for level in levels["institution"]]
    for count, finding in report.result.findings.items():
        head, _, rest = count.partition("|")
        terms = dict(term.split("=", 1) for term in rest.split("&")) if rest else {}
        inside = [all(levels[name][row] == level for name, level in terms.items()) for row in range(size)]
        in_all, in_rest = sum(inside), sum(a and b for a, b in zip(inside, outside, strict=True))
        true = {"all": in_all, "rest": in_rest, "all-rest": in_all - in_rest}[head]
        audit.outcome(finding, true, 5)  # an error if the reader rules the true value out
    for name, made in (("first", first), ("second", second)):
        release.write(made, tmp_path / name)
        assert release.read(tmp_path / name) == made
    from_disk = release.audit(tmp_path / "first", tmp_path / "second", cohort_size=size)
    assert dict(from_disk.result.findings) == dict(report.result.findings)

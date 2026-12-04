"""The table of a request: one or two row variables, of the cohort or of a filtered population.

A request names the variables of its table and its filters among the row variables of the routine rule, and
its caller always gives it a limit: the largest number of cells of the cohort that it may bring in. The
filtered population of a request is named from its definition alone, so that two requests with the same
filters declare the same population.

The tests count by hand what the constructed tables hold, compare the table of a request with what
:func:`geniekit.aggregate.model.tabulate` counts for the same layout, and let requests go through a ledger
with both audited policies. No real cohort is read, and the last two tests count synthetic ones.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np
import pandas as pd
import pytest

from geniekit import aggregate, harmonize, synthetic
from geniekit.aggregate import ledger, model, policies, release
from geniekit.releases import COHORTS

from .test_audit_ledger import files, new, whole
from .test_audit_model import ROWS, analytic, patients
from .test_audit_policies import one_way, true_for, two_way

pytest.importorskip("scipy.optimize", reason="the audit solves integer programs with SciPy")

SEX = ("Female", "Male")
SITE = ("A", "B", "C")
RECORDED = ("I", "II", "IV", "Missing")  # the stages of the twelve patients, two of whom have none
STAGE = ("I", "II", "III", "IV")  # the stages of the 720 patients

# the women of a cohort as the filtered population of a request: the prefix, and the first 12 digits of the
# SHA-256 of their definition
WOMEN = "filtered_8c7c2a0a6c26"


def named(text: str) -> str:
    """The name of a filtered population, from its definition written as one text."""
    return "filtered_" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def many() -> pd.DataFrame:
    """The 720 patients of the ledger tests, one row each: sex by stage as in ``whole``, and a site."""
    numbers = {"Female": (3, 60, 51, 280), "Male": (6, 18, 22, 280)}
    rows = [
        (sex, stage)
        for sex, line in numbers.items()
        for stage, number in zip(STAGE, line, strict=True)
        for _ in range(number)
    ]
    return pd.DataFrame(
        {
            "record_id": [f"P{number:03d}" for number in range(len(rows))],
            "sex": [sex for sex, _ in rows],
            "stage": [stage for _, stage in rows],
            "site": [SITE[number % 3] for number in range(len(rows))],
        }
    )


# ----------------------------------------------------------------------------- the table
def test_the_table_of_a_request_is_counted_from_the_table_of_patients():
    by_stage = model.request(patients(), "sex", "stage", limit=8, cohort="TEST v1")
    assert by_stage.cohort == "TEST v1" and by_stage.unit == "patient"
    assert by_stage.populations == {
        "all": release.Population("All patients", {"sex": SEX, "stage": RECORDED})
    }
    lines = [[2, 1, 3, 1, 7], [1, 2, 1, 1, 5], [3, 3, 4, 2, 12]]
    assert by_stage.tables == {"sex_by_stage": two_way("all", "sex", SEX, "stage", RECORDED, lines)}
    # one variable gives a one-way table, which is named after it
    by_site = model.request(patients(), "site", limit=3, cohort="TEST v1")
    assert by_site.tables == {"site": one_way("all", "site", SITE, [5, 5, 2, 12])}
    # the first variable is the rows and the second the columns, as the caller names them
    turned = model.request(patients(), "stage", "sex", limit=8, cohort="TEST v1")
    assert list(turned.tables) == ["stage_by_sex"] and turned.tables["stage_by_sex"].rows == "stage"
    assert turned.counts == by_stage.counts
    # it is what tabulate counts for the same layout, with the same words for the cohort
    layout = {"sex_by_stage": release.Table("everyone", "sex", "stage")}
    words = {"cohort": "TEST v2", "population": "everyone", "label": "Everyone", "unit": "person"}
    asked = model.request(patients(), "sex", "stage", limit=8, **words)
    assert asked == model.tabulate(patients(), layout, **words)
    numbered = patients().rename(columns={"record_id": "number"})
    asked = model.request(numbered, "site", limit=3, cohort="TEST v1", identifier="number")
    assert asked == by_site


def test_a_request_names_row_variables_of_the_routine_rule():
    table = analytic()
    routine = model.routine(table)
    every = model.tabulate(table, routine, cohort="TEST v1")
    # every routine table can be asked for, and it gets the name and the counts that the routine rule gives
    for name, layout in routine.items():
        asked = model.request(table, layout.rows, layout.columns, limit=200, cohort="TEST v1")
        assert asked.tables == {name: every.tables[name]}
    # any two row variables can be crossed, also where the routine rule makes no table of them
    assert "twelve_by_twelve_or_none" not in routine
    crossed = model.request(table, "twelve", "twelve_or_none", limit=200, cohort="TEST v1")
    assert list(crossed.tables) == ["twelve_by_twelve_or_none"] and crossed.counts["all"] == 26
    # a column that is no row variable cannot be named: not for the table and not for a filter
    for column in ("age_dx_years", "thirteen", "mets_bone", "nothing", "blank", *model.LEFT_OUT):
        assert column in table.columns and column not in ROWS
        for terms in (
            {"rows": column},
            {"rows": "sex", "columns": column},
            {"rows": "sex", "filters": {column: ["v01"]}},
        ):
            with pytest.raises(ValueError, match="not a row variable"):
                model.request(table, limit=200, cohort="TEST v1", **terms)
    # the rule takes the same words as it does for the routine tables
    assert model.request(table, "thirteen", limit=200, cohort="TEST v1", most=13).counts["all"] == 26
    assert model.request(table, "ca_seq", limit=200, cohort="TEST v1", without=()).counts["all"] == 26
    with pytest.raises(ValueError, match="not a row variable"):
        model.request(table, "twelve", limit=200, cohort="TEST v1", most=11)
    # it refuses the table that the routine rule refuses, and the name of a table is in lower case
    with pytest.raises(ValueError, match="6 mo"):
        model.request(table.rename(columns={"twelve": "6 mo"}), "sex", limit=200, cohort="TEST v1")
    renamed = table.rename(columns={"twelve": "KRASsy"})
    asked = model.request(renamed, "KRASsy", "sex", limit=200, cohort="TEST v1")
    assert list(asked.tables) == ["krassy_by_sex"]


# ----------------------------------------------------------------------------- the limit
def test_a_request_is_refused_for_size_before_anything_is_counted(monkeypatch):
    table = analytic()
    # twelve levels by thirteen, the level of the patients without a value included: 156 cells of the cohort
    assert model.request(table, "twelve", "twelve_or_none", limit=156, cohort="TEST v1").counts["all"] == 26
    with pytest.raises(model.LimitError) as refused:
        model.request(table, "twelve", "twelve_or_none", limit=155, cohort="TEST v1")
    assert (refused.value.cells, refused.value.limit) == (156, 155)
    assert isinstance(refused.value, ValueError) and "156" not in str(refused.value)
    # a one-way table brings in its own cells
    assert model.request(table, "twelve_or_none", limit=13, cohort="TEST v1").counts["all"] == 26
    with pytest.raises(model.LimitError):
        model.request(table, "twelve_or_none", limit=12, cohort="TEST v1")
    # every filter variable multiplies the cells by the number of its levels, whichever levels are chosen
    one = {"twelve": ["v03"]}
    two = {"twelve": ["v03", "v07"], "institution": ["A", "C"]}
    for filters, cells in ((one, 2 * 12), (two, 2 * 12 * 3)):
        model.request(table, "sex", limit=cells, cohort="TEST v1", filters=filters)
        with pytest.raises(model.LimitError) as refused:
            model.request(table, "sex", limit=cells - 1, cohort="TEST v1", filters=filters)
        assert refused.value.cells == cells

    def counting(*arguments, **options):
        raise AssertionError("nothing is to be counted here")

    # the refusal comes before any counting
    monkeypatch.setattr(model, "tabulate", counting)
    with pytest.raises(model.LimitError):
        model.request(table, "sex", limit=71, cohort="TEST v1", filters=two)
    with pytest.raises(AssertionError, match="nothing is to be counted"):
        model.request(table, "sex", limit=72, cohort="TEST v1", filters=two)


def test_a_request_is_always_given_its_limit():
    with pytest.raises(TypeError, match="limit"):
        model.request(patients(), "sex", cohort="TEST v1")  # there is no default
    for limit in (None, True, 2.0, "8"):
        with pytest.raises(TypeError, match="limit"):
            model.request(patients(), "sex", limit=limit, cohort="TEST v1")
    for limit in (0, -3):
        with pytest.raises(ValueError, match="limit"):
            model.request(patients(), "sex", limit=limit, cohort="TEST v1")
    assert model.request(patients(), "sex", limit=np.int64(2), cohort="TEST v1").counts["all"] == 12


# ----------------------------------------------------------------------------- the filtered population
def test_the_filtered_population_of_a_request_is_named_from_its_definition():
    asked = model.request(patients(), "stage", limit=8, cohort="TEST v1", filters={"sex": "Female"})
    # the definition as one text: JSON, the variables in the order of their names, and no spaces
    assert named('{"sex":["Female"]}') == WOMEN
    assert asked.populations == {
        "all": release.Population("All patients", {"sex": SEX}),
        WOMEN: release.Population("sex: Female", {"stage": RECORDED}, "all", {"sex": ("Female",)}),
    }
    assert asked.tables == {"stage": one_way(WOMEN, "stage", RECORDED, [2, 1, 3, 1, 7])}
    # it is what tabulate counts for a filtered population of that name and that label
    by_hand = model.tabulate(
        patients(),
        {"stage": release.Table(WOMEN, "stage")},
        cohort="TEST v1",
        filtered={WOMEN: ("sex: Female", {"sex": ["Female"]})},
    )
    assert asked == by_hand
    # the same filters declare the same population, in whatever order the levels and the variables come
    both = named('{"sex":["Female"],"site":["A","B"]}')
    first = model.request(
        patients(), "stage", limit=24, cohort="TEST v1", filters={"site": ["B", "A"], "sex": "Female"}
    )
    second = model.request(
        patients(), "stage", limit=24, cohort="TEST v1", filters={"sex": ("Female",), "site": ("A", "B")}
    )
    assert first == second and list(first.populations) == ["all", both]
    part = first.populations[both]
    assert part.label == "sex: Female; site: A, B" and list(part.where) == ["sex", "site"]
    assert part.where == {"sex": ("Female",), "site": ("A", "B")} and part.subset_of == "all"
    assert first.tables == {"stage": one_way(both, "stage", RECORDED, [2, 1, 2, 1, 6])}
    # other filters give other names, and each name is one that the release format takes for a population
    names = set()
    for filters in (
        {"sex": "Female"},
        {"sex": "Male"},
        {"site": "A"},
        {"site": ["A", "B"]},
        {"site": "A", "sex": "Male"},
    ):
        made = model.request(patients(), "stage", limit=24, cohort="TEST v1", filters=filters)
        (name,) = [population for population in made.populations if population != "all"]
        assert re.fullmatch(r"filtered_[0-9a-f]{12}", name)
        names.add(name)
    assert len(names) == 5 and WOMEN in names
    # a level outside ASCII is written as it is, and the text is taken in UTF-8
    elsewhere = patients().replace({"site": {"C": "\u00c7"}})
    made = model.request(elsewhere, "stage", limit=12, cohort="TEST v1", filters={"site": "\u00c7"})
    assert list(made.populations) == ["all", named('{"site":["\u00c7"]}')]
    # without a filter the table is one of the cohort, and no further population is declared
    for nothing in (None, {}):
        asked = model.request(patients(), "stage", limit=8, cohort="TEST v1", filters=nothing)
        assert list(asked.populations) == ["all"] and asked.tables["stage"].population == "all"


def test_a_request_that_does_not_fit_is_refused():
    def ask(*variables, **more):
        return model.request(patients(), *variables, **({"limit": 100, "cohort": "TEST v1"} | more))

    assert ask("stage", filters={"site": ["A"]}).tables["stage"].counts[named('{"site":["A"]}')] == 5
    # a variable that the table of patients does not hold
    for variables, filters in (
        (("age",), None),
        (("sex", "age"), None),
        (("sex",), {"age": ["old"]}),
        ((None,), None),
        (("sex",), {3: ["old"]}),
    ):
        with pytest.raises(KeyError):
            ask(*variables, filters=filters)
    # chosen levels that are not levels of the variable, each once, at least one and not all of them
    for chosen in (["D"], ["A", "A"], ["A", "B", "C"], [], [1]):
        with pytest.raises(ValueError, match="filter variable site"):
            ask("stage", filters={"site": chosen})
    with pytest.raises(ValueError, match="two different"):
        ask("sex", "sex")
    for variables in (("site",), ("stage", "site"), ("site", "stage")):
        with pytest.raises(ValueError, match="cannot classify"):
            ask(*variables, filters={"site": ["A"]})
    with pytest.raises(ValueError, match="filters"):
        ask("stage", filters=["site"])
    # the table of patients is held to what tabulate asks of it, before the request is looked at
    twice = pd.concat([patients(), patients().head(1)], ignore_index=True)
    with pytest.raises(ValueError, match="one row per patient") as refused:
        model.request(twice, "sex", limit=1, cohort="TEST v1")
    assert not isinstance(refused.value, model.LimitError)
    with pytest.raises(ValueError, match="no row"):
        model.request(patients().head(0), "sex", limit=100, cohort="TEST v1")
    with pytest.raises(KeyError):
        model.request(patients().drop(columns="record_id"), "sex", limit=100, cohort="TEST v1")


# ----------------------------------------------------------------------------- through a ledger
def test_requests_go_through_a_ledger_with_both_policies(tmp_path):
    table = many()
    folder = new(tmp_path)
    # the table of all patients is the truth of the ledger tests, and on the empty ledger its release is
    # the one that the policy makes alone
    asked = model.request(table, "sex", "stage", limit=8, cohort="TEST v1")
    assert asked == whole()
    first = ledger.add(folder, asked, "audited-suppression")
    alone, _ = policies.audited_suppression(whole(), 5, cohort_size=720)
    assert (first.verdict, first.number) == ("pass", 1) and first.release == alone
    # the stages of the women. The first release hides the 3 women at stage I and the 51 at stage III, and
    # the slice is made with it standing: it hides the 3, and then the 51, without which the 3 would follow
    women = model.request(table, "stage", limit=8, cohort="TEST v1", filters={"sex": "Female"})
    hidden = [count for count, value in first.release.tables["sex_by_stage"].counts.items() if value is None]
    assert {"all|sex=Female&stage=I", "all|sex=Female&stage=III"} <= set(hidden)
    second = ledger.add(folder, women, "audited-suppression")
    assert (second.verdict, second.number) == ("pass", 2)
    assert second.release.tables == {"stage": one_way(WOMEN, "stage", STAGE, [None, 60, None, 280, 394])}
    standing, _ = policies.audited_suppression(women, 5, cohort_size=720, standing=[first.release])
    assert second.release == standing and true_for(second.release, women, 720)
    # a complement, the patients at the other three stages, made by the other audited policy
    others = model.request(table, "sex", limit=8, cohort="TEST v1", filters={"stage": ["IV", "II", "III"]})
    third = ledger.add(folder, others, "audited-rounding")
    rounded, _ = policies.audited_rounding(
        others, 5, cohort_size=720, standing=[first.release, second.release]
    )
    assert (third.verdict, third.number) == ("pass", 3) and third.release == rounded
    assert true_for(third.release, others, 720)
    # a second table of the women declares the same population, so it is held with the first. Their sites
    # are 132, 131 and 131, and nothing of that table has to be hidden
    by_site = model.request(table, "site", limit=6, cohort="TEST v1", filters={"sex": ["Female"]})
    fourth = ledger.add(folder, by_site, "audited-suppression")
    assert (fourth.verdict, fourth.number) == ("pass", 4)
    assert fourth.release.tables == {"site": one_way(WOMEN, "site", SITE, [132, 131, 131, 394])}
    one, other = second.release.populations[WOMEN], fourth.release.populations[WOMEN]
    assert (one.label, one.subset_of, one.where) == (other.label, other.subset_of, other.where)
    # everything that the ledger holds passes together, as it is read back from disk
    state = ledger.read(folder)
    assert len(state.releases) == 4 and state.audit().passes is True
    # a request whose release cannot pass is refused, and the ledger is as it was: of the twelve patients
    # every total of a stage is from 2 to 4 and is made of two counts above zero
    small = new(tmp_path / "small", 12)
    empty = files(small)
    few = model.request(patients(), "sex", "stage", limit=8, cohort="TEST v1")
    refused = ledger.add(small, few, "audited-suppression")
    assert refused.verdict == "fail" and refused.release is None and files(small) == empty


# ----------------------------------------------------------------------------- synthetic cohorts
@pytest.mark.parametrize("cohort", COHORTS)
def test_requests_for_the_routine_tables_of_a_synthetic_cohort(cohort):
    data = harmonize.harmonize(synthetic.generate(cohort, n_patients=200, seed=3))
    table = aggregate.first_index_cancers(aggregate.analytic_table(data))
    words = {"cohort": f"{cohort} synthetic"}
    routine = model.routine(table)
    every = model.tabulate(table, routine, **words)
    levels = every.populations["all"].variables
    for name, layout in routine.items():
        variables = [layout.rows] if layout.columns is None else [layout.rows, layout.columns]
        cells = int(np.prod([len(levels[variable]) for variable in variables]))
        asked = model.request(table, *variables, limit=cells, **words)
        assert asked.tables == {name: every.tables[name]}
        with pytest.raises(model.LimitError):
            model.request(table, *variables, limit=cells - 1, **words)
    # no identifier and no continuous variable can be named
    for column in ("record_id", "age_dx_years", "follow_up_days"):
        with pytest.raises(ValueError, match="not a row variable"):
            model.request(table, column, limit=10**6, **words)
    # a filtered request: the patients outside the smallest institution, by the first other row variable
    rows = [layout.rows for layout in routine.values() if layout.columns is None]
    assert "institution" in rows
    other = next(name for name in rows if name != "institution")
    smallest = model.smallest(table["institution"])
    rest = [site for site in levels["institution"] if site != smallest]
    cells = len(levels[other]) * len(levels["institution"])
    asked = model.request(table, other, limit=cells, filters={"institution": rest}, **words)
    (part,) = [population for population in asked.populations if population != "all"]
    label = asked.populations[part].label
    assert label == "institution: " + ", ".join(rest) and asked.populations[part].where == {
        "institution": tuple(rest)
    }
    by_hand = model.tabulate(
        table,
        {other.lower(): release.Table(part, other)},
        filtered={part: (label, {"institution": rest})},
        **words,
    )
    assert asked == by_hand
    with pytest.raises(model.LimitError):
        model.request(table, other, limit=cells - 1, filters={"institution": rest}, **words)


def test_requests_of_a_synthetic_cohort_go_through_a_ledger(tmp_path):
    data = harmonize.harmonize(synthetic.generate("CRC", n_patients=200, seed=3))
    table = aggregate.first_index_cancers(aggregate.analytic_table(data))
    size = len(table)
    sites, _ = model.classify(table["institution"])
    smallest = model.smallest(table["institution"])
    outside = {"institution": [site for site in sites if site != smallest]}
    everyone = model.request(table, "sex", "stage_dx", limit=100, cohort="CRC synthetic")
    part = model.request(table, "stage_dx", limit=100, cohort="CRC synthetic", filters=outside)
    folder = tmp_path / "ledger"
    ledger.make(folder, cohort="CRC synthetic", k=5, cohort_size=size)
    first = ledger.add(folder, everyone, "audited-suppression", zeros="hideable")
    second = ledger.add(folder, part, "audited-suppression", zeros="hideable")
    assert (first.verdict, first.number, second.verdict, second.number) == ("pass", 1, "pass", 2)
    # the ledger gives what the policies give when the first release is handed to the second by hand
    alone, _ = policies.audited_suppression(everyone, 5, cohort_size=size, zeros="hideable")
    standing, report = policies.audited_suppression(
        part, 5, cohort_size=size, zeros="hideable", standing=[alone]
    )
    assert (first.release, second.release) == (alone, standing)
    assert true_for(first.release, everyone, size) and true_for(second.release, part, size)
    state = ledger.read(folder)
    assert state.releases == (alone, standing)
    assert dict(state.audit().result.findings) == dict(report.result.findings)

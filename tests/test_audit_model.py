"""The true tables of a cohort, on constructed tables and on synthetic cohorts.

The true tables are what a release policy protects: every count exact, and held in memory only. They are
counted from a table with one row per patient. The tests count by hand what the constructed tables hold and
compare. Synthetic cohorts show that the rule for routine tables runs on the columns that the package
makes. No real cohort is read.

The keys of the counts are built here (:func:`cell`) and not by the package, so that the tests also say
what a key is.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from geniekit import aggregate, harmonize, synthetic
from geniekit.aggregate import model, release
from geniekit.releases import COHORTS

SEX = ("Female", "Male")
STAGE = ("I", "II", "IV", "Missing")
SITE = ("A", "B", "C")


# ----------------------------------------------------------------------------- constructed tables
def cell(population: str, **terms: str) -> str:
    """The key of a count: the population, then its variable=level terms in the order of the names."""
    if not terms:
        return population
    return population + "|" + "&".join(f"{name}={level}" for name, level in sorted(terms.items()))


def one_way(population: str, variable: str, levels: tuple[str, ...], printed: list) -> release.Table:
    """A one-way table from its numbers, the total last."""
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


def patients() -> pd.DataFrame:
    """Twelve patients, one row each: seven women and five men at three sites, two of them without a stage."""
    return pd.DataFrame(
        {
            "record_id": [f"P{number:02d}" for number in range(1, 13)],
            "sex": ["Female"] * 7 + ["Male"] * 5,
            "stage": ["I", "I", "II", "IV", "IV", None, "IV", "I", "II", "II", None, "IV"],
            "site": ["A", "A", "A", "B", "B", "B", "C", "A", "A", "B", "B", "C"],
        }
    )


def layouts() -> dict[str, release.Table]:
    """Two tables to count: sex, and sex by stage. A layout is a table that holds no counts yet."""
    return {"sex": release.Table("all", "sex"), "sex_by_stage": release.Table("all", "sex", "stage")}


def counted() -> model.Truth:
    """What the twelve patients give, counted by hand."""
    by_stage = two_way(
        "all", "sex", SEX, "stage", STAGE, [[2, 1, 3, 1, 7], [1, 2, 1, 1, 5], [3, 3, 4, 2, 12]]
    )
    return model.Truth(
        cohort="TEST v1",
        unit="patient",
        populations={"all": release.Population("All patients", {"sex": SEX, "stage": STAGE})},
        tables={"sex": one_way("all", "sex", SEX, [7, 5, 12]), "sex_by_stage": by_stage},
    )


def changed(table: str, **counts) -> model.Truth:
    """The truth counted by hand, with some counts of one table replaced."""
    truth = counted()
    old = truth.tables[table]
    new = release.Table(old.population, old.rows, old.columns, {**old.counts, **counts})
    return dataclasses.replace(truth, tables={**truth.tables, table: new})


# ----------------------------------------------------------------------------- levels
def test_levels_are_the_values_as_text_in_ascending_order():
    assert model.classify(pd.Series(["b", "a", "b", "c"])) == (("a", "b", "c"), ["b", "a", "b", "c"])
    assert model.classify(["b", "a"]) == (("a", "b"), ["b", "a"])  # any sequence of values will do
    # texts are ordered by their characters, so capital letters come before small ones
    assert model.classify(pd.Series(["b", "B", "a"]))[0] == ("B", "a", "b")
    # numbers are ordered as numbers, and a number without a fraction reads as an integer
    assert model.classify(pd.Series([10, 2, 33, 2])) == (("2", "10", "33"), ["10", "2", "33", "2"])
    assert model.classify(np.array([7, 5]))[0] == ("5", "7")
    assert model.classify(pd.Series([1.0, 0.0, 1.0])) == (("0", "1"), ["1", "0", "1"])
    assert model.classify(pd.Series([2.5, 1.0]))[0] == ("1", "2.5")
    assert model.classify(pd.Series([3, 1, None], dtype="Int64")) == (
        ("1", "3", "Missing"),
        ["3", "1", "Missing"],
    )
    # truth values read False and True
    assert model.classify(pd.Series([True, False, True])) == (("False", "True"), ["True", "False", "True"])
    assert model.classify(pd.array([True, None, False], dtype="boolean")) == (
        ("False", "True", "Missing"),
        ["True", "Missing", "False"],
    )
    # in a column that holds both, numbers come before texts
    assert model.classify(pd.Series([2, "a", 1], dtype=object))[0] == ("1", "2", "a")
    # a level may hold a comma, a quotation mark, a semicolon or a space
    odd = ["yes, timing unknown", 'the "first" line', "Stage I-III", "A/B (C); D"]
    assert model.classify(pd.Series(odd)) == (
        ("A/B (C); D", "Stage I-III", 'the "first" line', "yes, timing unknown"),
        odd,
    )


def test_patients_without_a_value_form_the_level_missing():
    assert model.MISSING == "Missing"
    # a missing value of any kind, and an empty text
    for nothing in (None, np.nan, pd.NA, pd.NaT, ""):
        levels, each = model.classify(pd.Series(["b", nothing, "a"], dtype=object))
        # the level comes last, although its name would be ordered before a small letter
        assert levels == ("a", "b", "Missing") and each == ["b", "Missing", "a"], repr(nothing)
    assert model.classify(pd.Series(["b", None, "", "a"], dtype="string")) == (
        ("a", "b", "Missing"),
        ["b", "Missing", "Missing", "a"],
    )
    assert model.classify(pd.Series([1.5, np.nan])) == (("1.5", "Missing"), ["1.5", "Missing"])
    # a column without any value has this one level
    assert model.classify(pd.Series([None, None], dtype=object)) == (("Missing",), ["Missing", "Missing"])
    assert model.classify(pd.Series(["", ""]))[0] == ("Missing",)
    # and a column in which no value is missing does not have it
    assert model.classify(pd.Series(["a", "b"]))[0] == ("a", "b")


UNFIT = {
    "a bar": "zq|zq",
    "an ampersand": "zq&zq",
    "an equals sign": "zq=zq",
    "a space in front": " zq",
    "a space at the end": "zq ",
    "a tab": "zq\tzq",
    "a line break": "zq\nzq",
    "a space and nothing else": " ",
}


@pytest.mark.parametrize("what", UNFIT)
def test_a_value_that_the_release_format_cannot_hold_is_refused(what):
    value = UNFIT[what]
    with pytest.raises(ValueError, match="stage") as refused:
        model.classify(pd.Series(["fine", value], name="stage"))
    assert "zq" not in str(refused.value)  # the variable is named and the value is not shown
    table = patients()
    table.loc[4, "stage"] = value
    with pytest.raises(ValueError, match="stage"):
        model.tabulate(table, layouts(), cohort="TEST v1")


def test_a_value_that_reads_like_another_level_is_refused():
    # the name of the level of patients without a value is taken, whether or not a value is missing
    for values in (["a", "Missing"], ["a", "Missing", None]):
        with pytest.raises(ValueError, match="stage"):
            model.classify(pd.Series(values, dtype=object, name="stage"))
    # two values that read alike would become one level
    with pytest.raises(ValueError, match="stage"):
        model.classify(pd.Series(["1", 1], dtype=object, name="stage"))


# ----------------------------------------------------------------------------- counting
def test_true_tables_are_counted_from_one_row_per_patient():
    truth = model.tabulate(patients(), layouts(), cohort="TEST v1")
    assert isinstance(truth, model.Truth) and truth == counted()
    assert truth.cohort == "TEST v1" and truth.unit == "patient"
    assert list(truth.populations) == ["all"] and truth.populations["all"].subset_of is None
    # a population declares the variables of its tables, in the order in which the tables use them
    assert list(truth.populations["all"].variables) == ["sex", "stage"]
    assert list(truth.tables) == ["sex", "sex_by_stage"]
    # every count is a plain integer
    assert all(type(value) is int for table in truth.tables.values() for value in table.counts.values())
    # the counts of all tables under their keys: the population, 6 margins and 8 cells
    assert len(truth.counts) == 15 and truth.counts["all"] == 12
    assert truth.counts[cell("all", sex="Female")] == 7 and truth.counts[cell("all", stage="Missing")] == 2
    assert truth.counts[cell("all", sex="Female", stage="IV")] == 3
    assert list(truth.counts)[:3] == [cell("all", sex="Female"), cell("all", sex="Male"), "all"]
    # the population, its label, the column that names the patient and the unit can be given
    renamed = patients().rename(columns={"record_id": "person_id"})
    other = model.tabulate(
        renamed,
        {"sex": release.Table("everyone", "sex")},
        cohort="TEST v1",
        population="everyone",
        label="Everyone",
        identifier="person_id",
        unit="person",
    )
    assert other.unit == "person" and other.tables == {"sex": one_way("everyone", "sex", SEX, [7, 5, 12])}
    assert other.populations == {"everyone": release.Population("Everyone", {"sex": SEX})}


def test_the_same_patients_give_the_same_truth():
    table = patients()
    before = table.copy()
    first = model.tabulate(table, layouts(), cohort="TEST v1")
    pd.testing.assert_frame_equal(table, before)  # the table passed in is left as it is
    assert model.tabulate(table, layouts(), cohort="TEST v1") == first
    # neither the order of the rows nor the index of the table matters
    shuffled = table.iloc[[5, 0, 11, 3, 8, 1, 9, 2, 10, 4, 7, 6]].set_index("site", drop=False)
    again = model.tabulate(shuffled, layouts(), cohort="TEST v1")
    assert again == first and again.populations["all"].variables["stage"] == STAGE


def test_a_table_with_two_rows_for_one_patient_is_refused():
    # two patients have a second index cancer, with another stage
    cancers = patients().assign(ca_seq=0)
    later = cancers.iloc[[3, 7]].assign(ca_seq=1, stage="I")
    table = pd.concat([later, cancers], ignore_index=True)
    with pytest.raises(ValueError, match="one row per patient") as refused:
        model.tabulate(table, layouts(), cohort="TEST v1")
    assert "P04" not in str(refused.value) and "P08" not in str(refused.value)  # no patient is named
    # the choice of the row is left to the caller, and the package has a function for it
    assert model.tabulate(aggregate.first_index_cancers(table), layouts(), cohort="TEST v1") == counted()
    # a row that names no patient
    nameless = patients()
    nameless.loc[2, "record_id"] = None
    with pytest.raises(ValueError):
        model.tabulate(nameless, layouts(), cohort="TEST v1")
    # a table without the column that names the patient, and one without any row
    with pytest.raises(KeyError):
        model.tabulate(patients().drop(columns="record_id"), layouts(), cohort="TEST v1")
    with pytest.raises(ValueError):
        model.tabulate(patients().iloc[:0], layouts(), cohort="TEST v1")


def test_layouts_that_cannot_be_counted_are_refused():
    table = patients()
    for name in ("age", "Stage"):  # no such column; the names of columns are taken as they are written
        with pytest.raises(KeyError):
            model.tabulate(table, {"t": release.Table("all", name)}, cohort="TEST v1")
        with pytest.raises(KeyError):
            model.tabulate(table, {"t": release.Table("all", "sex", name)}, cohort="TEST v1")
    refused = [
        {},  # no table at all
        {"sex": release.Table("all", "sex", "sex")},  # a variable crossed with itself
        {"Sex": release.Table("all", "sex")},  # the name of a table is the name of its file, in lower case
        {"sex": release.Table("nobody", "sex")},  # a population that is not declared
        {"sex": one_way("all", "sex", SEX, [7, 5, 12])},  # a layout holds no counts
        {"sex": ("all", "sex")},  # not a layout
    ]
    for tables in refused:
        with pytest.raises(ValueError):
            model.tabulate(table, tables, cohort="TEST v1")
    with pytest.raises(ValueError):
        model.tabulate(table, layouts(), cohort="")
    # the name of a column has to do as the name of a variable
    spaced = table.rename(columns={"stage": "stage at diagnosis"})
    with pytest.raises(ValueError):
        model.tabulate(spaced, {"stage": release.Table("all", "stage at diagnosis")}, cohort="TEST v1")


# ----------------------------------------------------------------------------- parts of the cohort
def test_a_part_of_the_cohort_lists_the_levels_of_the_cohort():
    table = patients()
    outside = table["site"] != "C"  # ten patients; the two at site C are both at stage IV
    women = outside & (table["sex"] == "Female")
    truth = model.tabulate(
        table,
        {
            "stage": release.Table("all", "stage"),
            "stage_rest": release.Table("rest", "stage"),
            "sex_by_stage_rest": release.Table("rest", "sex", "stage"),
            "sex_women": release.Table("women", "sex"),
        },
        cohort="TEST v1",
        parts={
            "rest": ("Patients outside one site", outside),
            "women": ("Women outside that site", women.to_numpy(), "rest"),  # a part of a part
        },
    )
    assert truth.populations == {
        "all": release.Population("All patients", {"stage": STAGE}),
        "rest": release.Population("Patients outside one site", {"stage": STAGE, "sex": SEX}, "all"),
        "women": release.Population("Women outside that site", {"sex": SEX}, "rest"),
    }
    assert list(truth.populations) == ["all", "rest", "women"]
    by_stage = [[2, 1, 2, 1, 6], [1, 2, 0, 1, 4], [3, 3, 2, 2, 10]]  # no man at stage IV is left
    assert truth.tables == {
        "stage": one_way("all", "stage", STAGE, [3, 3, 4, 2, 12]),
        "stage_rest": one_way("rest", "stage", STAGE, [3, 3, 2, 2, 10]),
        "sex_by_stage_rest": two_way("rest", "sex", SEX, "stage", STAGE, by_stage),
        "sex_women": one_way("women", "sex", SEX, [6, 0, 6]),  # no man among them, and the zero shows
    }
    model.check(truth)
    # a part without a member has every level of the cohort, each with nobody in it
    nobody = model.tabulate(
        table,
        {"stage_none": release.Table("none", "stage")},
        cohort="TEST v1",
        parts={"none": ("Nobody", [False] * 12)},
    )
    assert nobody.tables == {"stage_none": one_way("none", "stage", STAGE, [0, 0, 0, 0, 0])}
    # a part that no table counts is declared all the same
    unused = model.tabulate(table, layouts(), cohort="TEST v1", parts={"rest": ("The rest", outside)})
    assert list(unused.populations) == ["all", "rest"] and unused.tables == counted().tables
    assert unused.populations["rest"] == release.Population("The rest", {}, "all")


def test_a_part_that_is_not_one_truth_value_per_row_is_refused():
    table = patients()
    outside = (table["site"] != "C").tolist()
    tables = {"stage_rest": release.Table("rest", "stage")}

    def with_part(*spec) -> model.Truth:
        return model.tabulate(table, tables, cohort="TEST v1", parts={"rest": ("The rest", *spec)})

    assert with_part(outside) == with_part(np.array(outside)) == with_part(pd.Series(outside))
    wrong = [
        (outside[:-1],),  # a value short
        ([*outside[:-1], None],),  # a missing value
        (pd.array([*outside[:-1], None], dtype="boolean"),),
        (pd.Series(outside, index=range(1, 13)),),  # labeled otherwise than the rows of the table
        (outside, "nowhere"),  # a part of a population that is not declared
        (outside, "rest"),  # a part of itself
    ]
    for spec in wrong:
        with pytest.raises(ValueError):
            with_part(*spec)
    for mask in ([int(value) for value in outside], ["yes"] * 12):  # numbers and texts are not truth values
        with pytest.raises(TypeError):
            with_part(mask)
    with pytest.raises(ValueError):  # the name of the cohort is taken
        model.tabulate(table, layouts(), cohort="TEST v1", parts={"all": ("The rest", outside)})
    # a member of a part is a member of the population it is a part of
    women = [sex == "Female" for sex in table["sex"]]
    with pytest.raises(ValueError):
        model.tabulate(
            table,
            tables,
            cohort="TEST v1",
            parts={"rest": ("The rest", outside), "women": ("Women", women, "rest")},
        )


# ----------------------------------------------------------------------------- the truth
def test_the_true_tables_stay_in_memory(tmp_path):
    truth = model.tabulate(patients(), layouts(), cohort="TEST v1")
    with pytest.raises(release.FormatError):
        release.write(truth, tmp_path / "truth")  # a truth is not a release, and nothing writes one
    assert not (tmp_path / "truth").exists()
    with pytest.raises(release.FormatError):
        release.check(truth)
    # what is printed of a truth holds no count
    large = model.Truth(
        cohort="TEST v1",
        unit="patient",
        populations={"all": release.Population("All patients", {"sex": SEX})},
        tables={"sex": one_way("all", "sex", SEX, [394, 326, 720])},
    )
    text = repr(large)
    assert text.startswith("Truth(") and "TEST v1" in text and str(large) == text
    assert not any(number in text for number in ("394", "326", "720"))
    assert large.counts == {cell("all", sex="Female"): 394, cell("all", sex="Male"): 326, "all": 720}


def test_a_truth_whose_counts_do_not_add_up_is_refused():
    model.check(counted())
    women, early = cell("all", sex="Female"), cell("all", sex="Female", stage="I")
    wrong = [
        changed("sex", **{women: 8}),  # the levels of sex no longer sum to the population
        changed("sex", **{women: 8, "all": 13}),  # the table adds up, and contradicts the other table
        changed("sex_by_stage", **{early: 3}),  # a line and a column no longer add up
        changed("sex_by_stage", **{early: 3, cell("all", sex="Female", stage="II"): 0}),  # two columns only
        changed("sex", **{"all": None}),  # a truth holds every count
        changed("sex", **{women: None}),
        changed("sex", **{"all": -12}),
        changed("sex", **{"all": 12.0}),
        changed("sex", **{"all": "12"}),
        changed("sex", **{cell("all", sex="Other"): 0}),  # a count that the layout does not hold
        dataclasses.replace(counted(), cohort=""),
        dataclasses.replace(counted(), unit=""),
        dataclasses.replace(counted(), tables={}),
    ]
    for truth in wrong:
        with pytest.raises(ValueError):
            model.check(truth)
    # a part cannot hold more patients than the population it is a part of
    sex = {"sex": SEX}
    populations = {
        "all": release.Population("All patients", sex),
        "rest": release.Population("Patients outside one site", sex, "all"),
    }

    def nested(part: list) -> model.Truth:
        tables = {
            "sex": one_way("all", "sex", SEX, [7, 5, 12]),
            "sex_rest": one_way("rest", "sex", SEX, part),
        }
        return model.Truth("TEST v1", "patient", populations, tables)

    model.check(nested([6, 4, 10]))
    model.check(nested([7, 0, 7]))
    with pytest.raises(ValueError):
        model.check(nested([8, 2, 10]))  # eight women in the part and seven in the cohort
    # what is not a truth is refused as well
    shown = release.Release("TEST v1", "patient", "none", 5, (1, 4), counted().populations, counted().tables)
    with pytest.raises(ValueError):
        model.check(shown)


def test_the_true_tables_fit_the_release_format():
    truth = model.tabulate(patients(), layouts(), cohort="TEST v1")
    # shown in full, the tables make a release in which every count is stated exactly
    shown = release.Release(
        cohort=truth.cohort,
        unit=truth.unit,
        policy="none",
        k=5,
        hidden=(1, 4),
        populations=truth.populations,
        tables=truth.tables,
    )
    release.check(shown)
    held = release.reader(shown, cohort_size=12)
    assert set(held.keys) == set(truth.counts)
    assert all(held.bounds(key) == (value, value) for key, value in truth.counts.items())


# ----------------------------------------------------------------------------- routine tables
def analytic() -> pd.DataFrame:
    """Twenty-six patients with every kind of column that the rule for routine tables tells apart."""
    numbers = range(26)
    return pd.DataFrame(
        {
            "cohort": ["TEST"] * 26,  # an identifier
            "record_id": [f"P{i:02d}" for i in numbers],  # an identifier
            "ca_seq": [i % 2 for i in numbers],  # an identifier, although it takes two values only
            "institution": [("A", "B", "C")[i % 3] for i in numbers],
            "age_dx_years": [40.5 + i for i in numbers],  # 26 values
            "sex": ["Female" if i % 2 else "Male" for i in numbers],
            "race_ethnicity": [("W", "X", "Y", "Z")[i % 4] for i in numbers],
            "stage_dx": ["Stage IV" if i % 4 else None for i in numbers],  # one value, or none
            "liver_mets": pd.array([i % 5 == 0 for i in numbers], dtype="boolean"),
            "mets_liver": pd.array([i % 5 == 0 for i in numbers], dtype="boolean"),  # repeats liver_mets
            "mets_bone": [False] * 26,  # one value and nothing missing
            "twelve": [f"v{i % 12:02d}" for i in numbers],
            "thirteen": [f"v{i % 13:02d}" for i in numbers],
            "twelve_or_none": [None, "", *[f"v{i % 12:02d}" for i in range(24)]],  # twelve values, or none
            "nothing": [None] * 26,  # missing for every patient
            "blank": [""] * 26,  # an empty text for every patient
        }
    )


# The row variables of that table: the columns with at most twelve values and at least two levels, other than
# those left out by name. The identifiers and the liver site flag are left out, and institution is kept.
ROWS = ["institution", "sex", "race_ethnicity", "stage_dx", "liver_mets", "twelve", "twelve_or_none"]


def test_the_row_variables_are_named_in_the_order_of_the_columns():
    table = analytic()
    before = table.copy()
    rows = model.row_variables(table)
    assert type(rows) is list and rows == ROWS
    pd.testing.assert_frame_equal(table, before)  # the table passed in is left as it is
    # the order is that of the columns, whatever the order of the rows and the index of the table
    assert model.row_variables(table[table.columns[::-1]]) == ROWS[::-1]
    assert model.row_variables(table.iloc[::-1].set_index("sex", drop=False)) == ROWS
    # the rows without a value are a level and not a value: one value, or none, makes a row variable, and
    # neither one value with nothing missing nor a column without any value does
    assert "stage_dx" in rows and not {"mets_bone", "nothing", "blank"} & set(rows)
    assert model.row_variables(table, most=1) == ["stage_dx"] and model.row_variables(table, most=0) == []
    # twelve values make a row variable, with or without rows that have none, and thirteen do not
    assert {"twelve", "twelve_or_none"} <= set(rows) and "thirteen" not in rows
    # other columns can be left out and another bound given, and a name that is no column changes nothing
    assert model.row_variables(table, without=()) == ["ca_seq", *ROWS[:5], "mets_liver", *ROWS[5:]]
    fewer = model.row_variables(table, without=[*model.LEFT_OUT, "sex", "no such column"])
    assert fewer == [name for name in ROWS if name != "sex"]
    assert model.row_variables(table, most=13) == [*ROWS[:6], "thirteen", "twelve_or_none"]
    assert model.row_variables(table, most=11) == ROWS[:5]
    assert model.row_variables(table, without=("sex",), most=3) == [
        "ca_seq",
        "institution",
        "stage_dx",
        "liver_mets",
        "mets_liver",
    ]
    # a table without a row variable, and a table without a row
    assert model.row_variables(table[["cohort", "record_id", "age_dx_years", "mets_bone"]]) == []
    assert model.row_variables(table.iloc[:0]) == []


def test_the_routine_tables_and_a_request_go_by_the_row_variables():
    table = analytic()
    for words in ({}, {"without": ()}, {"most": 13}, {"most": 11}, {"without": ("sex",), "most": 3}):
        rows = model.row_variables(table, **words)
        # the one-way routine tables are the tables of the row variables, in their order
        tables = model.routine(table, **words)
        assert [layout.rows for layout in tables.values() if layout.columns is None] == rows
        # a request takes a row variable for its table and for a filter, and no other column
        asking = {"limit": 200, "cohort": "TEST v1", **words}
        for column in table.columns:
            other = next(name for name in rows if name != column)
            first = model.classify(table[column])[0][:1]
            if column in rows:
                asked = model.request(table, column, **asking)
                assert list(asked.tables) == [column] and asked.counts["all"] == 26
                part = model.request(table, other, filters={column: first}, **asking)
                assert list(part.tables) == [other] and len(part.populations) == 2
            else:
                for terms in ({"rows": column}, {"rows": other, "filters": {column: first}}):
                    with pytest.raises(ValueError, match="not a row variable"):
                        model.request(table, **terms, **asking)


def test_a_row_variable_that_the_release_format_cannot_hold_is_refused():
    # a value that cannot be a level: the variable is named, and the value is not shown
    odd = analytic()
    odd.loc[3, "institution"] = "zq=zq"
    with pytest.raises(ValueError, match="institution") as refused:
        model.row_variables(odd)
    assert "zq" not in str(refused.value)
    # a column with too many values is not looked at any further, and neither is a column that is left out
    odd = analytic()
    odd.loc[3, "thirteen"] = "zq=zq"
    odd.loc[3, "cohort"] = "zq=zq"
    assert model.row_variables(odd) == ROWS
    # the name of a row variable has to do as the name of a variable
    for name in ("6 mo", "stage-dx", "_twelve", 12):
        with pytest.raises(ValueError, match="row variable by the rule"):
            model.row_variables(analytic().rename(columns={"twelve": name}))
    # a column that is no row variable may have any name
    assert model.row_variables(analytic().rename(columns={"thirteen": "6 mo", "mets_bone": 12})) == ROWS


@pytest.mark.parametrize("cohort", COHORTS)
def test_the_row_variables_of_a_synthetic_cohort(cohort):
    data = harmonize.harmonize(synthetic.generate(cohort, n_patients=200, seed=3))
    table = aggregate.first_index_cancers(aggregate.analytic_table(data))
    rows = model.row_variables(table)
    assert rows and len(set(rows)) == len(rows) and set(rows) <= set(table.columns)
    # no identifier and no continuous variable is a row variable, and each one has from 2 to 13 levels
    assert not set(rows) & {*model.LEFT_OUT, "age_dx_years", "follow_up_days"}
    levels = {name: model.classify(table[name])[0] for name in rows}
    assert all(2 <= len(listed) <= model.MOST + 1 for listed in levels.values())
    # with the levels that classify gives, they are what the routine tables declare of the cohort
    truth = model.tabulate(table, model.routine(table), cohort=f"{cohort} synthetic")
    declared = truth.populations["all"].variables
    assert declared == levels and list(declared) == rows


def test_routine_tables_follow_the_rule():
    assert model.STRATIFIERS == ("sex", "stage_dx", "institution", "liver_mets", "race_ethnicity")
    assert model.LEFT_OUT == ("cohort", "record_id", "ca_seq", "mets_liver") and model.MOST == 12
    table = analytic()
    tables = model.routine(table)
    # each row variable is crossed with every stratifier other than itself, in the order of the
    # stratifiers; two stratifiers get one table, with the one that comes first in the table as its rows
    crossed = [
        ("institution", "sex"),
        ("institution", "stage_dx"),
        ("institution", "liver_mets"),
        ("institution", "race_ethnicity"),
        ("sex", "stage_dx"),
        ("sex", "liver_mets"),
        ("sex", "race_ethnicity"),
        ("race_ethnicity", "stage_dx"),
        ("race_ethnicity", "liver_mets"),
        ("stage_dx", "liver_mets"),
        *[(row, column) for row in ("twelve", "twelve_or_none") for column in model.STRATIFIERS],
    ]
    expected = {name: release.Table("all", name) for name in ROWS}
    expected |= {f"{row}_by_{column}": release.Table("all", row, column) for row, column in crossed}
    assert tables == expected and list(tables) == list(expected) and len(tables) == 7 + 10 + 2 * 5
    # the layouts are counted like any others
    truth = model.tabulate(table, tables, cohort="TEST v1")
    assert truth.counts["all"] == 26 and list(truth.tables) == list(expected)
    variables = truth.populations["all"].variables
    assert variables["institution"] == SITE and variables["liver_mets"] == ("False", "True")
    assert variables["stage_dx"] == ("Stage IV", "Missing") and len(variables["twelve_or_none"]) == 13
    assert truth.counts[cell("all", institution="C")] == 8
    assert truth.counts[cell("all", stage_dx="Missing")] == 7
    assert truth.counts[cell("all", twelve_or_none="Missing")] == 2
    assert truth.counts[cell("all", institution="A", liver_mets="True")] == 2  # patients 0 and 15
    # the population can be named
    assert model.routine(table, population="everyone")["sex"] == release.Table("everyone", "sex")


def test_a_stratifier_is_used_only_when_it_is_a_row_variable():
    def used(table: pd.DataFrame, **options) -> tuple[list[str], list[str]]:
        tables = model.routine(table, **options)
        rows = [layout.rows for layout in tables.values() if layout.columns is None]
        columns = [layout.columns for layout in tables.values() if layout.columns is not None]
        return rows, sorted(set(columns))

    assert used(analytic()) == (ROWS, sorted(model.STRATIFIERS))
    # one sex in the cohort: sex is no row variable, and nothing is crossed with it
    rows, columns = used(analytic().assign(sex="Male"))
    assert "sex" not in rows and columns == ["institution", "liver_mets", "race_ethnicity", "stage_dx"]
    assert len(model.routine(analytic().assign(sex="Male"))) == 6 + 6 + 2 * 4
    # the same holds for a stratifier that is missing for every patient, and for one that is not a column
    unknown = analytic().assign(race_ethnicity=None)
    assert used(unknown)[1] == ["institution", "liver_mets", "sex", "stage_dx"]
    elsewhere = analytic().drop(columns="institution")
    assert used(elsewhere)[1] == ["liver_mets", "race_ethnicity", "sex", "stage_dx"]
    # other stratifiers, other columns left out and another bound can be given
    rows, columns = used(analytic(), stratifiers=("twelve",))
    assert rows == ROWS and columns == ["twelve"]
    assert len(model.routine(analytic(), stratifiers=("twelve",))) == 7 + 6
    rows, _ = used(analytic(), without=())
    assert rows == ["ca_seq", *ROWS[:5], "mets_liver", *ROWS[5:]]
    rows, _ = used(analytic(), most=13)
    assert rows == [*ROWS[:6], "thirteen", "twelve_or_none"]
    assert used(analytic(), most=11)[0] == ROWS[:5]
    # a table without a row variable has no routine tables
    assert model.routine(analytic()[["cohort", "record_id", "age_dx_years", "mets_bone"]]) == {}


def test_columns_that_cannot_make_routine_tables_are_refused():
    # a row variable with a value that cannot be a level
    odd = analytic()
    odd.loc[3, "institution"] = "A=B"
    with pytest.raises(ValueError, match="institution"):
        model.routine(odd)
    # a column with too many values is not looked at any further
    odd = analytic()
    odd.loc[3, "thirteen"] = "A=B"
    assert list(model.routine(odd)) == list(model.routine(analytic()))
    # the name of a row variable has to do as the name of a variable
    with pytest.raises(ValueError, match="6 mo"):
        model.routine(analytic().rename(columns={"twelve": "6 mo"}))
    # two tables cannot have one name, and the name of a table is in lower case
    with pytest.raises(ValueError):
        model.routine(analytic().assign(SEX=lambda table: table["sex"]))
    renamed = model.routine(analytic().rename(columns={"twelve": "KRASsy"}))
    assert renamed["krassy"] == release.Table("all", "KRASsy")
    assert renamed["krassy_by_sex"] == release.Table("all", "KRASsy", "sex")


@pytest.mark.parametrize("cohort", COHORTS)
def test_routine_tables_of_a_synthetic_cohort(cohort):
    data = harmonize.harmonize(synthetic.generate(cohort, n_patients=200, seed=3))
    table = aggregate.first_index_cancers(aggregate.analytic_table(data))
    tables = model.routine(table)
    truth = model.tabulate(table, tables, cohort=f"{cohort} synthetic")
    model.check(truth)
    assert truth.counts["all"] == len(table) == 200 and truth.unit == "patient"
    rows = [layout.rows for layout in tables.values() if layout.columns is None]
    columns = {layout.columns for layout in tables.values() if layout.columns is not None}
    # no identifier, no continuous variable and no repeated flag is a row variable
    assert not set(rows) & {*model.LEFT_OUT, "age_dx_years", "follow_up_days"}
    # a stratifier is used when it has two levels or more
    used = [name for name in model.STRATIFIERS if len(model.classify(table[name])[0]) > 1]
    assert set(used) <= set(rows) and columns == set(used)
    if cohort == "Prostate":  # the synthetic prostate cohort holds men only, so sex has one level
        assert "sex" not in rows and "sex" not in columns
    assert len(tables) == len(rows) + (len(rows) - len(used)) * len(used) + len(used) * (len(used) - 1) // 2
    variables = truth.populations["all"].variables
    assert list(variables) == rows and all(2 <= len(levels) <= 13 for levels in variables.values())
    # the same cohort gives the same tables again
    assert model.tabulate(table, model.routine(table), cohort=f"{cohort} synthetic") == truth


# ----------------------------------------------------------------------------- the smallest level
def test_the_smallest_level_has_the_fewest_patients():
    table = patients()
    assert model.smallest(table["site"]) == "C"  # two patients, against five and five
    # of levels with equally few patients, the first in the order of the levels
    assert model.smallest(pd.Series(["b", "a", "b", "a", "c", "c", "c"])) == "a"
    assert model.smallest(pd.Series(["b", "B", "b", "B"])) == "B"
    assert model.smallest(pd.Series([10, 2, 10, 2, 33, 33])) == "2"
    # patients without a value are not a level to choose
    assert model.smallest(pd.Series(["a", None, "b", "b", "a", "a"], dtype=object)) == "b"
    assert model.smallest(pd.Series(["a", "", "a"])) == "a"
    with pytest.raises(ValueError):
        model.smallest(pd.Series([None, ""], dtype=object))
    # the patients outside the smallest site form a part, and the differences are the counts of that site
    outside = [level != "C" for level in model.classify(table["site"])[1]]
    truth = model.tabulate(
        table,
        {"sex": release.Table("all", "sex"), "sex_rest": release.Table("rest", "sex")},
        cohort="TEST v1",
        parts={"rest": ("Patients outside one site", outside)},
    )
    assert truth.tables["sex_rest"] == one_way("rest", "sex", SEX, [6, 4, 10])
    assert truth.counts[cell("all", sex="Female")] - truth.counts[cell("rest", sex="Female")] == 1

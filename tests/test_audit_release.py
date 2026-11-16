"""Aggregate releases on disk and their audit, on constructed releases only.

A release is a folder: a public log and one file per table. The tests write such folders through the
package and by hand, read them back, and compare what the audit finds with what the constructed numbers
allow. No cohort, synthetic or real, is read.

The keys of the counts are built here (:func:`cell`) and not by the package, so that the tests also say
what a key is.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from geniekit import cli
from geniekit.aggregate import audit, release

pytest.importorskip("scipy.optimize", reason="the audit solves integer programs with SciPy")

SEX = ("Female", "Male")
STAGE = ("I", "II", "III", "IV")
AB = ("a", "b")


# ----------------------------------------------------------------------------- constructed releases
def cell(population: str, **terms: str) -> str:
    """The key of a count: the population, then its variable=level terms in the order of the names."""
    if not terms:
        return population
    return population + "|" + "&".join(f"{name}={level}" for name, level in sorted(terms.items()))


def one_way(population: str, variable: str, levels: tuple[str, ...], printed: list) -> release.Table:
    """A one-way table from the numbers it prints, the total last. None stands for a hidden count."""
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
    """A two-way table from the lines it prints: each line ends with its margin, and the totals come last."""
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


def patients() -> dict[str, release.Population]:
    return {"all": release.Population("All patients", {"sex": SEX, "stage": STAGE})}


def make(tables: dict, populations: dict | None = None, **settings) -> release.Release:
    """A release of the test cohort; unless said otherwise, small counts are hidden and k is 5."""
    settings = {
        "cohort": "TEST v1",
        "unit": "patient",
        "policy": "primary",
        "k": 5,
        "hidden": (1, 4),
    } | settings
    return release.Release(
        populations=patients() if populations is None else populations, tables=tables, **settings
    )


def example() -> release.Release:
    """Sex, and sex by stage, of 720 patients. Hidden: the 3 women at stage I and the 2 men at stage III."""
    by_stage = two_way(
        "all",
        "sex",
        SEX,
        "stage",
        STAGE,
        [[None, 40, 51, 300, 394], [6, 38, None, 280, 326], [9, 78, 53, 580, 720]],
    )
    return make({"sex": one_way("all", "sex", SEX, [394, 326, 720]), "sex_by_stage": by_stage})


def two_levels(printed: list, **settings) -> release.Release:
    """One table of a variable with the levels a and b."""
    populations = {"all": release.Population("All patients", {"v": AB})}
    return make({"v": one_way("all", "v", AB, printed)}, populations, **settings)


def rounded(printed: list) -> release.Release:
    """Counts from 1 to 7 are hidden and every other count is rounded to a multiple of 5."""
    return two_levels(printed, policy="round-independent", hidden=(1, 7), rounding=(5, 7))


def nested() -> tuple[release.Release, release.Release]:
    """Sex of 100 patients, and sex of the 95 of them who are outside one institution."""
    whole = {"all": release.Population("All patients", {"sex": SEX})}
    parts = {**whole, "rest": release.Population("Patients outside one institution", {"sex": SEX}, "all")}
    first = make({"sex": one_way("all", "sex", SEX, [40, 60, 100])}, whole)
    second = make({"sex_rest": one_way("rest", "sex", SEX, [37, 58, 95])}, parts)
    return first, second


def findings(report: release.Audit) -> dict:
    return dict(report.result.findings)


# ----------------------------------------------------------------------------- keys and files
def test_keys_are_canonical():
    assert release.key("all") == "all" == cell("all")
    assert release.key("all", sex="Female") == "all|sex=Female"
    assert release.key("all", stage="IV", sex="Female") == "all|sex=Female&stage=IV"
    assert release.key("all", sex="Female", stage="IV") == cell("all", stage="IV", sex="Female")


def test_a_release_is_a_log_and_one_file_per_table(tmp_path):
    folder = tmp_path / "release"
    release.write(example(), folder)
    names = sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*"))
    assert names == ["release.json", "tables", "tables/sex.csv", "tables/sex_by_stage.csv"]
    assert (folder / "tables" / "sex.csv").read_bytes() == b"sex,count\nFemale,394\nMale,326\ntotal,720\n"
    assert (folder / "tables" / "sex_by_stage.csv").read_bytes() == (
        b"sex,I,II,III,IV,total\nFemale,[c],40,51,300,394\nMale,6,38,[c],280,326\ntotal,9,78,53,580,720\n"
    )
    # the log declares what is counted and how to read it; it gives no reason for hiding and no table size
    assert json.loads((folder / "release.json").read_text(encoding="utf-8")) == {
        "format": "geniekit-release/1",
        "cohort": "TEST v1",
        "unit": "patient",
        "policy": "primary",
        "k": 5,
        "marker": "[c]",
        "hidden": {"lower": 1, "upper": 4},
        "shown": {"rule": "exact"},
        "populations": {
            "all": {"label": "All patients", "variables": {"sex": list(SEX), "stage": list(STAGE)}},
        },
        "tables": {
            "sex": {"population": "all", "rows": "sex"},
            "sex_by_stage": {"population": "all", "rows": "sex", "columns": "stage"},
        },
    }
    raw = (folder / "release.json").read_bytes()
    assert raw.endswith(b"\n") and b"\r" not in raw
    assert release.read(folder) == example() and release.read(str(folder)) == example()
    with pytest.raises(FileExistsError):
        release.write(example(), folder)  # a release is written to a new or empty folder


def test_a_release_written_by_hand_is_read(tmp_path):
    log = {
        "format": "geniekit-release/1",
        "cohort": "TEST v1",
        "unit": "patient",
        "policy": "round-independent",
        "k": 5,
        "marker": "[c]",
        "hidden": {"lower": 1, "upper": 7},
        "shown": {"rule": "rounded", "base": 5, "limit": 7},
        "populations": {
            "all": {"label": "All patients", "variables": {"sex": ["Female", "Male"]}},
            "rest": {
                "label": "Patients outside one institution",
                "subset_of": "all",
                "variables": {"sex": list(SEX)},
            },
        },
        "tables": {"sex-of-the-rest": {"population": "rest", "rows": "sex"}},
    }
    folder = tmp_path / "by hand"
    (folder / "tables").mkdir(parents=True)
    (folder / "release.json").write_text(json.dumps(log), encoding="utf-8")
    # the line ends of another system are read as well
    (folder / "tables" / "sex-of-the-rest.csv").write_bytes(
        b"sex,count\r\nFemale,[c]\r\nMale,45\r\ntotal,45\r\n"
    )
    got = release.read(folder)
    assert got.policy == "round-independent" and got.k == 5 and got.unit == "patient" and got.marker == "[c]"
    assert got.hidden == (1, 7) and got.rounding == (5, 7)
    assert list(got.populations) == ["all", "rest"] and got.populations["all"].subset_of is None
    assert got.populations["rest"] == release.Population(
        "Patients outside one institution", {"sex": SEX}, "all"
    )
    assert got.tables == {"sex-of-the-rest": one_way("rest", "sex", SEX, [None, 45, 45])}
    # a hidden count may have no upper bound, and a shown count may be exact
    log["hidden"], log["shown"] = {"lower": 1, "upper": None}, {"rule": "exact"}
    (folder / "release.json").write_text(json.dumps(log), encoding="utf-8")
    got = release.read(folder)
    assert got.hidden == (1, None) and got.rounding is None


# ----------------------------------------------------------------------------- strict reading
def in_log(change) -> object:
    def apply(folder: Path) -> None:
        path = folder / "release.json"
        log = json.loads(path.read_text(encoding="utf-8"))
        change(log)
        path.write_text(json.dumps(log), encoding="utf-8")

    return apply


def in_file(name: str, old: str, new: str) -> object:
    def apply(folder: Path) -> None:
        path = folder / name
        text = path.read_text(encoding="utf-8")
        assert text.count(old) == 1, (name, old)
        path.write_bytes(text.replace(old, new).encode("utf-8"))

    return apply


def with_population(name: str, **entry) -> object:
    return in_log(lambda log: log["populations"].update({name: {"label": "More", "variables": {}} | entry}))


def circle(log: dict) -> None:
    log["populations"]["one"] = {"label": "One", "subset_of": "two", "variables": {}}
    log["populations"]["two"] = {"label": "Two", "subset_of": "one", "variables": {}}


def renamed_table(log: dict) -> None:
    log["tables"]["Sex"] = log["tables"].pop("sex")


BROKEN = {
    "a file that the log does not declare": lambda folder: (folder / "notes.txt").write_text("see below"),
    "a table file that the log does not declare": lambda folder: (folder / "tables" / "age.csv").write_text(
        "a"
    ),
    "a folder of statistics": lambda folder: (folder / "statistics").mkdir(),
    "a declared table without its file": lambda folder: (folder / "tables" / "sex.csv").unlink(),
    "a table file that is a folder": lambda folder: (
        (folder / "tables" / "sex.csv").unlink(),
        (folder / "tables" / "sex.csv").mkdir(),
    ),
    "a log that is not JSON": lambda folder: (folder / "release.json").write_text("{"),
    "a log that is a list": lambda folder: (folder / "release.json").write_text("[]"),
    "a field stated twice": in_file("release.json", '"k": 5,', '"k": 5, "k": 5,'),
    "a size of the release": in_log(lambda log: log.update(n=720)),
    "a size of a table": in_log(lambda log: log["tables"]["sex"].update(n=720)),
    "a reason for hiding": in_log(lambda log: log["tables"]["sex_by_stage"].update(suppressed=["primary"])),
    "a missing field": in_log(lambda log: log.pop("unit")),
    "another format": in_log(lambda log: log.update(format="geniekit-release/2")),
    "an empty cohort": in_log(lambda log: log.update(cohort="")),
    "a threshold below 3": in_log(lambda log: log.update(k=2)),
    "a threshold that is not an integer": in_log(lambda log: log.update(k=5.5)),
    "a threshold that is a truth value": in_log(lambda log: log.update(k=True)),
    "a marker that reads as a count": in_log(lambda log: log.update(marker="0")),
    "a marker that is not a text": in_log(lambda log: log.update(marker=5)),
    "bounds of a hidden count the wrong way round": in_log(
        lambda log: log.update(hidden={"lower": 4, "upper": 1})
    ),
    "bounds of a hidden count without an upper one": in_log(lambda log: log.update(hidden={"lower": 1})),
    "a negative bound": in_log(lambda log: log.update(hidden={"lower": -1, "upper": None})),
    "an unknown rule for shown counts": in_log(lambda log: log.update(shown={"rule": "noise"})),
    "exact counts with a base": in_log(lambda log: log.update(shown={"rule": "exact", "base": 5})),
    "rounding without a limit": in_log(lambda log: log.update(shown={"rule": "rounded", "base": 5})),
    "rounding to a base of 1": in_log(
        lambda log: log.update(shown={"rule": "rounded", "base": 1, "limit": 7})
    ),
    "no cohort population": in_log(lambda log: log["populations"]["all"].update(subset_of="all")),
    "two cohort populations": with_population("other"),
    "a part of an undeclared population": with_population("rest", subset_of="nowhere"),
    "populations in a circle": in_log(circle),
    "a population name with a hyphen": with_population("the-rest", subset_of="all"),
    "a population without a label": in_log(lambda log: log["populations"]["all"].pop("label")),
    "a variable without levels": in_log(lambda log: log["populations"]["all"]["variables"].update(age=[])),
    "levels that are one text": in_log(lambda log: log["populations"]["all"]["variables"].update(age="old")),
    "a level listed twice": in_log(
        lambda log: log["populations"]["all"]["variables"].update(age=["old", "old"])
    ),
    "a level with a reserved character": in_log(
        lambda log: log["populations"]["all"]["variables"].update(age=["old", "young|old"])
    ),
    "a part that lists other levels": with_population(
        "rest", subset_of="all", variables={"sex": ["Male", "Female"]}
    ),
    "a table of an undeclared population": in_log(
        lambda log: log["tables"]["sex"].update(population="nobody")
    ),
    "a table by an undeclared variable": in_log(lambda log: log["tables"]["sex"].update(rows="age")),
    "a variable crossed with itself": in_log(lambda log: log["tables"]["sex_by_stage"].update(columns="sex")),
    "a table name with a capital letter": in_log(renamed_table),
    "no tables": in_log(lambda log: log.update(tables={})),
    "a first line with another name": in_file("tables/sex.csv", "sex,count", "sex,n"),
    "a label in other letters": in_file("tables/sex.csv", "Male,", "male,"),
    "lines in another order": in_file("tables/sex.csv", "Female,394\nMale,326\n", "Male,326\nFemale,394\n"),
    "a missing line": in_file("tables/sex.csv", "Male,326\n", ""),
    "a further line": in_file("tables/sex.csv", "total,720\n", "total,720\nOther,0\n"),
    "an empty line": in_file("tables/sex.csv", "Male,326\n", "Male,326\n\n"),
    "a further column": in_file("tables/sex.csv", "Female,394", "Female,394,1"),
    "a missing count": in_file("tables/sex_by_stage.csv", "Male,6,38,", "Male,6,"),
    "a byte order mark": in_file("tables/sex.csv", "sex,count", chr(0xFEFF) + "sex,count"),
    **{
        f"a cell that reads {text!r}": in_file("tables/sex.csv", "Female,394", f"Female,{text}")
        for text in ("-1", "+4", "3.0", " 3", "", "c", "[C]", "007", "1e2", "NaN")
    },
}


@pytest.mark.parametrize("what", BROKEN)
def test_a_release_that_does_not_follow_the_format_is_refused(what, tmp_path):
    folder = tmp_path / "release"
    release.write(example(), folder)
    assert release.read(folder) == example()
    BROKEN[what](folder)
    with pytest.raises(release.FormatError):
        release.read(folder)
    with pytest.raises(release.FormatError):
        release.audit(folder)


def test_a_folder_that_is_not_there_is_refused(tmp_path):
    with pytest.raises(release.FormatError):
        release.read(tmp_path / "nowhere")
    (tmp_path / "file").write_text("a file")
    with pytest.raises(release.FormatError):
        release.read(tmp_path / "file")


def test_a_release_in_memory_is_held_to_the_format(tmp_path):
    release.check(example())
    table = example().tables["sex"]

    def with_counts(**changes) -> release.Release:
        counts = {**table.counts, **changes}
        return make({"sex": release.Table("all", "sex", None, counts)})

    release.check(with_counts())
    missing = {key: value for key, value in table.counts.items() if key != "all"}
    wrong = [
        with_counts(**{"all|sex=Other": 0}),  # a count that the layout does not hold
        make({"sex": release.Table("all", "sex", None, missing)}),  # a count of the layout is missing
        with_counts(**{"all": -1}),
        with_counts(**{"all": 720.0}),
        with_counts(**{"all": True}),
        with_counts(**{"all": "720"}),
        make(
            {"sex": table}, {"all": release.Population("All patients", {"sex": "FM"})}
        ),  # one text as levels
        make({"sex": release.Table("all", "sex", "sex", table.counts)}),  # a variable crossed with itself
        make({"Sex": table}),  # the name of a table is the name of its file, in lower case
        make({"../sex": table}),
        make({"sex": table}, k=2),
        make({"sex": table}, hidden=(4, 1)),
        make({"sex": table}, marker="12"),
        rounded([7, 40, 45]),  # under rounding to 5, a shown 7 is not a rounded count
    ]
    for bad in wrong:
        with pytest.raises(release.FormatError):
            release.check(bad)
        with pytest.raises(release.FormatError):
            release.write(bad, tmp_path / "release")
        with pytest.raises(release.FormatError):
            release.audit(bad)
    assert not (tmp_path / "release").exists()  # nothing is written of a release that is refused
    # levels given as lists are taken as they are meant
    listed = make({"sex": table}, {"all": release.Population("All patients", {"sex": list(SEX)})})
    assert listed == make({"sex": table}, {"all": release.Population("All patients", {"sex": SEX})})


# ----------------------------------------------------------------------------- what the reader is told
def test_the_reader_of_a_release_is_told_every_count_and_every_sum():
    held = release.reader(example())
    assert held.keys[0] == "all" and len(held.keys) == 15  # the population, 6 margins and 8 cells
    assert held.bounds("all") == (720, 720) and held.bounds(cell("all", sex="Female")) == (394, 394)
    assert held.bounds(cell("all", stage="III")) == (53, 53)
    assert held.bounds(cell("all", sex="Female", stage="I")) == (1, 4)  # hidden: the bounds of the log
    assert held.bounds(cell("all", sex="Male", stage="IV")) == (280, 280)
    report = release.audit(example())
    women, men = (
        report.result[cell("all", sex="Female", stage="I")],
        report.result[cell("all", sex="Male", stage="III")],
    )
    # each hidden count is the only one hidden in its line, so the margin gives it away
    assert women.sensitive == {3} and audit.outcome(women, true=3, k=5) == "exact"
    assert men.sensitive == {2} and audit.outcome(men, true=2, k=5) == "exact"
    assert report.result.failing == (
        cell("all", sex="Female", stage="I"),
        cell("all", sex="Male", stage="III"),
    )
    assert report.passes is False and report.verdict == "fail" and report.exit_code == 1
    assert report.k == 5 and report.releases == 1 and report.cohort_size is None
    # without the hidden counts' table nothing is hidden, and nothing fails
    alone = release.audit(make({"sex": example().tables["sex"]}))
    assert (
        alone.passes is True and alone.verdict == "pass" and alone.exit_code == 0 and alone.result.solves == 0
    )


def test_a_two_way_table_is_read_as_cells_that_sum_to_both_margins():
    # row totals 22 and 18, column totals 20 and 20, every cell hidden and at least 1
    populations = {"all": release.Population("All patients", {"r": AB, "c": AB})}
    table = two_way("all", "r", AB, "c", AB, [[None, None, 22], [None, None, 18], [20, 20, 40]])
    report = release.audit(
        make({"r_by_c": table}, populations, policy="audited-suppression", hidden=(1, None))
    )
    for column in AB:
        assert report.result[cell("all", r="a", c=column)].sensitive == {3, 4}  # the first line: 3 to 19
        assert report.result[cell("all", r="b", c=column)].sensitive == {1, 2, 3, 4}  # the second: 1 to 17
    assert report.result.failing == (cell("all", r="a", c="a"), cell("all", r="a", c="b"))
    complete = release.audit(make({"r_by_c": table}, populations, hidden=(1, None)), values="all")
    assert complete.result[cell("all", r="a", c="a")].feasible == set(range(3, 20))


def test_the_margins_of_a_two_way_table_sum_to_the_population():
    # 40 patients, 37 at level b of each variable; an outside tool hid every other count
    populations = {"all": release.Population("All patients", {"r": AB, "c": AB})}
    table = two_way("all", "r", AB, "c", AB, [[None, None, None], [None, None, 37], [None, 37, 40]])
    report = release.audit(make({"r_by_c": table}, populations, policy="sdctable", hidden=(0, None)))
    assert report.result[cell("all", r="a")].sensitive == {3} == report.result[cell("all", c="a")].sensitive
    assert (
        report.result[cell("all", r="a")].zero is False and report.result[cell("all", c="a")].above is False
    )
    assert report.result[cell("all", r="a", c="a")].sensitive == {1, 2, 3} and report.passes is False


def test_a_margin_hidden_in_one_table_and_shown_in_another_gives_a_count_away():
    # 3 and 17 patients at the two levels of v. Each table is protected on its own by an outside tool.
    populations = {"all": release.Population("All patients", {"v": ("1", "2"), "w": ("x", "y")})}
    alone = one_way("all", "v", ("1", "2"), [None, None, 20])
    crossed = two_way(
        "all", "v", ("1", "2"), "w", ("x", "y"), [[None, None, None], [9, 8, 17], [None, None, 20]]
    )
    settings = {"policy": "sdctable", "hidden": (0, None)}
    assert release.audit(make({"v": alone}, populations, **settings)).passes is True
    report = release.audit(make({"v": alone, "v_by_w": crossed}, populations, **settings))
    small = report.result[cell("all", v="1")]
    assert small.sensitive == {3} and audit.outcome(small, true=3, k=5) == "exact" and report.passes is False
    # the order of the tables does not matter
    again = release.audit(make({"v_by_w": crossed, "v": alone}, populations, **settings))
    assert again.result[cell("all", v="1")].sensitive == {3}


def test_tables_that_print_one_count_differently_cannot_both_be_true():
    populations = {"all": release.Population("All patients", {"v": AB, "w": AB})}
    by_v, by_w = one_way("all", "v", AB, [30, 40, 70]), one_way("all", "w", AB, [35, 36, 71])
    report = release.audit(make({"v": by_v, "w": by_w}, populations))
    assert report.result.consistent is False and report.passes is False and report.exit_code == 1


# ----------------------------------------------------------------------------- rounding
def test_a_rounded_count_stands_for_the_counts_that_round_to_it():
    held = release.reader(rounded([None, 45, 45]))
    assert held.bounds("all|v=a") == (1, 7) and held.bounds("all|v=b") == (43, 47) == held.bounds("all")
    # 10 stands for 8 to 12 and not for 3 to 7, which are hidden; a zero is never hidden, so 0 stands for 0
    held = release.reader(rounded([0, 10, 10]))
    assert held.bounds("all|v=a") == (0, 0) and held.bounds("all|v=b") == (8, 12)
    # base 10 with halves up, and counts up to 14 hidden: 20 stands for 15 to 24, 100 for 95 to 104
    tens = two_levels([20, 100, 120], policy="round-independent", k=11, hidden=(1, 14), rounding=(10, 14))
    held = release.reader(tens)
    assert held.bounds("all|v=a") == (15, 24) and held.bounds("all|v=b") == (95, 104)
    assert held.bounds("all") == (115, 124)


def test_rounding_beside_a_published_cohort_size():
    # 44 patients, 1 and 43: the 1 is hidden, the 43 is printed as 45 and the total of 44 as 45
    one_and_many = rounded([None, 45, 45])
    unaware = release.audit(one_and_many)
    assert unaware.result["all|v=a"].sensitive == {1, 2, 3, 4} and unaware.passes is True
    aware = release.audit(one_and_many, cohort_size=44)
    small = aware.result["all|v=a"]
    assert small.sensitive == {1} and small.zero is False and small.above is False
    assert audit.outcome(small, true=1, k=5) == "exact" and aware.passes is False and aware.cohort_size == 44
    # 43 patients, 3 and 40: every value from 1 to 4 stays possible
    assert release.audit(rounded([None, 40, 45]), cohort_size=43).result["all|v=a"].sensitive == {1, 2, 3, 4}


def test_a_printed_count_that_its_own_rule_would_have_hidden_cannot_be_true():
    # under this rule 3 to 7 are hidden, so no count is printed as 5
    report = release.audit(rounded([5, 40, 45]))
    assert report.result.consistent is False and report.passes is False and report.exit_code == 1
    assert release.audit(rounded([10, 40, 50])).result.consistent is True


# ----------------------------------------------------------------------------- nested populations
def test_two_nested_releases_are_held_together_through_differences():
    first, second = nested()
    assert release.audit(first).passes is True and release.audit(second).passes is True
    together = release.audit(first, second)
    result = together.result
    assert result["all-rest|sex=Female"].sensitive == {3} and result["all-rest|sex=Male"].sensitive == {2}
    assert audit.outcome(result["all-rest|sex=Female"], true=3, k=5) == "exact"
    assert result["all-rest"].sensitive == frozenset() and result["all-rest"].above is True  # 5 patients
    assert result.failing == ("all-rest|sex=Female", "all-rest|sex=Male")
    assert together.passes is False and together.releases == 2
    assert findings(release.audit(second, first)).keys() == findings(together).keys()
    assert release.audit(second, first).result.failing == result.failing


def test_nesting_inside_one_release_is_judged_in_the_same_way():
    first, second = nested()
    report = release.audit(make({**first.tables, **second.tables}, second.populations))
    assert report.result.failing == ("all-rest|sex=Female", "all-rest|sex=Male") and report.releases == 1
    assert report.result["all-rest"].above is True


def test_a_difference_stays_open_when_the_part_is_hidden_and_the_size_of_the_part_gives_way():
    first, second = nested()
    hidden = make(
        {"sex_rest": one_way("rest", "sex", SEX, [None, None, None])},
        second.populations,
        policy="audited-suppression",
        hidden=(1, None),
    )
    report = release.audit(first, hidden)
    women = report.result["all-rest|sex=Female"]
    assert women.sensitive == {1, 2, 3, 4} and women.zero is True and women.above is True
    assert audit.outcome(women, true=3, k=5) == "protected"
    # the pair still fails, on the hidden size of the part: two counts of at least 1 sum to it, which rules
    # out 1 and leaves 2, 3 and 4
    assert report.result["rest"].sensitive == {2, 3, 4} and report.result.failing == ("rest",)


def test_a_population_between_two_others_is_compared_with_both():
    sex = {"sex": SEX}
    populations = {
        "all": release.Population("All patients", sex),
        "treated": release.Population("Treated patients", sex, "all"),
        "second_line": release.Population("Patients with a second line", sex, "treated"),
    }
    tables = {
        "all": one_way("all", "sex", SEX, [40, 60, 100]),
        "treated": one_way("treated", "sex", SEX, [38, 50, 88]),
        "second": one_way("second_line", "sex", SEX, [36, 30, 66]),
    }
    report = release.audit(make(tables, populations))
    # 40 less 38, 38 less 36 and 40 less 36: three small counts of women, and none of men
    assert report.result.failing == (
        "all-treated|sex=Female",
        "treated-second_line|sex=Female",
        "all-second_line|sex=Female",
    )
    assert report.result["all-second_line|sex=Female"].sensitive == {4}


def test_releases_that_do_not_fit_together_are_refused():
    first, second = nested()
    assert release.audit(first, second, k=5).k == 5
    fits = [
        make(second.tables, second.populations, cohort="OTHER v1"),
        make(second.tables, second.populations, unit="index cancer"),
        make(second.tables, {**second.populations, "all": release.Population("Everyone", {"sex": SEX})}),
        make(  # the cohort with another list of levels of sex than the first release gives
            {"sex_rest": one_way("rest", "sex", (*SEX, "missing"), [37, 58, 0, 95])},
            {
                "all": release.Population("All patients", {"sex": (*SEX, "missing")}),
                "rest": release.Population(
                    "Patients outside one institution", {"sex": (*SEX, "missing")}, "all"
                ),
            },
        ),
    ]
    for other in fits:
        release.check(other)  # each is a release in its own right
        with pytest.raises(release.FormatError):
            release.audit(first, other)
    # releases with different thresholds are audited at one that is given
    eleven = make(second.tables, second.populations, k=11, hidden=(1, 10))
    with pytest.raises(ValueError, match="k must be given"):
        release.audit(first, eleven)
    assert release.audit(first, eleven, k=11).k == 11
    with pytest.raises(ValueError):
        release.audit()
    with pytest.raises(ValueError):
        release.reader()
    # a second release may declare variables of the cohort that the first does not use
    wider = make({"stage": one_way("all", "stage", STAGE, [9, 78, 53, 580, 720])})
    narrow = make({"sex": example().tables["sex"]}, {"all": release.Population("All patients", {"sex": SEX})})
    assert release.audit(narrow, wider).passes is True


# ----------------------------------------------------------------------------- cohort size and options
def test_the_published_cohort_size_is_a_statement_about_the_cohort():
    # the total is hidden together with the one small level
    hidden = two_levels([None, 30, None], policy="audited-suppression", hidden=(1, None))
    assert release.audit(hidden).passes is True
    aware = release.audit(hidden, cohort_size=33)
    assert aware.result["all|v=a"].sensitive == {3} and aware.passes is False
    # a size that the release contradicts leaves no counts that fit
    contradicted = release.audit(example(), cohort_size=721)
    assert contradicted.result.consistent is False and contradicted.passes is False
    # in a release of a part, the size is that of the cohort and not of the part
    _, second = nested()
    held = release.reader(second, cohort_size=100)
    assert held.bounds("all") == (100, 100) and held.bounds("rest") == (95, 95)
    assert release.audit(second, cohort_size=100).result["all-rest"].above is True
    for size in (100.0, "100", True):
        with pytest.raises(TypeError):
            release.audit(second, cohort_size=size)


def test_the_threshold_is_the_declared_one_unless_another_is_given():
    assert release.audit(example()).k == 5
    at_eleven = release.audit(example(), k=11)
    assert at_eleven.k == 11
    # 6 men at stage I and 9 patients at stage I are shown, and at k = 11 both are small counts
    assert {cell("all", sex="Male", stage="I"), cell("all", stage="I")} <= set(at_eleven.result.failing)
    with pytest.raises(ValueError):
        release.audit(example(), k=2)


def test_the_options_of_the_reader_are_passed_on():
    plain, without = release.audit(example()), release.audit(example(), arithmetic=False)
    assert plain.result.arithmetic is True and without.result.arithmetic is False
    assert findings(without) == findings(plain) and without.result.solves > plain.result.solves

    def stuck(program, time_limit):
        return audit.LIMIT, None

    unsettled = release.audit(example(), solver=stuck)
    assert unsettled.passes is None and unsettled.verdict == "unsettled" and unsettled.exit_code == 2
    assert unsettled.result.unsettled > 0
    assert release.audit(example(), values="all").result.values == "all"
    limits = []

    def recording(program, time_limit):
        limits.append(time_limit)
        return audit.highs(program, time_limit)

    release.audit(example(), time_limit=2.5, solver=recording)
    assert set(limits) == {2.5}


def test_the_audit_of_a_folder_is_the_audit_of_the_release_in_it(tmp_path):
    first, second = nested()
    release.write(first, tmp_path / "first")
    release.write(second, tmp_path / "second")
    release.write(example(), tmp_path / "example")
    assert findings(release.audit(tmp_path / "example")) == findings(release.audit(example()))
    assert findings(release.audit(str(tmp_path / "first"), tmp_path / "second")) == findings(
        release.audit(first, second)
    )
    assert findings(release.audit(tmp_path / "first", second)) == findings(release.audit(first, second))


def test_the_summary_names_the_verdict_and_the_counts_that_fail():
    text = release.audit(example(), cohort_size=720).summary()
    assert text.splitlines()[0] == "verdict: fail" and "k = 5" in text and "720" in text
    assert cell("all", sex="Female", stage="I") in text and cell("all", sex="Male", stage="III") in text
    assert cell("all", sex="Female", stage="II") not in text
    passing = release.audit(make({"sex": example().tables["sex"]})).summary()
    assert passing.splitlines()[0] == "verdict: pass" and "fail" not in passing
    assert "contradict" in release.audit(example(), cohort_size=721).summary()


# ----------------------------------------------------------------------------- the command
def test_the_command_gives_the_verdict_as_its_exit_code(tmp_path, capsys):
    release.write(example(), tmp_path / "failing")
    release.write(make({"sex": example().tables["sex"]}), tmp_path / "passing")
    assert cli.main(["audit", str(tmp_path / "passing")]) == 0
    assert capsys.readouterr().out.splitlines()[0] == "verdict: pass"
    assert cli.main(["audit", str(tmp_path / "failing")]) == 1
    out = capsys.readouterr().out
    assert out.splitlines()[0] == "verdict: fail" and cell("all", sex="Female", stage="I") in out
    # the threshold and the published cohort size are inputs of the audit
    assert cli.main(["audit", str(tmp_path / "passing"), "--k", "11"]) == 0
    assert "k = 11" in capsys.readouterr().out
    assert cli.main(["audit", str(tmp_path / "passing"), "--cohort-size", "720"]) == 0
    assert cli.main(["audit", str(tmp_path / "passing"), "--cohort-size", "721"]) == 1
    assert "contradict" in capsys.readouterr().out
    assert cli.main(["audit", str(tmp_path / "passing"), "--k", "2"]) == 2
    assert "error" in capsys.readouterr().err


def test_the_command_holds_two_folders_together(tmp_path, capsys):
    first, second = nested()
    release.write(first, tmp_path / "first")
    release.write(second, tmp_path / "second")
    assert cli.main(["audit", str(tmp_path / "first")]) == 0
    assert cli.main(["audit", str(tmp_path / "second"), "--cohort-size", "100"]) == 0
    capsys.readouterr()
    assert cli.main(["audit", str(tmp_path / "first"), str(tmp_path / "second")]) == 1
    out = capsys.readouterr().out
    assert "all-rest|sex=Female" in out and "2 releases" in out
    assert cli.main(["audit", *[str(tmp_path / "first")] * 3]) == 2
    assert "one or two" in capsys.readouterr().err


def test_the_command_does_not_pass_what_it_cannot_judge(tmp_path, capsys, monkeypatch):
    release.write(example(), tmp_path / "release")
    (tmp_path / "release" / "notes.txt").write_text("see below")
    assert cli.main(["audit", str(tmp_path / "release")]) == 2
    captured = capsys.readouterr()
    assert "malformed" in captured.err and "verdict" not in captured.out
    assert cli.main(["audit", str(tmp_path / "nowhere")]) == 2
    (tmp_path / "release" / "notes.txt").unlink()
    capsys.readouterr()
    # a solver that settles nothing
    monkeypatch.setattr(audit, "highs", lambda program, time_limit=None: (audit.LIMIT, None))
    assert cli.main(["audit", str(tmp_path / "release")]) == 2
    assert capsys.readouterr().out.splitlines()[0] == "verdict: unsettled"
    monkeypatch.undo()
    # without SciPy the command says what to install
    monkeypatch.setitem(sys.modules, "scipy.optimize", None)
    assert cli.main(["audit", str(tmp_path / "release")]) == 2
    assert "geniekit[audit]" in capsys.readouterr().err

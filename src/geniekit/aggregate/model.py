"""The true tables of a cohort, held in memory: what a release policy protects.

A release shows some counts and hides others. The true tables hold every count as it is. They are counted
from a table with one row per patient, they are never written to disk, and a policy turns them into a
:class:`geniekit.aggregate.release.Release`.

:func:`tabulate` counts one-way and two-way classifications of the cohort and of declared parts of it. A
part is given by its members, or it is a filtered population: the patients who have chosen levels of one
or more variables, which the truth then declares as the release format has it.
:func:`classify` says what the levels of a variable are: the values as text, in ascending order, with the
patients who have no value in a level of their own. :func:`row_variables` names the row variables of a table
of patients by a fixed rule, :func:`routine` lists the routine tables of these variables, and
:func:`smallest` names the level with the fewest patients. :func:`request` counts the one table that a
request names, of the cohort or of a filtered population that is named from its definition, and it refuses a
request that would bring in more cells of the cohort than its caller allows. :func:`check` refuses a truth
whose counts do not add up.

The populations and tables are those of the release format, so a truth and the release made from it share
their declarations and the keys of their counts. A truth can also hold statistics that are not functions
of counts, in the lines of the release format, each with the cells that it rests on. A truth is not a
release: nothing in the package writes one, and what is printed of one holds no count.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from numbers import Integral, Real
from typing import Any

import numpy as np
import pandas as pd

from . import release
from .release import FormatError, Population, Release, Statistics, Table

__all__ = [
    "LEFT_OUT",
    "MISSING",
    "MOST",
    "STRATIFIERS",
    "LimitError",
    "Truth",
    "check",
    "classify",
    "request",
    "routine",
    "row_variables",
    "smallest",
    "tabulate",
]

MISSING = "Missing"
STRATIFIERS = ("sex", "stage_dx", "institution", "liver_mets", "race_ethnicity")
LEFT_OUT = ("cohort", "record_id", "ca_seq", "mets_liver")
MOST = 12

_FILTERED = "filtered_"
_DIGITS = 12


# ----------------------------------------------------------------------------- the truth
@dataclass(frozen=True, repr=False)
class Truth:
    """The true tables of a cohort: its populations, and tables in which every count is exact.

    The populations and tables are those of :mod:`geniekit.aggregate.release`. ``unit`` says what a count
    counts. ``statistics`` holds the values that are not functions of counts, as files of statistics of the
    release format in which no line is withheld. A truth is held in memory only.
    """

    cohort: str
    unit: str
    populations: Mapping[str, Population]
    tables: Mapping[str, Table]
    statistics: Mapping[str, Statistics] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("populations", "tables", "statistics"):
            if isinstance(getattr(self, name), Mapping):
                object.__setattr__(self, name, dict(getattr(self, name)))

    @property
    def counts(self) -> dict[str, int]:
        """Every count under its key, in the order in which the tables hold them."""
        out: dict[str, int] = {}
        for table in self.tables.values():
            out.update(table.counts)
        return out

    def __repr__(self) -> str:
        return (
            f"Truth(cohort={self.cohort!r}, unit={self.unit!r}, "
            f"populations={len(self.populations)}, tables={len(self.tables)}, "
            f"statistics={len(self.statistics)})"
        )


def check(truth: Truth) -> None:
    """Raise a ValueError unless a truth follows the release format and its counts add up.

    Every count is a non-negative integer. In each table the cells sum to the margins and the margins to
    the population. Tables that hold the same count agree on it. A count of a part of a population is no
    larger than the same count of that population. A count of a filtered population is the sum of the cells
    of the cohort over the chosen levels, wherever the truth holds those cells. Every line of statistics
    rests on cells of the tables and holds its values.
    """
    if not isinstance(truth, Truth):
        raise FormatError("not a truth")
    shown = Release(
        cohort=truth.cohort,
        unit=truth.unit,
        policy="none",
        k=3,
        hidden=(0, None),
        populations=truth.populations,
        tables=truth.tables,
        statistics=truth.statistics,
    )
    release.check(shown)
    for name, statistics in truth.statistics.items():
        for label, line in statistics.values.items():
            if line is None:
                raise ValueError(f"statistics {name}, line {label}: a truth holds every value")
    counts: dict[str, int] = {}
    for name, table in truth.tables.items():
        for key, value in table.counts.items():
            if value is None:
                raise ValueError(f"table {name}, {key}: a truth holds every count")
            if counts.setdefault(key, value) != value:
                raise ValueError(f"{key}: two tables hold different counts")
        for total, parts in release._sums(release._grid(truth.populations, table)):
            if table.counts[total] != sum(table.counts[part] for part in parts):
                raise ValueError(f"table {name}: the counts under {total} do not add up to it")
    for name in truth.populations:
        for ancestor in release._ancestors(truth.populations, name):
            for key, value in counts.items():
                head, bar, terms = key.partition("|")
                if head == name and counts.get(ancestor + bar + terms, value) < value:
                    raise ValueError(f"{key}: the count is larger than the same count of {ancestor}")
    for name, population in truth.populations.items():
        if not population.where:
            continue
        cohort = population.subset_of
        choices = [
            dict(zip(population.where, combination, strict=True))
            for combination in itertools.product(*population.where.values())
        ]
        for key, value in counts.items():
            head, terms = release._terms(key)
            if head != name:
                continue
            cells = [release.key(cohort, **terms, **choice) for choice in choices]
            if all(cell in counts for cell in cells) and sum(counts[cell] for cell in cells) != value:
                raise ValueError(
                    f"{key}: the count is not the sum of the cells of {cohort} that it is made of"
                )


# ----------------------------------------------------------------------------- levels
def _is_missing(value: object) -> bool:
    if isinstance(value, str):
        return value == ""
    missing = pd.isna(value)
    return isinstance(missing, bool | np.bool_) and bool(missing)


def _reading(value: object) -> tuple[tuple[int, Any], str]:
    """The place of a value in the order of the levels, and the text it reads as."""
    if isinstance(value, bool | np.bool_):
        return (0, int(value)), str(bool(value))
    if isinstance(value, Integral):
        return (0, int(value)), str(int(value))
    if isinstance(value, Real):
        number = float(value)
        return (0, number), str(int(number)) if number.is_integer() else repr(number)
    text = value if isinstance(value, str) else str(value)
    return (1, text), text


def classify(values: Any) -> tuple[tuple[str, ...], list[str]]:
    """The levels of a variable in their order, and the level of every row.

    A level is a value as text. Numbers come in ascending order, and a number without a fraction reads as an
    integer; texts follow, ordered by their characters. Rows without a value, which are those with a missing
    value or an empty text, form the level :data:`MISSING`, which comes last and is there only when such a
    row exists. A value that the release format cannot hold as a level raises a ValueError that names the
    variable and does not show the value.
    """
    column = values if isinstance(values, pd.Series) else pd.Series(values)
    where = f"variable {column.name}" if isinstance(column.name, str) else "the values"
    places: dict[str, tuple[int, Any]] = {}
    each: list[str] = []
    without_value = False
    for value in column.tolist():
        if _is_missing(value):
            each.append(MISSING)
            without_value = True
            continue
        place, text = _reading(value)
        known = places.get(text)
        if known is None:
            if text == MISSING:
                raise ValueError(f"{where}: a value reads {MISSING}, the name of the rows without a value")
            if not release._is_text(text) or set(text) & release._RESERVED:
                raise ValueError(
                    f"{where}: a value cannot be a level, which is a printable text without a space at "
                    "either end and without | & ="
                )
            places[text] = place
        elif known != place:
            raise ValueError(f"{where}: two values read as the same level")
        each.append(text)
    levels = tuple(sorted(places, key=lambda text: (places[text], text)))
    if without_value:
        levels += (MISSING,)
    return levels, each


def smallest(values: Any) -> str:
    """The level with the fewest rows; of several, the first in the order of the levels.

    The level of the rows without a value is not a candidate.
    """
    levels, each = classify(values)
    counts = {level: 0 for level in levels if level != MISSING}
    if not counts:
        raise ValueError("no row has a value, so there is no smallest level")
    for level in each:
        if level != MISSING:
            counts[level] += 1
    return min(counts, key=counts.__getitem__)


# ----------------------------------------------------------------------------- counting
def _members(frame: pd.DataFrame, name: str, mask: Any) -> np.ndarray:
    """A part of the cohort as one truth value per row of the table."""
    if isinstance(mask, pd.Series) and not mask.index.equals(frame.index):
        raise ValueError(f"population {name}: its members are labeled otherwise than the rows of the table")
    values = list(mask)
    if len(values) != len(frame):
        raise ValueError(f"population {name}: one truth value per row of the table is needed")
    if any(_is_missing(value) for value in values):
        raise ValueError(f"population {name}: a row is neither a member nor not a member")
    if not all(isinstance(value, bool | np.bool_) for value in values):
        raise TypeError(f"population {name}: its members are given as truth values")
    return np.array(values, dtype=bool)


def _one_row_each(frame: pd.DataFrame, identifier: str, unit: str) -> None:
    """Raise an error unless a table holds at least one row, and one row for each value of its identifier."""
    if identifier not in frame.columns:
        raise KeyError(identifier)
    if len(frame) == 0:
        raise ValueError("the table has no row, so there is nothing to count")
    if frame[identifier].isna().any():
        raise ValueError(f"{identifier}: a row names no {unit}")
    if frame[identifier].duplicated().any():
        raise ValueError(
            f"the table holds several rows for a {unit}, and the true tables need one row per {unit}; "
            "geniekit.aggregate.first_index_cancers keeps one row per patient"
        )


def _chosen(what: str, wanted: Any, listed: tuple[str, ...]) -> tuple[str, ...]:
    """The chosen levels of a filter variable, in the order in which the variable lists its levels.

    ``wanted`` holds the levels in any order, and one level may be given as a text. At least one level of
    the variable and not all of them are chosen, each once. ``what`` starts the message of an error.
    """
    wanted = [wanted] if isinstance(wanted, str) else list(wanted)
    if (
        not all(isinstance(level, str) for level in wanted)
        or len(set(wanted)) != len(wanted)
        or not set(wanted) <= set(listed)
    ):
        raise ValueError(f"{what}: the chosen levels must be levels of the variable, each once")
    if not 0 < len(wanted) < len(listed):
        raise ValueError(f"{what}: at least one level and not all of them are chosen")
    return tuple(level for level in listed if level in wanted)


def tabulate(
    frame: pd.DataFrame,
    tables: Mapping[str, Table],
    *,
    cohort: str,
    parts: Mapping[str, tuple[Any, ...]] | None = None,
    filtered: Mapping[str, tuple[Any, ...]] | None = None,
    identifier: str = "record_id",
    unit: str = "patient",
    population: str = "all",
    label: str = "All patients",
) -> Truth:
    """Count tables from a table with one row per patient.

    ``tables`` maps the name of each table to its layout: a :class:`geniekit.aggregate.release.Table` that
    names a population and one or two columns of ``frame`` and holds no counts. ``parts`` declares parts of
    the cohort: each name maps to a label and one truth value per row, followed by the name of the population
    that the part is a part of when that is not the cohort. A part lists the levels of the cohort, so a level
    without a member shows as zero.

    ``filtered`` declares filtered populations: each name maps to a label and to the chosen levels of one or
    more columns of ``frame``. Such a population is the patients who have a chosen level of every one of
    these columns, and the truth declares it as a part of the cohort with that definition. The levels of a
    column are those that :func:`classify` gives, and at least one of them and not all are chosen. A table
    of a filtered population does not classify by one of the columns that define it.

    ``frame`` must hold one row for each value of the column ``identifier``. A table with several rows for a
    patient is refused, and :func:`geniekit.aggregate.first_index_cancers` keeps one of them.
    """
    _one_row_each(frame, identifier, unit)
    members = {population: np.ones(len(frame), dtype=bool)}
    declared: dict[str, tuple[Any, str | None]] = {population: (label, None)}
    for name, spec in (parts or {}).items():
        if name in declared:
            raise ValueError(f"population {name} is declared twice")
        if not isinstance(spec, tuple) or len(spec) not in (2, 3):
            raise ValueError(f"population {name}: a label and its members are needed, and at most a parent")
        parent = population if len(spec) == 2 or spec[2] is None else spec[2]
        declared[name] = (spec[0], parent)
        members[name] = _members(frame, str(name), spec[1])
    levels: dict[str, tuple[str, ...]] = {}
    each: dict[str, np.ndarray] = {}

    def classified(variable: Any) -> tuple[str, ...]:
        if variable not in levels:
            if not isinstance(variable, str) or variable not in frame.columns:
                raise KeyError(variable)
            levels[variable], texts = classify(frame[variable])
            each[variable] = np.array(texts, dtype=object)
        return levels[variable]

    where: dict[str, dict[str, tuple[str, ...]]] = {}
    for name, spec in (filtered or {}).items():
        if name in declared:
            raise ValueError(f"population {name} is declared twice")
        if not isinstance(spec, tuple) or len(spec) != 2 or not isinstance(spec[1], Mapping) or not spec[1]:
            raise ValueError(
                f"population {name}: a label and the chosen levels of at least one variable are needed"
            )
        inside = np.ones(len(frame), dtype=bool)
        where[name] = {}
        for variable, wanted in spec[1].items():
            listed = classified(variable)
            chosen = _chosen(f"population {name}, variable {variable}", wanted, listed)
            where[name][variable] = chosen
            inside &= np.array([level in chosen for level in each[variable]], dtype=bool)
        declared[name] = (spec[0], population)
        members[name] = inside
    for name, (_, parent) in declared.items():
        if parent is None:
            continue
        if parent not in members or parent == name:
            raise ValueError(f"population {name}: it is declared a part of {parent}, which is not declared")
        if (members[name] & ~members[parent]).any():
            raise ValueError(
                f"population {name}: a member is not in {parent}, which it is declared a part of"
            )
    if not isinstance(tables, Mapping) or not tables:
        raise ValueError("at least one table is needed")
    variables: dict[str, dict[str, tuple[str, ...]]] = {name: {} for name in declared}
    for name, layout in tables.items():
        if not isinstance(layout, Table) or layout.counts:
            raise ValueError(f"table {name}: a layout is a table that holds no counts")
        if layout.population not in declared:
            raise ValueError(f"table {name}: its population is not declared")
        for variable in (layout.rows, layout.columns):
            if variable is None:
                continue
            if variable in where.get(layout.population, {}):
                raise ValueError(
                    f"table {name}: {variable} defines the population of the table and cannot classify it"
                )
            variables[layout.population].setdefault(variable, classified(variable))
    for chosen in where.values():
        for variable in chosen:
            variables[population].setdefault(variable, levels[variable])
    populations = {
        name: Population(part_label, variables[name], parent, where.get(name, {}))
        for name, (part_label, parent) in declared.items()
    }
    counted: dict[str, Table] = {}
    for name, layout in tables.items():
        inside = members[layout.population]
        counts: dict[str, int] = {}
        if layout.columns is None or layout.columns == layout.rows:
            for level in levels[layout.rows]:
                among = inside & (each[layout.rows] == level)
                counts[release.key(layout.population, **{layout.rows: level})] = int(among.sum())
        else:
            across = {level: each[layout.columns] == level for level in levels[layout.columns]}
            for row in levels[layout.rows]:
                line = inside & (each[layout.rows] == row)
                for column, there in across.items():
                    terms = {layout.rows: row, layout.columns: column}
                    counts[release.key(layout.population, **terms)] = int((line & there).sum())
                counts[release.key(layout.population, **{layout.rows: row})] = int(line.sum())
            for column, there in across.items():
                counts[release.key(layout.population, **{layout.columns: column})] = int(
                    (inside & there).sum()
                )
        counts[layout.population] = int(inside.sum())
        counted[name] = Table(layout.population, layout.rows, layout.columns, counts)
    truth = Truth(cohort=cohort, unit=unit, populations=populations, tables=counted)
    check(truth)
    return truth


# ----------------------------------------------------------------------------- routine tables
def _few(column: pd.Series, most: int) -> bool:
    """Whether a column takes at most ``most`` values, a missing value and an empty text not counted."""
    seen: set[Any] = set()
    for value in column.tolist():
        if not _is_missing(value):
            seen.add(value)
            if len(seen) > most:
                return False
    return True


def row_variables(frame: pd.DataFrame, *, without: Iterable[str] = LEFT_OUT, most: int = MOST) -> list[str]:
    """The row variables of a table of patients, in the order of its columns.

    A row variable is a column that takes at most ``most`` values and has at least two levels, other than the
    columns named in ``without``. The rows without a value are a level and not a value. So a column with one
    value and none missing is left out, and so is a column that is missing for every patient, while a column
    with one value that is missing for some patients is a row variable.

    The routine tables and the table of a request both go by this one rule: :func:`routine` makes its tables
    of these variables, and :func:`request` takes no other column for its table and its filters, each with
    the same ``without`` and ``most``. The result holds the names of the columns and no count, and
    :func:`classify` gives the levels of each.

    A row variable needs a name that the release format takes for a variable, which is one of letters, digits
    and the character _ that starts with a letter. A column that is a row variable by the rule and is named
    otherwise raises a ValueError. A column that is not left out and takes at most ``most`` values is
    classified, so a value in it that cannot be a level raises the ValueError of :func:`classify`.
    """
    left_out = set(without)
    rows: list[str] = []
    for name in frame.columns:
        if name in left_out or not _few(frame[name], most):
            continue
        if len(classify(frame[name])[0]) < 2:
            continue
        if not isinstance(name, str) or not release._VARIABLE.match(name):
            raise ValueError(
                f"column {name!r} is a row variable by the rule, and its name is not one of letters, digits "
                "and the character _ that starts with a letter"
            )
        rows.append(name)
    return rows


def routine(
    frame: pd.DataFrame,
    *,
    stratifiers: Iterable[str] = STRATIFIERS,
    without: Iterable[str] = LEFT_OUT,
    most: int = MOST,
    population: str = "all",
) -> dict[str, Table]:
    """The layouts of the routine tables of a table of patients, by a fixed rule.

    A row variable is a column that takes at most ``most`` values and has at least two levels, other than the
    columns named in ``without``. The rows without a value are a level and not a value. So a column with one
    value and none missing is left out, and so is a column that is missing for every patient. A stratifier is
    one of ``stratifiers`` that is itself a row variable. The tables are the one-way table of every row
    variable, and the two-way table of every row variable with every stratifier other than itself. Two
    stratifiers get one table, with the one that comes first in ``frame`` as its row variable.

    The one-way tables come first, in the order of the columns. A table is named after its variables, in
    lower case.
    """
    rows = row_variables(frame, without=without, most=most)
    used = [name for name in stratifiers if name in rows]
    layouts: dict[str, Table] = {}

    def add(name: str, layout: Table) -> None:
        if name in layouts:
            raise ValueError(f"two routine tables would have the name {name}")
        layouts[name] = layout

    for row in rows:
        add(row.lower(), Table(population, row))
    made: set[frozenset[str]] = set()
    for row in rows:
        for column in used:
            pair = frozenset((row, column))
            if column == row or pair in made:
                continue
            made.add(pair)
            add(f"{row}_by_{column}".lower(), Table(population, row, column))
    return layouts


# ----------------------------------------------------------------------------- the table of a request
class LimitError(ValueError):
    """Raised for a request that would bring in more cells of the cohort than its limit allows.

    ``cells`` is the number of cells that the request would bring in, and ``limit`` is the limit that its
    caller gave. The message names the limit and not the number of cells.
    """

    def __init__(self, cells: int, limit: int) -> None:
        super().__init__(f"the request brings in more cells of the cohort than the limit of {limit} allows")
        self.cells = cells
        self.limit = limit


def _named(where: Mapping[str, tuple[str, ...]]) -> tuple[str, str]:
    """The name and the label of a filtered population, both from its definition alone.

    The definition is written as JSON: the filter variables in the order of their names, each with its chosen
    levels in the order in which the cohort lists them, without spaces. The name is a fixed prefix and the
    first digits of the SHA-256 of that text in UTF-8. The label names each variable with its chosen levels.
    """
    text = json.dumps(
        {variable: list(levels) for variable, levels in where.items()},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    name = _FILTERED + hashlib.sha256(text.encode("utf-8")).hexdigest()[:_DIGITS]
    label = "; ".join(f"{variable}: {', '.join(where[variable])}" for variable in sorted(where))
    return name, label


def request(
    frame: pd.DataFrame,
    rows: str,
    columns: str | None = None,
    *,
    limit: int,
    cohort: str,
    filters: Mapping[str, Any] | None = None,
    without: Iterable[str] = LEFT_OUT,
    most: int = MOST,
    identifier: str = "record_id",
    unit: str = "patient",
    population: str = "all",
    label: str = "All patients",
) -> Truth:
    """Count the one table that a request names, from a table with one row per patient.

    ``rows`` names the variable of a one-way table, and ``rows`` and ``columns`` name the two variables of a
    two-way table. ``filters`` maps each filter variable to its chosen levels, as :func:`tabulate` takes
    them: in any order, one level as a text, at least one level of the variable and not all of them. Every
    variable that a request names has to be a row variable of ``frame`` by the rule of :func:`row_variables`,
    with the same ``without`` and ``most``, and a filter variable cannot classify the table.

    ``limit`` has no default. A request brings in the cells of the cohort over its table variables and its
    filter variables, and their number is the product of the numbers of levels of these variables, the level
    of the rows without a value included. A request that would bring in more than ``limit`` cells raises
    :class:`LimitError`, before anything is counted.

    The table gets the name that :func:`routine` gives a table of its variables. Without filters it is a
    table of the cohort. With filters it is a table of a filtered population, and the name and the label of
    that population follow from its definition alone: the name is ``filtered_`` and the first 12 hexadecimal
    digits of the SHA-256 of the definition, which is written as JSON with the filter variables in the order
    of their names, each with its chosen levels in the order in which the cohort lists them, without spaces
    and in UTF-8. Two requests with the same filters therefore declare the same population.

    The result is a truth that holds this one table, counted as :func:`tabulate` counts it. A release policy,
    or :func:`geniekit.aggregate.ledger.add`, makes its release.
    """
    if isinstance(limit, bool | np.bool_) or not isinstance(limit, Integral):
        raise TypeError("limit must be a whole number, and a request has no default for it")
    if limit < 1:
        raise ValueError("limit must be at least 1")
    if filters is not None and not isinstance(filters, Mapping):
        raise ValueError("filters must map each filter variable to its chosen levels")
    wanted = dict(filters or {})
    table = [rows] if columns is None else [rows, columns]
    _one_row_each(frame, identifier, unit)
    for variable in (*table, *wanted):
        if not isinstance(variable, str) or variable not in frame.columns:
            raise KeyError(variable)
    if len(set(table)) != len(table):
        raise ValueError("a request names one variable for its table, or two different ones")
    allowed = row_variables(frame, without=without, most=most)
    named = [*table, *sorted(wanted)]
    for variable in named:
        if variable not in allowed:
            raise ValueError(f"{variable} is not a row variable of the table, so a request cannot name it")
    for variable in table:
        if variable in wanted:
            raise ValueError(
                f"{variable} defines the population of the request and cannot classify its table"
            )
    levels = {variable: classify(frame[variable])[0] for variable in named}
    where = {
        variable: _chosen(f"filter variable {variable}", wanted[variable], levels[variable])
        for variable in sorted(wanted)
    }
    cells = math.prod(len(levels[variable]) for variable in named)
    if cells > limit:
        raise LimitError(cells, int(limit))
    name = "_by_".join(table).lower()
    counted = {
        "cohort": cohort,
        "identifier": identifier,
        "unit": unit,
        "population": population,
        "label": label,
    }
    if not where:
        return tabulate(frame, {name: Table(population, rows, columns)}, **counted)
    part, part_label = _named(where)
    return tabulate(
        frame, {name: Table(part, rows, columns)}, filtered={part: (part_label, where)}, **counted
    )

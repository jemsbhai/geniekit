"""Aggregate releases on disk, and the audit of one or more of them.

A release is a folder: a public log, ``release.json``, and one file per table under ``tables``. The log
declares what a reader needs in order to repeat the audit without the data: the cohort, the unit that is
counted, the policy and its threshold k, the marker of a hidden count and the bounds that the policy gives
a hidden count, how a shown count is to be read, the base populations with the full list of levels of each
variable, and the layout of each table. It gives no reason why a count is hidden.

A table is a one-way or two-way classification of a base population and always prints its margins. Every
count has a canonical key, made of its population and its variable=level terms in the order of the variable
names: ``all``, ``all|sex=Female``, ``all|sex=Female&stage=IV``. Two tables that print the same margin
therefore state the same count.

A population that is a part of the cohort can declare by what it is defined. Its ``where`` names one or
more variables of the cohort, each with the levels that were chosen, and the population is then the
patients who have a chosen level of every one of these variables. A table of such a filtered population
holds counts that are cells of the cohort, or sums of them, and the declaration lets a reader say which.

A release that rounds can declare its margins as summed. Each margin is then the sum of the cells that are
shown under it, and it is hidden when no cell under it is shown. Such a margin follows from the cells of
its table, so it states nothing about the count in whose place it stands. The reader holds that count by
the tables in which it is a cell and by the sums.

A release can also hold files of statistics, under ``statistics``, and its log then declares them. They
hold values that are not functions of counts, such as a median or a Kaplan-Meier estimate. Each line of
such a file rests on counts that the log names: the cells that classify the patients over whom the values
of the line are taken. A line is released only when every one of these counts is shown. Otherwise the
marker stands in each of its places. Where there is no value, as for a median that is not reached, the
file prints ``[z]``, for not applicable. A statistic that is a function of counts, such as a percentage,
is in no release: whoever reads the counts computes it. The reader takes nothing from the statistics.

:func:`read` is strict: a field, a file or a cell that the format does not account for makes the release
malformed. :func:`reader` turns one or more releases into a :class:`geniekit.aggregate.audit.Reader` and
derives every relation from the declarations. The cells of a classification sum to its margins, and the
margins to the size of the population. For a population declared as a subset of another, the difference of
every pair of corresponding counts is a count of its own, whether the two populations are printed in one
release or in two. For a filtered population, each count is the sum of the cells of the cohort over the
chosen levels, and every cell that this brings in is tied to its margins, one variable at a time, down to
the size of the cohort. :func:`audit` solves and reports.

Beyond these relations the reader links two tables only through the counts that both state. It can be made
stronger: ``joint`` names groups of variables of the cohort, and for each group the reader then requires
that one table of all its variables exists, whose margins are the counts with fewer of these variables.
With three variables of which each pair has a two-way table in a release, this is a three-way table whose
two-way margins agree with those tables.
"""

from __future__ import annotations

import csv
import io
import itertools
import json
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .audit import Reader, Result, Solver, solve

__all__ = [
    "FORMAT",
    "MARKER",
    "NOT_APPLICABLE",
    "SUMMED",
    "Audit",
    "FormatError",
    "Population",
    "Release",
    "Statistics",
    "Table",
    "audit",
    "check",
    "key",
    "read",
    "reader",
    "write",
]

FORMAT = "geniekit-release/1"
MARKER = "[c]"
NOT_APPLICABLE = "[z]"
SUMMED = "summed"

_POPULATION = re.compile(r"[a-z][a-z0-9_]*\Z")
_VARIABLE = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")
_TABLE = re.compile(r"[a-z0-9][a-z0-9_-]*\Z")
_INTEGER = re.compile(r"(0|[1-9][0-9]*)\Z")
_NUMBER = re.compile(r"-?(0|[1-9][0-9]*)(\.[0-9]+)?\Z")
_RESERVED = frozenset("|&=")
_TOTAL = "total"
_COUNT = "count"
_GROUP = "group"


class FormatError(ValueError):
    """Raised for a release that does not follow the format, and for releases that do not fit together."""


# ----------------------------------------------------------------------------- the release in memory
@dataclass(frozen=True)
class Population:
    """A base population: a label, the full list of levels of each variable, and the population it is part of.

    Patients with no value for a variable form a level of their own, so the levels of a variable always
    cover the population. ``subset_of`` names the population that this one is a part of; the one population
    without it is the cohort.

    ``where`` says by what a part of the cohort is defined, and it is empty when nothing is said. It maps
    each filter variable, which is a variable of the cohort, to the levels that were chosen, in the order
    in which the cohort lists them. The population is the patients who have a chosen level of every filter
    variable. It takes at least one level of a variable and not all of them, and a filter variable does not
    classify the population that it defines.
    """

    label: str
    variables: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    subset_of: str | None = None
    where: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("variables", "where"):
            held = getattr(self, name)
            if isinstance(held, Mapping):
                fixed = {
                    variable: levels if isinstance(levels, str) else tuple(levels)
                    for variable, levels in held.items()
                }
                object.__setattr__(self, name, fixed)


@dataclass(frozen=True)
class Table:
    """A classification of a population by one variable, or by two, with its margins.

    ``counts`` maps the canonical key of every count of the layout to the number that is printed, or to
    None for a hidden count.
    """

    population: str
    rows: str
    columns: str | None = None
    counts: Mapping[str, int | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.counts, Mapping):
            object.__setattr__(self, "counts", dict(self.counts))


@dataclass(frozen=True)
class Statistics:
    """A file of statistics: values that are not functions of counts, in lines that rest on counts.

    ``label`` says what the values are. ``columns`` names the values of a line. ``rests_on`` maps the label
    of each line to the keys of the counts that the line rests on, which are the cells that classify the
    patients over whom its values are taken. ``values`` maps the label of each line to its values, one for
    each column, or to None for a line that is withheld.

    A value is the text of a decimal number as it is printed, so the precision of a statistic is part of
    what is released. It is None where there is no value, as for a median that is not reached or for a
    group without patients, and :data:`NOT_APPLICABLE` is then printed.
    """

    label: str
    columns: tuple[str, ...]
    rests_on: Mapping[str, tuple[str, ...]]
    values: Mapping[str, tuple[str | None, ...] | None]

    def __post_init__(self) -> None:
        if isinstance(self.columns, list):
            object.__setattr__(self, "columns", tuple(self.columns))
        for name in ("rests_on", "values"):
            held = getattr(self, name)
            if isinstance(held, Mapping):
                fixed = {
                    label: tuple(line) if isinstance(line, list | tuple) else line
                    for label, line in held.items()
                }
                object.__setattr__(self, name, fixed)


@dataclass(frozen=True)
class Release:
    """What a policy releases: the declarations of the log, the tables, and any files of statistics.

    ``hidden`` holds the bounds that the policy gives a hidden count, the upper one being None when there
    is none. ``rounding`` is None when a shown count is exact, and otherwise the base to whose multiples
    shown counts are rounded and the limit up to which counts are hidden instead. ``margins`` is None when
    a margin is a count like any other, and :data:`SUMMED` when each margin is the sum of the cells that
    are shown under it, which needs rounding. ``statistics`` maps the name of each file of statistics to
    its lines, and it is empty in a release of counts alone.
    """

    cohort: str
    unit: str
    policy: str
    k: int
    hidden: tuple[int, int | None]
    populations: Mapping[str, Population]
    tables: Mapping[str, Table]
    rounding: tuple[int, int] | None = None
    marker: str = MARKER
    margins: str | None = None
    statistics: Mapping[str, Statistics] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("populations", "tables", "statistics"):
            if isinstance(getattr(self, name), Mapping):
                object.__setattr__(self, name, dict(getattr(self, name)))
        for name in ("hidden", "rounding"):
            if isinstance(getattr(self, name), list):
                object.__setattr__(self, name, tuple(getattr(self, name)))


def key(population: str, /, **terms: str) -> str:
    """The canonical key of a count: its population, then its variable=level terms in name order."""
    if not terms:
        return population
    return population + "|" + "&".join(f"{name}={terms[name]}" for name in sorted(terms))


def _terms(count: str) -> tuple[str, dict[str, str]]:
    """The population of a key, and its variable=level terms."""
    head, _, rest = count.partition("|")
    return head, dict(term.split("=", 1) for term in rest.split("&")) if rest else {}


def _grid(populations: Mapping[str, Population], table: Table) -> list[list[str]]:
    """The keys of a table in the order in which its file prints them, with the margins last."""
    levels = populations[table.population].variables
    name = table.population
    if table.columns is None:
        return [[key(name, **{table.rows: level})] for level in levels[table.rows]] + [[name]]
    grid = [
        [key(name, **{table.rows: row, table.columns: column}) for column in levels[table.columns]]
        + [key(name, **{table.rows: row})]
        for row in levels[table.rows]
    ]
    grid.append([key(name, **{table.columns: column}) for column in levels[table.columns]] + [name])
    return grid


def _cells(grid: list[list[str]]) -> list[str]:
    """The keys of the cells of a table, which are its counts other than the margins."""
    if len(grid[-1]) == 1:
        return [row[0] for row in grid[:-1]]
    return [count for row in grid[:-1] for count in row[:-1]]


def _under(grid: list[list[str]]) -> list[tuple[str, tuple[str, ...]]]:
    """Every margin of a table with the cells under it. The total comes last and is over all cells."""
    body, margins = grid[:-1], grid[-1]
    if len(margins) == 1:
        return [(margins[0], tuple(row[0] for row in body))]
    under = [(row[-1], tuple(row[:-1])) for row in body]
    under += [(margins[j], tuple(row[j] for row in body)) for j in range(len(margins) - 1)]
    under.append((margins[-1], tuple(count for row in body for count in row[:-1])))
    return under


def _stated(release: Release, grid: list[list[str]]) -> list[str]:
    """The counts that a table of a release states: every one, or the cells alone under summed margins."""
    if release.margins == SUMMED:
        return _cells(grid)
    return [count for row in grid for count in row]


def _hidden(release: Release) -> set[str]:
    """The counts that a table of a release states and does not show."""
    return {
        count
        for table in release.tables.values()
        for count in _stated(release, _grid(release.populations, table))
        if table.counts[count] is None
    }


# ----------------------------------------------------------------------------- what the format demands
def _need(condition: object, message: str) -> None:
    if not condition:
        raise FormatError(message)


def _is_count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_text(value: object) -> bool:
    return isinstance(value, str) and value != "" and value == value.strip() and value.isprintable()


def _is_number(value: object) -> bool:
    """Whether a value is the text of a decimal number: digits, at most one point, and no zero with a sign."""
    if not isinstance(value, str) or _NUMBER.match(value) is None:
        return False
    return not (value.startswith("-") and not value.strip("-0."))


def _ancestors(populations: Mapping[str, Population], name: str) -> list[str]:
    """The populations that one population is a part of, nearest first."""
    chain: list[str] = []
    parent = populations[name].subset_of
    while parent is not None:
        _need(parent != name and parent not in chain, f"population {name}: subset_of runs in a circle")
        chain.append(parent)
        parent = populations[parent].subset_of
    return chain


def _check_head(release: Release) -> None:
    for name in ("cohort", "unit", "policy"):
        _need(_is_text(getattr(release, name)), f"{name} must be a text that is not empty")
    _need(_is_count(release.k) and release.k >= 3, "k must be an integer of at least 3")
    marker = release.marker
    _need(
        _is_text(marker) and not _INTEGER.match(marker) and not set(marker) & set(',"'),
        "the marker must be a text that cannot be taken for a count and holds no comma or quotation mark",
    )
    hidden = release.hidden
    _need(
        isinstance(hidden, tuple)
        and len(hidden) == 2
        and _is_count(hidden[0])
        and (hidden[1] is None or (_is_count(hidden[1]) and hidden[1] >= hidden[0])),
        "the bounds of a hidden count are a lower bound and an upper bound that is not below it, or none",
    )
    rounding = release.rounding
    _need(
        rounding is None
        or (
            isinstance(rounding, tuple)
            and len(rounding) == 2
            and all(_is_count(value) for value in rounding)
            and rounding[0] >= 2
        ),
        "rounding needs a base of at least 2 and a limit",
    )
    _need(
        release.margins is None or (release.margins == SUMMED and rounding is not None),
        f"margins are left out, or they are {SUMMED} in a release that rounds",
    )


def _check_populations(populations: Any) -> None:
    _need(isinstance(populations, dict) and populations, "a release declares at least one population")
    for name, population in populations.items():
        _need(
            isinstance(name, str) and _POPULATION.match(name),
            f"population {name!r}: a name starts with a lower-case letter and holds lower-case letters, "
            "digits and the character _",
        )
        _need(isinstance(population, Population), f"population {name}: not a population")
        _need(_is_text(population.label), f"population {name}: the label must be a text that is not empty")
        parent = population.subset_of
        _need(
            parent is None or (isinstance(parent, str) and parent in populations and parent != name),
            f"population {name}: subset_of must name another declared population",
        )
        _need(isinstance(population.variables, dict), f"population {name}: the variables must be a mapping")
        for variable, levels in population.variables.items():
            _need(
                isinstance(variable, str) and _VARIABLE.match(variable),
                f"population {name}: {variable!r} is not a name of letters, digits and the character _",
            )
            _need(
                isinstance(levels, tuple)
                and levels
                and all(_is_text(level) and not set(level) & _RESERVED for level in levels)
                and len(set(levels)) == len(levels),
                f"population {name}, variable {variable}: the levels must be distinct texts without | & =",
            )
    roots = [name for name, population in populations.items() if population.subset_of is None]
    _need(len(roots) == 1, "exactly one population has no subset_of: it is the cohort")
    for name, population in populations.items():
        for ancestor in _ancestors(populations, name):
            for variable, levels in population.variables.items():
                above = populations[ancestor].variables.get(variable)
                _need(
                    above is None or above == levels,
                    f"variable {variable}: populations {name} and {ancestor} list different levels",
                )
    for name, population in populations.items():
        _check_where(populations, roots[0], name, population)


def _check_where(
    populations: Mapping[str, Population], cohort: str, name: str, population: Population
) -> None:
    """The definition of a filtered population: chosen levels of variables of the cohort."""
    where = population.where
    _need(
        isinstance(where, dict),
        f"population {name}: where must be a mapping from a variable to its chosen levels",
    )
    if not where:
        return
    _need(
        population.subset_of == cohort,
        f"population {name}: a population that is defined by where is a part of the cohort itself",
    )
    for variable, chosen in where.items():
        levels = populations[cohort].variables.get(variable) if isinstance(variable, str) else None
        _need(levels is not None, f"population {name}, where: {variable!r} is not a variable of the cohort")
        _need(
            variable not in population.variables,
            f"population {name}: {variable} defines the population and cannot classify it",
        )
        _need(
            isinstance(chosen, tuple)
            and 0 < len(chosen) < len(levels)
            and chosen == tuple(level for level in levels if level in chosen),
            f"population {name}, where, variable {variable}: the chosen levels must be levels of the "
            "cohort, each once and in its order, at least one and not all of them",
        )


def _check_layout(populations: Mapping[str, Population], name: Any, table: Any) -> None:
    _need(
        isinstance(name, str) and _TABLE.match(name),
        f"table {name!r}: a name holds lower-case letters, digits, hyphens and the character _",
    )
    _need(isinstance(table, Table), f"table {name}: not a table")
    _need(
        isinstance(table.population, str) and table.population in populations,
        f"table {name}: its population is not declared",
    )
    variables = populations[table.population].variables
    _need(
        isinstance(table.rows, str) and table.rows in variables,
        f"table {name}: its row variable is not declared for its population",
    )
    _need(
        table.columns is None
        or (isinstance(table.columns, str) and table.columns in variables and table.columns != table.rows),
        f"table {name}: its column variable must be another variable declared for its population",
    )


def _check_statistics(release: Release) -> None:
    """The files of statistics of a release: their declarations, their values and the rule of release."""
    files = release.statistics
    _need(isinstance(files, dict), "the statistics must be a mapping from the name of a file to its lines")
    if not files:
        return
    _need(
        release.marker != NOT_APPLICABLE and not _is_number(release.marker),
        f"with statistics, the marker must be a text other than {NOT_APPLICABLE} that cannot be taken for a "
        "number",
    )
    cells = {
        count for table in release.tables.values() for count in _cells(_grid(release.populations, table))
    }
    hidden = _hidden(release)
    for name, statistics in files.items():
        where = f"statistics {name}"
        _need(
            isinstance(name, str) and _TABLE.match(name),
            f"statistics {name!r}: a name holds lower-case letters, digits, hyphens and the character _",
        )
        _need(isinstance(statistics, Statistics), f"{where}: not a file of statistics")
        _need(_is_text(statistics.label), f"{where}: the label must be a text that is not empty")
        columns = statistics.columns
        _need(
            isinstance(columns, tuple)
            and columns
            and all(_is_text(column) for column in columns)
            and len(set(columns)) == len(columns),
            f"{where}: the columns must be distinct texts, and at least one is needed",
        )
        rests_on, values = statistics.rests_on, statistics.values
        _need(
            isinstance(rests_on, dict) and rests_on and all(_is_text(label) for label in rests_on),
            f"{where}: at least one line is needed, and each is labeled with a text that is not empty",
        )
        _need(
            isinstance(values, dict) and set(values) == set(rests_on),
            f"{where}: the values must be those of its lines, no more and no fewer",
        )
        for label, counts in rests_on.items():
            _need(
                isinstance(counts, tuple)
                and counts
                and all(isinstance(count, str) for count in counts)
                and len(set(counts)) == len(counts),
                f"{where}, line {label}: a line rests on at least one count, and on none twice",
            )
            for count in counts:
                _need(
                    count in cells,
                    f"{where}, line {label}: it rests on {count}, which is not a cell of a table of the "
                    "release",
                )
            line = values[label]
            if line is None:
                continue
            _need(
                isinstance(line, tuple)
                and len(line) == len(columns)
                and all(value is None or _is_number(value) for value in line),
                f"{where}, line {label}: one value for each column is needed, and a value is the text of a "
                "decimal number, or None where there is none",
            )
            _need(
                not any(count in hidden for count in counts),
                f"{where}, line {label}: a line is released only when every count that it rests on is shown",
            )


def check(release: Release) -> None:
    """Raise :class:`FormatError` unless a release follows the format.

    This includes the rule of the files of statistics: a line holds values only when every count that it
    rests on is shown.
    """
    _need(isinstance(release, Release), "not a release")
    _check_head(release)
    _check_populations(release.populations)
    _need(isinstance(release.tables, dict) and release.tables, "a release holds at least one table")
    for name, table in release.tables.items():
        _check_layout(release.populations, name, table)
        grid = _grid(release.populations, table)
        expected = {count for row in grid for count in row}
        _need(
            isinstance(table.counts, dict) and set(table.counts) == expected,
            f"table {name}: the counts must be those of its layout, no more and no fewer",
        )
        for count, value in table.counts.items():
            _need(
                value is None or _is_count(value),
                f"table {name}, {count}: a count is a non-negative integer, or None when it is hidden",
            )
            if release.rounding is not None and value is not None:
                _need(
                    value % release.rounding[0] == 0,
                    f"table {name}, {count}: under rounding a shown count is a multiple of the base",
                )
        if release.margins == SUMMED:
            for margin, cells in _under(grid):
                shown = [table.counts[cell] for cell in cells if table.counts[cell] is not None]
                _need(
                    table.counts[margin] == (sum(shown) if shown else None),
                    f"table {name}, {margin}: a summed margin is the sum of the cells shown under it, and "
                    "it is hidden when none of them is shown",
                )
    _check_statistics(release)


# ----------------------------------------------------------------------------- writing
def _log(release: Release) -> dict[str, object]:
    shown: dict[str, object] = {"rule": "exact"}
    if release.rounding is not None:
        shown = {"rule": "rounded", "base": release.rounding[0], "limit": release.rounding[1]}
        if release.margins is not None:
            shown["margins"] = release.margins
    populations: dict[str, object] = {}
    for name, population in release.populations.items():
        entry: dict[str, object] = {"label": population.label}
        if population.subset_of is not None:
            entry["subset_of"] = population.subset_of
        if population.where:
            entry["where"] = {variable: list(levels) for variable, levels in population.where.items()}
        entry["variables"] = {variable: list(levels) for variable, levels in population.variables.items()}
        populations[name] = entry
    tables: dict[str, object] = {}
    for name, table in release.tables.items():
        layout = {"population": table.population, "rows": table.rows}
        if table.columns is not None:
            layout["columns"] = table.columns
        tables[name] = layout
    log: dict[str, object] = {
        "format": FORMAT,
        "cohort": release.cohort,
        "unit": release.unit,
        "policy": release.policy,
        "k": release.k,
        "marker": release.marker,
        "hidden": {"lower": release.hidden[0], "upper": release.hidden[1]},
        "shown": shown,
        "populations": populations,
        "tables": tables,
    }
    if release.statistics:
        log["statistics"] = {
            name: {
                "label": statistics.label,
                "columns": list(statistics.columns),
                "rests_on": {label: list(counts) for label, counts in statistics.rests_on.items()},
            }
            for name, statistics in release.statistics.items()
        }
    return log


def _labels(populations: Mapping[str, Population], table: Table) -> tuple[list[str], list[str]]:
    """The header of a table file, and the label that starts each of the lines below it."""
    levels = populations[table.population].variables
    across = [_COUNT] if table.columns is None else [*levels[table.columns], _TOTAL]
    return [table.rows, *across], [*levels[table.rows], _TOTAL]


def _table_text(release: Release, table: Table) -> str:
    header, labels = _labels(release.populations, table)
    out = io.StringIO()
    lines = csv.writer(out, lineterminator="\n")
    lines.writerow(header)
    for label, row in zip(labels, _grid(release.populations, table), strict=True):
        cells = [release.marker if table.counts[count] is None else str(table.counts[count]) for count in row]
        lines.writerow([label, *cells])
    return out.getvalue()


def _statistics_text(release: Release, statistics: Statistics) -> str:
    out = io.StringIO()
    lines = csv.writer(out, lineterminator="\n")
    lines.writerow([_GROUP, *statistics.columns])
    for label in statistics.rests_on:
        line = statistics.values[label]
        if line is None:
            cells = [release.marker] * len(statistics.columns)
        else:
            cells = [NOT_APPLICABLE if value is None else value for value in line]
        lines.writerow([label, *cells])
    return out.getvalue()


def write(release: Release, folder: str | os.PathLike[str]) -> None:
    """Write a release to a folder that does not exist yet or is empty.

    The folder gets the log, the folder ``tables`` and, for a release with statistics, the folder
    ``statistics``.
    """
    check(release)
    target = Path(folder)
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise FileExistsError(f"{target.name}: a release is written to a new or empty folder")
    (target / "tables").mkdir(parents=True, exist_ok=True)
    text = json.dumps(_log(release), indent=2, ensure_ascii=False) + "\n"
    (target / "release.json").write_text(text, encoding="utf-8", newline="\n")
    for name, table in release.tables.items():
        path = target / "tables" / f"{name}.csv"
        path.write_text(_table_text(release, table), encoding="utf-8", newline="\n")
    if release.statistics:
        (target / "statistics").mkdir()
        for name, statistics in release.statistics.items():
            path = target / "statistics" / f"{name}.csv"
            path.write_text(_statistics_text(release, statistics), encoding="utf-8", newline="\n")


# ----------------------------------------------------------------------------- reading
def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, value in pairs:
        _need(name not in out, f"release.json: the field {name} appears twice")
        out[name] = value
    return out


def _fields(value: Any, required: Sequence[str], optional: Sequence[str], where: str) -> dict[str, Any]:
    _need(isinstance(value, dict), f"{where}: an object with named fields is expected")
    missing = [name for name in required if name not in value]
    unknown = [name for name in value if name not in required and name not in optional]
    _need(not missing, f"{where}: the field {', '.join(missing)} is missing")
    _need(not unknown, f"{where}: the field {', '.join(map(str, unknown))} is not part of the format")
    return value


def _read_cells(path: Path, marker: str, header: list[str], labels: list[str]) -> list[list[int | None]]:
    name = f"tables/{path.name}"
    try:
        lines = list(csv.reader(io.StringIO(path.read_text(encoding="utf-8"))))
    except (UnicodeDecodeError, csv.Error) as exc:
        raise FormatError(f"{name}: the file cannot be read: {exc}") from exc
    _need(bool(lines) and lines[0] == header, f"{name}: the first line must be {','.join(header)}")
    _need(len(lines) == len(labels) + 1, f"{name}: {len(labels)} lines are expected below the first")
    cells: list[list[int | None]] = []
    for label, line in zip(labels, lines[1:], strict=True):
        _need(bool(line) and line[0] == label, f"{name}: a line that starts with {label} is expected")
        _need(len(line) == len(header), f"{name}, line {label}: {len(header) - 1} counts are expected")
        for cell in line[1:]:
            _need(
                cell == marker or _INTEGER.match(cell) is not None,
                f"{name}, line {label}: {cell!r} is neither a count nor the marker",
            )
        cells.append([None if cell == marker else int(cell) for cell in line[1:]])
    return cells


def _read_values(
    path: Path, marker: str, columns: list[str], labels: list[str]
) -> dict[str, tuple[str | None, ...] | None]:
    name = f"statistics/{path.name}"
    try:
        lines = list(csv.reader(io.StringIO(path.read_text(encoding="utf-8"))))
    except (UnicodeDecodeError, csv.Error) as exc:
        raise FormatError(f"{name}: the file cannot be read: {exc}") from exc
    header = [_GROUP, *columns]
    _need(bool(lines) and lines[0] == header, f"{name}: the first line must be {','.join(header)}")
    _need(len(lines) == len(labels) + 1, f"{name}: {len(labels)} lines are expected below the first")
    values: dict[str, tuple[str | None, ...] | None] = {}
    for label, line in zip(labels, lines[1:], strict=True):
        _need(bool(line) and line[0] == label, f"{name}: a line that starts with {label} is expected")
        _need(len(line) == len(header), f"{name}, line {label}: {len(columns)} values are expected")
        for cell in line[1:]:
            _need(
                cell in (marker, NOT_APPLICABLE) or _is_number(cell),
                f"{name}, line {label}: {cell!r} is neither a number, nor {NOT_APPLICABLE}, nor the marker",
            )
        withheld = [cell == marker for cell in line[1:]]
        _need(
            all(withheld) or not any(withheld),
            f"{name}, line {label}: a line is withheld as a whole, with the marker in each place, or not "
            "at all",
        )
        values[label] = (
            None if all(withheld) else tuple(None if cell == NOT_APPLICABLE else cell for cell in line[1:])
        )
    return values


def _read_statistics(source: Path, declared: Any, marker: str) -> dict[str, Statistics]:
    """The files of statistics that a log declares, read from the folder ``statistics``."""
    _need(
        isinstance(declared, dict) and declared,
        "release.json, statistics: the field is left out, or it declares at least one file",
    )
    for name in declared:
        _need(
            _TABLE.match(name),
            f"statistics {name!r}: a name holds lower-case letters, digits, hyphens and the character _",
        )
    files = sorted(entry.name for entry in (source / "statistics").iterdir())
    _need(
        files == sorted(f"{name}.csv" for name in declared),
        "statistics: one file for every declared file of statistics and nothing else is expected, not "
        f"{files}",
    )
    statistics: dict[str, Statistics] = {}
    for name, value in declared.items():
        where = f"release.json, statistics {name}"
        entry = _fields(value, ("label", "columns", "rests_on"), (), where)
        columns, rests_on = entry["columns"], entry["rests_on"]
        _need(
            isinstance(columns, list) and all(isinstance(column, str) for column in columns),
            f"{where}: the columns are a list of texts",
        )
        _need(
            isinstance(rests_on, dict) and all(isinstance(counts, list) for counts in rests_on.values()),
            f"{where}: each line needs the list of the counts that it rests on",
        )
        path = source / "statistics" / f"{name}.csv"
        _need(path.is_file(), f"statistics/{name}.csv: not a file")
        values = _read_values(path, marker, columns, list(rests_on))
        statistics[name] = Statistics(entry["label"], columns, rests_on, values)
    return statistics


def read(folder: str | os.PathLike[str]) -> Release:
    """Read a release from its folder, or raise :class:`FormatError`.

    The folder must hold ``release.json`` and ``tables`` and nothing else, and ``tables`` one file for
    every declared table and nothing else. Where the log declares statistics, and only there, the folder
    also holds ``statistics``, with one file for every declared file of statistics and nothing else.
    """
    source = Path(folder)
    _need(source.is_dir(), f"{source.name}: not a folder")
    found = sorted(entry.name for entry in source.iterdir())
    _need(
        found in (["release.json", "tables"], ["release.json", "statistics", "tables"])
        and (source / "release.json").is_file()
        and (source / "tables").is_dir(),
        "a release folder holds the file release.json, the folder tables, the folder statistics where the "
        f"log declares statistics, and nothing else, not {found}",
    )
    try:
        text = (source / "release.json").read_text(encoding="utf-8")
        loaded = json.loads(text, object_pairs_hook=_no_duplicates)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FormatError(f"release.json cannot be read: {exc}") from exc
    top = ("format", "cohort", "unit", "policy", "k", "marker", "hidden", "shown", "populations", "tables")
    log = _fields(loaded, top, ("statistics",), "release.json")
    _need(log["format"] == FORMAT, f"release.json: the format must be {FORMAT}")
    _need(
        ("statistics" in found) == ("statistics" in log)
        and ("statistics" not in found or (source / "statistics").is_dir()),
        "the folder statistics is there where the log declares statistics, and only there",
    )
    bounds = _fields(log["hidden"], ("lower", "upper"), (), "release.json, hidden")
    shown = _fields(log["shown"], ("rule",), ("base", "limit", "margins"), "release.json, shown")
    rounding = None
    margins = None
    if shown["rule"] == "rounded":
        shown = _fields(shown, ("rule", "base", "limit"), ("margins",), "release.json, shown")
        rounding = (shown["base"], shown["limit"])
        margins = shown.get("margins")
        _need(
            "margins" not in shown or margins == SUMMED,
            f"release.json, shown: margins is left out, or it is {SUMMED}",
        )
    else:
        _need(
            shown == {"rule": "exact"},
            "release.json, shown: the rule is exact, or rounded with base and limit",
        )
    populations: dict[str, Population] = {}
    declared = log["populations"]
    _need(isinstance(declared, dict), "release.json, populations: an object with named fields is expected")
    for name, value in declared.items():
        optional = ("subset_of", "where")
        entry = _fields(value, ("label", "variables"), optional, f"release.json, population {name}")
        variables = entry["variables"]
        _need(
            isinstance(variables, dict) and all(isinstance(levels, list) for levels in variables.values()),
            f"release.json, population {name}: each variable needs its list of levels",
        )
        _need(entry.get("subset_of", "") is not None, f"release.json, population {name}: subset_of is empty")
        where = entry.get("where", {})
        _need(
            "where" not in entry
            or (
                isinstance(where, dict)
                and where
                and all(isinstance(levels, list) for levels in where.values())
            ),
            f"release.json, population {name}: where is left out, or it names at least one variable with "
            "the list of its chosen levels",
        )
        populations[name] = Population(entry["label"], variables, entry.get("subset_of"), where)
    _check_populations(populations)
    layouts = log["tables"]
    _need(isinstance(layouts, dict) and layouts, "release.json, tables: at least one table is expected")
    files = sorted(entry.name for entry in (source / "tables").iterdir())
    _need(
        files == sorted(f"{name}.csv" for name in layouts),
        f"tables: one file for every declared table and nothing else is expected, not {files}",
    )
    marker = log["marker"]
    _need(isinstance(marker, str), "release.json: the marker must be a text")
    tables: dict[str, Table] = {}
    for name, value in layouts.items():
        entry = _fields(value, ("population", "rows"), ("columns",), f"release.json, table {name}")
        _need(entry.get("columns", "") is not None, f"release.json, table {name}: columns is empty")
        layout = Table(entry["population"], entry["rows"], entry.get("columns"))
        _check_layout(populations, name, layout)
        path = source / "tables" / f"{name}.csv"
        _need(path.is_file(), f"tables/{name}.csv: not a file")
        cells = _read_cells(path, marker, *_labels(populations, layout))
        counts = {
            count: value
            for keys, values in zip(_grid(populations, layout), cells, strict=True)
            for count, value in zip(keys, values, strict=True)
        }
        tables[name] = Table(layout.population, layout.rows, layout.columns, counts)
    statistics = _read_statistics(source, log["statistics"], marker) if "statistics" in log else {}
    release = Release(
        cohort=log["cohort"],
        unit=log["unit"],
        policy=log["policy"],
        k=log["k"],
        hidden=(bounds["lower"], bounds["upper"]),
        populations=populations,
        tables=tables,
        rounding=rounding,
        marker=marker,
        margins=margins,
        statistics=statistics,
    )
    check(release)
    return release


# ----------------------------------------------------------------------------- from releases to a reader
def _together(releases: Sequence[Release]) -> dict[str, Population]:
    """The populations of several releases as one set, or :class:`FormatError` when they do not fit."""
    first = releases[0]
    merged: dict[str, Population] = {}
    for release in releases:
        _need(
            release.cohort == first.cohort and release.unit == first.unit,
            "the releases are not of one cohort and one unit",
        )
        for name, population in release.populations.items():
            known = merged.get(name)
            if known is None:
                merged[name] = population
                continue
            _need(
                known.label == population.label
                and known.subset_of == population.subset_of
                and known.where == population.where,
                f"population {name} is declared differently in two releases",
            )
            for variable, levels in population.variables.items():
                _need(
                    known.variables.get(variable, levels) == levels,
                    f"population {name}, variable {variable}: two releases list different levels",
                )
            merged[name] = Population(
                known.label, {**known.variables, **population.variables}, known.subset_of, known.where
            )
    _check_populations(merged)
    return merged


def _state(out: Reader, release: Release, count: str, value: int | None) -> None:
    """State one printed count the way the reader of this release takes it."""
    if value is None:
        out.hidden(count, *release.hidden)
    elif release.rounding is None or value == 0:
        out.shown(count, value)  # a zero is never hidden, so a shown zero is a zero under rounding too
    else:
        base, limit = release.rounding
        low, high = max(value - base // 2, limit + 1), value + (base - 1) // 2
        if low <= high:
            out.count(count, low, high)
        else:  # every count that rounds to this value would have been hidden: the release breaks its rule
            out.count(count, low)
            out.count(count, 0, high)


def _sums(grid: list[list[str]]) -> list[tuple[str, tuple[str, ...]]]:
    """The sums that hold among the counts of one table: cells to margins, margins to the population."""
    body, margins = grid[:-1], grid[-1]
    if len(margins) == 1:
        return [(margins[0], tuple(row[0] for row in body))]
    sums = [(row[-1], tuple(row[:-1])) for row in body]
    sums += [(margins[j], tuple(row[j] for row in body)) for j in range(len(margins) - 1)]
    sums += [(margins[-1], tuple(row[-1] for row in body)), (margins[-1], tuple(margins[:-1]))]
    return sums


class _Cells:
    """Cells of the cohort that further relations bring in, and the sums that tie them to their margins.

    :meth:`cell` gives the key of a count of the cohort and declares the count when no statement has named
    it yet, judged or not as ``target`` says. :meth:`close` then states, for every count that was asked
    for and for each variable of which it holds a level, that the sum over all levels of that variable is
    the count without the variable. It applies this to the counts that it brings in as well, until none is
    new, so the cells are tied to all their margins, down to the size of the cohort, one variable at a time.
    A sum that a table has stated already is not stated again.
    """

    def __init__(
        self,
        out: Reader,
        sums: dict[tuple[str, tuple[str, ...]], None],
        levels: Mapping[str, tuple[str, ...]],
        cohort: str,
        target: bool,
    ) -> None:
        self.out, self.sums, self.levels, self.cohort, self.target = out, sums, levels, cohort, target
        self.known = set(out.keys)
        self.waiting: list[dict[str, str]] = []
        self.queued: set[str] = set()

    def cell(self, terms: dict[str, str]) -> str:
        count = key(self.cohort, **terms)
        if count not in self.known:
            self.out.count(count, target=self.target)
            self.known.add(count)
        if count not in self.queued:
            self.queued.add(count)
            self.waiting.append(terms)
        return count

    def state(self, total: str, parts: tuple[str, ...]) -> None:
        if (total, parts) not in self.sums:
            self.sums[total, parts] = None
            self.out.total(total, parts)

    def close(self) -> None:
        while self.waiting:
            terms = self.waiting.pop()
            for variable in terms:
                rest = {other: level for other, level in terms.items() if other != variable}
                parts = tuple(self.cell({**rest, variable: level}) for level in self.levels[variable])
                self.state(self.cell(rest), parts)


def _tie(
    out: Reader,
    sums: dict[tuple[str, tuple[str, ...]], None],
    populations: Mapping[str, Population],
    cohort: str,
    name: str,
) -> None:
    """State the counts of a filtered population as sums of cells of the cohort, and tie those cells.

    Each count of the population is the sum of the cells of the cohort over the chosen levels, with one
    cell for each combination of levels when several variables filter. These cells are tied to their
    margins as :class:`_Cells` has it. A count that is brought in is declared like any other, and so it is
    judged.
    """
    population = populations[name]
    cells = _Cells(out, sums, {**population.variables, **populations[cohort].variables}, cohort, True)
    chosen = [
        dict(zip(population.where, combination, strict=True))
        for combination in itertools.product(*population.where.values())
    ]
    for count in out.keys:
        head, terms = _terms(count)
        if head == name:
            cells.state(count, tuple(cells.cell({**terms, **choice}) for choice in chosen))
    cells.close()


def _named(joint: Any) -> tuple[tuple[str, ...], ...]:
    """The groups of variables that ``joint`` names, or an error that says what is wrong with it."""
    if isinstance(joint, str):
        raise TypeError("joint takes groups of variables, and a text is not a group of them")
    groups: list[tuple[str, ...]] = []
    for group in joint:
        if isinstance(group, str):
            raise TypeError("joint takes groups of variables, and a group is given as the names in it")
        names = tuple(group)
        if not all(isinstance(name, str) for name in names):
            raise TypeError("joint takes groups of variables, and a variable is given by its name")
        if len(names) < 2 or len(set(names)) != len(names):
            raise ValueError("a joint table is of two or more variables, each named once")
        groups.append(names)
    return tuple(groups)


def _join(
    out: Reader,
    sums: dict[tuple[str, tuple[str, ...]], None],
    levels: Mapping[str, tuple[str, ...]],
    cohort: str,
    group: tuple[str, ...],
) -> None:
    """Require that one table of a group of variables of the cohort exists, and tie its cells.

    The cells of the joint table are tied to their margins as :class:`_Cells` has it. A count that this
    brings in carries relations and is not judged, so the same counts are judged with it and without it.
    """
    cells = _Cells(out, sums, levels, cohort, False)
    for combination in itertools.product(*(levels[name] for name in group)):
        cells.cell(dict(zip(group, combination, strict=True)))
    cells.close()


def reader(*releases: Release, cohort_size: int | None = None, joint: Iterable[Iterable[str]] = ()) -> Reader:
    """What a reader who holds these releases knows, as a :class:`geniekit.aggregate.audit.Reader`.

    ``cohort_size`` is the published number of patients in the cohort. It is a statement about the one
    population that is not declared as a subset of another. A summed margin states no count: it follows
    from the cells of its table, and the reader takes nothing more from it. The reader takes nothing from
    files of statistics either: what a median or an estimate tells about a count is outside it.

    For a population that declares by what it is defined, the reader states each of its counts as a sum of
    cells of the cohort and ties those cells to their margins, one variable at a time. A table of all
    patients and a table of some of them are thereby held together through the counts that they share.
    The reader sums over one variable at a time, and it does not require that one joint table of all
    variables of the cohort exists.

    ``joint`` makes the reader stronger. It names groups of two or more variables of the cohort, and for
    each group the reader requires that one table of all its variables exists: the cells of that table are
    counts of the cohort, and they sum, one variable at a time, to the counts with fewer of the variables.
    A count that this brings in carries relations and is not judged, so the same counts are judged with
    ``joint`` and without it. For three variables of which each pair has a two-way table in the releases,
    the reader then holds a three-way table whose two-way margins agree with those tables.
    """
    if not releases:
        raise ValueError("at least one release is needed")
    for release in releases:
        check(release)
    populations = _together(releases)
    out = Reader()
    for name, population in populations.items():
        out.count(name)
        if population.subset_of is None and cohort_size is not None:
            out.shown(name, cohort_size)
    sums: dict[tuple[str, tuple[str, ...]], None] = {}
    for release in releases:
        for table in release.tables.values():
            grid = _grid(release.populations, table)
            stated = set(_stated(release, grid))
            for row in grid:
                for count in row:
                    if count in stated:
                        _state(out, release, count, table.counts[count])
                    else:
                        out.count(count)
            for relation in _sums(grid):
                sums.setdefault(relation)
    for total, parts in sums:
        out.total(total, parts)
    stated = out.keys
    known = set(stated)
    for name in populations:
        for ancestor in _ancestors(populations, name):
            for count in stated:
                head, bar, terms = count.partition("|")
                if head == name and ancestor + bar + terms in known:
                    out.difference(f"{ancestor}-{count}", ancestor + bar + terms, count)
    cohort = next(name for name, population in populations.items() if population.subset_of is None)
    for name, population in populations.items():
        if population.where:
            _tie(out, sums, populations, cohort, name)
    levels = populations[cohort].variables
    for group in _named(joint):
        for name in group:
            if name not in levels:
                raise ValueError(f"joint: {name!r} is not a variable of the cohort in these releases")
        _join(out, sums, levels, cohort, group)
    return out


# ----------------------------------------------------------------------------- the audit
@dataclass(frozen=True)
class Audit:
    """The outcome of :func:`audit`: the threshold, what was held, and the reader's findings.

    ``joint`` holds the groups of variables for which the reader required a joint table. It is empty for
    the reader that links tables through the counts that they state and through nothing else.
    """

    k: int
    cohort_size: int | None
    releases: int
    result: Result
    joint: tuple[tuple[str, ...], ...] = ()

    @property
    def passes(self) -> bool | None:
        """True when every count passes, False when one fails or no counts fit, None otherwise."""
        return self.result.passes

    @property
    def verdict(self) -> str:
        """``"pass"``, ``"fail"`` or ``"unsettled"``."""
        return {True: "pass", False: "fail", None: "unsettled"}[self.result.passes]

    @property
    def exit_code(self) -> int:
        """0 for a pass, 1 for a fail, 2 when questions were left open."""
        return {True: 0, False: 1, None: 2}[self.result.passes]

    def summary(self) -> str:
        """The outcome in a few lines of text."""
        held = "1 release" if self.releases == 1 else f"{self.releases} releases held together"
        size = "not given" if self.cohort_size is None else str(self.cohort_size)
        lines = [
            f"verdict: {self.verdict}",
            f"audited: {held}, threshold k = {self.k}, published cohort size {size}",
            f"counts judged: {len(self.result.findings)}",
        ]
        if self.joint:
            groups = "; ".join(" by ".join(group) for group in self.joint)
            lines.insert(2, f"joint tables required: {groups}")
        if self.result.consistent is False:
            lines.append(
                "the statements contradict each other: no assignment of the counts agrees with all of them"
            )
        elif self.result.failing:
            lines.append(f"counts that fail: {len(self.result.failing)}")
            lines += [f"  {count}" for count in self.result.failing]
        if self.result.unsettled:
            lines.append(f"questions left open: {self.result.unsettled}")
        return "\n".join(lines)


def audit(
    *sources: Release | str | os.PathLike[str],
    k: int | None = None,
    cohort_size: int | None = None,
    joint: Iterable[Iterable[str]] = (),
    values: str = "sensitive",
    time_limit: float | None = 10.0,
    solver: Solver | None = None,
    arithmetic: bool = True,
) -> Audit:
    """Audit one release, or several held together, against the reader of :mod:`geniekit.aggregate.audit`.

    A source is a :class:`Release` or the folder of one. ``k`` is the threshold of the audit; left out, it
    is the one that the releases declare, and they must then declare the same. ``joint`` names groups of
    variables of the cohort for which the reader requires a joint table, as :func:`reader` has it; the
    same counts are judged with it and without it, and the audit that comes back says what was required.
    The other options are those of :func:`geniekit.aggregate.audit.solve`. A release that is malformed
    raises :class:`FormatError`.
    """
    releases = [source if isinstance(source, Release) else read(source) for source in sources]
    if not releases:
        raise ValueError("at least one release is needed")
    if k is None:
        declared = {release.k for release in releases}
        if len(declared) != 1:
            raise ValueError("the releases declare different thresholds, so k must be given")
        k = declared.pop()
    groups = _named(joint)
    held = reader(*releases, cohort_size=cohort_size, joint=groups)
    result = solve(held, k, values=values, time_limit=time_limit, solver=solver, arithmetic=arithmetic)
    return Audit(k=result.k, cohort_size=cohort_size, releases=len(releases), result=result, joint=groups)

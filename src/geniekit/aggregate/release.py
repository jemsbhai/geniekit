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

A release that rounds can declare its margins as summed. Each margin is then the sum of the cells that are
shown under it, and it is hidden when no cell under it is shown. Such a margin follows from the cells of
its table, so it states nothing about the count in whose place it stands. The reader holds that count by
the tables in which it is a cell and by the sums.

:func:`read` is strict: a field, a file or a cell that the format does not account for makes the release
malformed. :func:`reader` turns one or more releases into a :class:`geniekit.aggregate.audit.Reader` and
derives every relation from the declarations. The cells of a classification sum to its margins, and the
margins to the size of the population. For a population declared as a subset of another, the difference of
every pair of corresponding counts is a count of its own, whether the two populations are printed in one
release or in two. :func:`audit` solves and reports.
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .audit import Reader, Result, Solver, solve

__all__ = [
    "FORMAT",
    "MARKER",
    "SUMMED",
    "Audit",
    "FormatError",
    "Population",
    "Release",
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
SUMMED = "summed"

_POPULATION = re.compile(r"[a-z][a-z0-9_]*\Z")
_VARIABLE = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")
_TABLE = re.compile(r"[a-z0-9][a-z0-9_-]*\Z")
_INTEGER = re.compile(r"(0|[1-9][0-9]*)\Z")
_RESERVED = frozenset("|&=")
_TOTAL = "total"
_COUNT = "count"


class FormatError(ValueError):
    """Raised for a release that does not follow the format, and for releases that do not fit together."""


# ----------------------------------------------------------------------------- the release in memory
@dataclass(frozen=True)
class Population:
    """A base population: a label, the full list of levels of each variable, and the population it is part of.

    Patients with no value for a variable form a level of their own, so the levels of a variable always
    cover the population. ``subset_of`` names the population that this one is a part of; the one population
    without it is the cohort.
    """

    label: str
    variables: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    subset_of: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.variables, Mapping):
            fixed = {
                name: levels if isinstance(levels, str) else tuple(levels)
                for name, levels in self.variables.items()
            }
            object.__setattr__(self, "variables", fixed)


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
class Release:
    """What a policy releases: the declarations of the log, and the tables.

    ``hidden`` holds the bounds that the policy gives a hidden count, the upper one being None when there
    is none. ``rounding`` is None when a shown count is exact, and otherwise the base to whose multiples
    shown counts are rounded and the limit up to which counts are hidden instead. ``margins`` is None when
    a margin is a count like any other, and :data:`SUMMED` when each margin is the sum of the cells that
    are shown under it, which needs rounding.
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

    def __post_init__(self) -> None:
        for name in ("populations", "tables"):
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


# ----------------------------------------------------------------------------- what the format demands
def _need(condition: object, message: str) -> None:
    if not condition:
        raise FormatError(message)


def _is_count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_text(value: object) -> bool:
    return isinstance(value, str) and value != "" and value == value.strip() and value.isprintable()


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


def check(release: Release) -> None:
    """Raise :class:`FormatError` unless a release follows the format."""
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
        entry["variables"] = {variable: list(levels) for variable, levels in population.variables.items()}
        populations[name] = entry
    tables: dict[str, object] = {}
    for name, table in release.tables.items():
        layout = {"population": table.population, "rows": table.rows}
        if table.columns is not None:
            layout["columns"] = table.columns
        tables[name] = layout
    return {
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


def write(release: Release, folder: str | os.PathLike[str]) -> None:
    """Write a release to a folder that does not exist yet or is empty."""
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


def read(folder: str | os.PathLike[str]) -> Release:
    """Read a release from its folder, or raise :class:`FormatError`.

    The folder must hold ``release.json`` and ``tables`` and nothing else, and ``tables`` one file for
    every declared table and nothing else.
    """
    source = Path(folder)
    _need(source.is_dir(), f"{source.name}: not a folder")
    found = sorted(entry.name for entry in source.iterdir())
    _need(
        found == ["release.json", "tables"]
        and (source / "release.json").is_file()
        and (source / "tables").is_dir(),
        f"a release folder holds the file release.json and the folder tables and nothing else, not {found}",
    )
    try:
        text = (source / "release.json").read_text(encoding="utf-8")
        loaded = json.loads(text, object_pairs_hook=_no_duplicates)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FormatError(f"release.json cannot be read: {exc}") from exc
    top = ("format", "cohort", "unit", "policy", "k", "marker", "hidden", "shown", "populations", "tables")
    log = _fields(loaded, top, (), "release.json")
    _need(log["format"] == FORMAT, f"release.json: the format must be {FORMAT}")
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
        entry = _fields(value, ("label", "variables"), ("subset_of",), f"release.json, population {name}")
        variables = entry["variables"]
        _need(
            isinstance(variables, dict) and all(isinstance(levels, list) for levels in variables.values()),
            f"release.json, population {name}: each variable needs its list of levels",
        )
        _need(entry.get("subset_of", "") is not None, f"release.json, population {name}: subset_of is empty")
        populations[name] = Population(entry["label"], variables, entry.get("subset_of"))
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
                known.label == population.label and known.subset_of == population.subset_of,
                f"population {name} is declared differently in two releases",
            )
            for variable, levels in population.variables.items():
                _need(
                    known.variables.get(variable, levels) == levels,
                    f"population {name}, variable {variable}: two releases list different levels",
                )
            merged[name] = Population(
                known.label, {**known.variables, **population.variables}, known.subset_of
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


def reader(*releases: Release, cohort_size: int | None = None) -> Reader:
    """What a reader who holds these releases knows, as a :class:`geniekit.aggregate.audit.Reader`.

    ``cohort_size`` is the published number of patients in the cohort. It is a statement about the one
    population that is not declared as a subset of another. A summed margin states no count: it follows
    from the cells of its table, and the reader takes nothing more from it.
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
    return out


# ----------------------------------------------------------------------------- the audit
@dataclass(frozen=True)
class Audit:
    """The outcome of :func:`audit`: the threshold, what was held, and the reader's findings."""

    k: int
    cohort_size: int | None
    releases: int
    result: Result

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
    values: str = "sensitive",
    time_limit: float | None = 10.0,
    solver: Solver | None = None,
    arithmetic: bool = True,
) -> Audit:
    """Audit one release, or several held together, against the reader of :mod:`geniekit.aggregate.audit`.

    A source is a :class:`Release` or the folder of one. ``k`` is the threshold of the audit; left out, it
    is the one that the releases declare, and they must then declare the same. The other options are those
    of :func:`geniekit.aggregate.audit.solve`. A release that is malformed raises :class:`FormatError`.
    """
    releases = [source if isinstance(source, Release) else read(source) for source in sources]
    if not releases:
        raise ValueError("at least one release is needed")
    if k is None:
        declared = {release.k for release in releases}
        if len(declared) != 1:
            raise ValueError("the releases declare different thresholds, so k must be given")
        k = declared.pop()
    held = reader(*releases, cohort_size=cohort_size)
    result = solve(held, k, values=values, time_limit=time_limit, solver=solver, arithmetic=arithmetic)
    return Audit(k=result.k, cohort_size=cohort_size, releases=len(releases), result=result)

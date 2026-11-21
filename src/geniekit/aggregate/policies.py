"""Release policies: from the true tables of a cohort to a release.

A policy decides, for every count of a :class:`geniekit.aggregate.model.Truth`, whether it is shown, and
how. Three policies need no search. Each applies one rule to every count taken alone:

* ``primary`` hides the counts from 1 to k-1 and shows every other count as it is.
* ``round-independent`` hides the counts from 1 to a limit and rounds every other count, margins included,
  to the nearest multiple of a base, halves up. The limit is the largest count whose rounded value could
  stand for a count from 1 to k-1.
* ``round-summed`` hides and rounds the cells in the same way and prints each margin as the sum of the
  rounded cells that are shown under it, so that every table adds up.

:func:`rule` gives the rule of a policy for one count, :func:`primary`, :func:`round_independent` and
:func:`round_summed` apply it to a truth, and :func:`from_pattern` builds a release from a set of counts to
hide that was chosen elsewhere, for example by another tool. A zero is never hidden by a rule.

Two policies search. :func:`audited_suppression` starts from ``primary`` and :func:`audited_rounding` from
``round-summed``. Each hides further counts, round after round, until the audit of the release passes or
nothing is left that could help.

A truth can hold statistics that are not functions of counts, such as a median. Every policy treats them
alike: a line of statistics is released as it is when every count that it rests on is shown, and it is
withheld otherwise. No policy changes a value.

Every release made here is true for its truth: the true value of each count lies within what the reader of
the release is told about that count. Whether a release protects its small counts is another question, and
the audit of :mod:`geniekit.aggregate.release` answers it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from numbers import Integral

from . import model, release
from .audit import Reader, Solver
from .model import Truth
from .release import Audit, Release, Statistics, Table

__all__ = [
    "BASES",
    "ROUNDING",
    "ZEROS",
    "Rule",
    "audited_rounding",
    "audited_suppression",
    "from_pattern",
    "primary",
    "round_independent",
    "round_summed",
    "rule",
]

# the base to whose multiples counts are rounded, for the thresholds at which it is fixed
BASES = {5: 5, 11: 10}
# the policies that hide and round by one rule for a count taken alone; the second sums its margins
ROUNDING = ("round-independent", "round-summed")
# what an audited policy does with a zero: it is always shown, or it can be hidden like any other count
ZEROS = ("shown", "hideable")


def _integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer, not {type(value).__name__}")
    return int(value)


def _rounded(count: int, base: int) -> int:
    """The nearest multiple of the base, halves up."""
    return base * ((count + base // 2) // base)


@dataclass(frozen=True)
class Rule:
    """What a policy does with a count taken alone, and what a reader is told about it.

    ``hidden`` holds the bounds of a hidden count, and a count within them is hidden. ``rounding`` is None
    when a shown count is exact, and otherwise the base and the limit, as a release declares them.
    ``margins`` is None when a margin is a count like any other, and ``"summed"`` when the policy prints
    each margin as the sum of the cells that are shown under it.
    """

    policy: str
    k: int
    hidden: tuple[int, int | None]
    rounding: tuple[int, int] | None = None
    margins: str | None = None

    def show(self, count: int) -> int | None:
        """The number that is printed for a count, or None when the count is hidden."""
        count = _integer(count, "a count")
        if count < 0:
            raise ValueError("a count cannot be negative")
        low, high = self.hidden
        if low <= count and (high is None or count <= high):
            return None
        return count if self.rounding is None else _rounded(count, self.rounding[0])


def rule(name: str, k: int, base: int | None = None) -> Rule:
    """The rule that the policy ``name`` applies to one count at threshold ``k``.

    ``base`` is for ``round-independent`` and ``round-summed`` only. Left out, it is 5 at k = 5 and 10 at
    k = 11, and at any other threshold it has to be given.
    """
    k = _integer(k, "k")
    if k < 3:
        raise ValueError("k must be at least 3, so that the sensitive range holds two values or more")
    if name == "primary":
        if base is not None:
            raise ValueError("primary rounds nothing, so it takes no base")
        return Rule("primary", k, (1, k - 1))
    if name in ROUNDING:
        if base is None:
            if k not in BASES:
                raise ValueError(f"no base is fixed for k = {k}, so one has to be given")
            base = BASES[k]
        base = _integer(base, "the base")
        if base < 2:
            raise ValueError("the base must be at least 2")
        limit = _rounded(k - 1, base) + (base - 1) // 2
        return Rule(name, k, (1, limit), (base, limit), release.SUMMED if name == "round-summed" else None)
    raise ValueError(f"no rule for one count goes by the name {name!r}")


def _cells(truth: Truth) -> set[str]:
    """The keys of the counts that are a cell in at least one table of a truth."""
    return {
        key
        for table in truth.tables.values()
        for key in release._cells(release._grid(truth.populations, table))
    }


def _tables(truth: Truth, printed: Callable[[str, int], int | None], margins: str | None) -> dict[str, Table]:
    """The tables of a release: what ``printed`` gives for the key and the true value of each count.

    With summed margins ``printed`` is asked about the cells alone. Each margin is then the sum of the cells
    that are shown under it, and it is hidden when none of them is shown.
    """
    tables: dict[str, Table] = {}
    for name, table in truth.tables.items():
        counts: dict[str, int | None]
        if margins is None:
            counts = {key: printed(key, value) for key, value in table.counts.items()}
        else:
            grid = release._grid(truth.populations, table)
            counts = {key: printed(key, table.counts[key]) for key in release._cells(grid)}
            for margin, cells in release._under(grid):
                shown = [value for value in (counts[cell] for cell in cells) if value is not None]
                counts[margin] = sum(shown) if shown else None
        tables[name] = Table(table.population, table.rows, table.columns, counts)
    return tables


def _with_statistics(truth: Truth, shown: Release) -> Release:
    """A release with the statistics of its truth, each line released or withheld by the one rule.

    A line keeps its values when the release shows every count that the line rests on, and it is withheld
    when the release hides one of them.
    """
    if not truth.statistics:
        return shown
    hidden = release._hidden(shown)
    files = {
        name: Statistics(
            statistics.label,
            statistics.columns,
            statistics.rests_on,
            {
                label: None if any(count in hidden for count in counts) else statistics.values[label]
                for label, counts in statistics.rests_on.items()
            },
        )
        for name, statistics in truth.statistics.items()
    }
    return replace(shown, statistics=files)


def _apply(truth: Truth, by: Rule) -> Release:
    model.check(truth)
    out = Release(
        cohort=truth.cohort,
        unit=truth.unit,
        policy=by.policy,
        k=by.k,
        hidden=by.hidden,
        populations=truth.populations,
        tables=_tables(truth, lambda key, value: by.show(value), by.margins),
        rounding=by.rounding,
        margins=by.margins,
    )
    out = _with_statistics(truth, out)
    release.check(out)
    return out


def primary(truth: Truth, k: int) -> Release:
    """Hide every count from 1 to k-1, in cells, margins and population sizes alike; show the others."""
    return _apply(truth, rule("primary", k))


def round_independent(truth: Truth, k: int, base: int | None = None) -> Release:
    """Hide every count from 1 to the limit of the rule, and round every other count on its own."""
    return _apply(truth, rule("round-independent", k, base))


def round_summed(truth: Truth, k: int, base: int | None = None) -> Release:
    """Hide and round every cell as :func:`round_independent` does, and print each margin as a sum.

    A margin is the sum of the rounded cells that are shown under it, so every table adds up, and it is
    hidden when no cell under it is shown. The release declares its margins as summed. A summed margin tells
    the reader nothing that the cells of its table do not: a count that is a margin in one table is held by
    the table in which it is a cell.
    """
    return _apply(truth, rule("round-summed", k, base))


def from_pattern(
    truth: Truth,
    hide: Iterable[str],
    *,
    policy: str,
    k: int,
    hidden: tuple[int, int | None],
    rounding: tuple[int, int] | None = None,
    margins: str | None = None,
) -> Release:
    """A release that hides the counts with the keys in ``hide`` and shows every other count.

    ``policy``, ``k``, ``hidden``, ``rounding`` and ``margins`` are what the release declares. A shown count
    is exact, or rounded when ``rounding`` gives a base and a limit. A count is hidden in every table that
    holds it. With ``margins="summed"``, which needs rounding, a count is hidden wherever it is a cell, and
    each margin is the sum of the cells that are shown under it.

    The release has to be true. A pattern is refused when the true value of a count to hide lies outside the
    bounds in ``hidden``, and when rounding would show a count from 1 to the limit. The error names the count
    and does not show its value.

    A line of the statistics of the truth is released when the pattern leaves every count that it rests on
    to be shown, and it is withheld otherwise.
    """
    model.check(truth)
    head = Release(
        cohort=truth.cohort,
        unit=truth.unit,
        policy=policy,
        k=k,
        hidden=hidden,
        populations=truth.populations,
        tables={},
        rounding=rounding,
        margins=margins,
    )
    release._check_head(head)
    counts = truth.counts
    # under summed margins a count is printed as a count only where it is a cell
    as_count = set(counts) if head.margins is None else _cells(truth)
    pattern = set(hide)
    for key in pattern:
        if key not in counts:
            raise KeyError(key)
    low, high = head.hidden
    for key, value in counts.items():
        if key in pattern:
            if value < low or (high is not None and value > high):
                raise ValueError(
                    f"{key}: the true count is not within the bounds that the release states for a "
                    "hidden count"
                )
        elif head.rounding is not None and 1 <= value <= head.rounding[1] and key in as_count:
            raise ValueError(
                f"{key}: the rounding rule hides this count, and the pattern leaves it to be shown"
            )

    def printed(key: str, value: int) -> int | None:
        if key in pattern:
            return None
        return value if head.rounding is None else _rounded(value, head.rounding[0])

    out = Release(
        cohort=truth.cohort,
        unit=truth.unit,
        policy=policy,
        k=k,
        hidden=head.hidden,
        populations=truth.populations,
        tables=_tables(truth, printed, head.margins),
        rounding=head.rounding,
        margins=head.margins,
    )
    out = _with_statistics(truth, out)
    release.check(out)
    return out


def audited_suppression(
    truth: Truth,
    k: int,
    *,
    cohort_size: int | None = None,
    zeros: str = "shown",
    standing: Sequence[Release] = (),
    time_limit: float | None = 10.0,
    solver: Solver | None = None,
) -> tuple[Release, Audit]:
    """Hide the counts from 1 to k-1, then further counts, round after round, until the audit passes.

    Returns the release and its audit. In each round the release is audited, together with the releases in
    ``standing``, which are held with it and are not changed. For every count that fails, one further count
    is hidden: of the shown counts of this truth that are tied to the failing count through declared sums and
    hidden counts, the one with the fewest patients, and of several the one whose key comes first. The
    published ``cohort_size`` is never hidden. The policy ends when the audit passes, when it leaves a
    question open, or when nothing is left to hide that is tied to a failing count; the audit that comes back
    says which.

    ``zeros`` chooses the rule that the reader is told. With ``"shown"`` a zero is never hidden and a hidden
    count is at least 1. A small total with two or more parts that are not zero can then not pass, because it
    is known to be at least 2, and the release that comes back fails on it. With ``"hideable"`` a zero is
    chosen like any other count and a hidden count is zero or more.

    Which counts are hidden beyond the small ones depends on the true values. A reader who knows this rule of
    choice can learn more than the reader of the audit, which does not use it.
    """
    if not isinstance(zeros, str) or zeros not in ZEROS:
        raise ValueError(f"zeros must be one of {ZEROS}, not {zeros!r}")
    lower = 1 if zeros == "shown" else 0
    small = rule("primary", k)
    model.check(truth)
    counts = truth.counts
    cohort = next(name for name, population in truth.populations.items() if population.subset_of is None)
    pattern = {key for key, value in counts.items() if small.show(value) is None}
    while True:
        shown = from_pattern(truth, pattern, policy="audited-suppression", k=small.k, hidden=(lower, None))
        held = release.reader(*standing, shown, cohort_size=cohort_size)
        report = release.audit(
            *standing, shown, k=small.k, cohort_size=cohort_size, time_limit=time_limit, solver=solver
        )
        if report.passes is not False:
            return shown, report
        links: dict[str, set[str]] = {key: set() for key in held.keys}
        for total, parts in held._totals:
            for key in (total, *parts):
                links[key].update(other for other in (total, *parts) if other != key)
        loose = {key for key in held.keys if held.bounds(key)[0] != held.bounds(key)[1]}
        open_to_hiding = {
            key
            for key, value in counts.items()
            if key not in pattern and value >= lower and not (key == cohort and cohort_size is not None)
        }
        more: set[str] = set()
        for failing in report.result.failing:
            seen, frontier, boundary = {failing}, [failing], set()
            while frontier:
                for other in links[frontier.pop()]:
                    if other in seen:
                        continue
                    seen.add(other)
                    if other in loose:
                        frontier.append(other)
                    elif other in open_to_hiding:
                        boundary.add(other)
            if boundary:
                more.add(min(boundary, key=lambda key: (counts[key], key)))
        if not more:
            return shown, report
        pattern |= more


def _tied(
    failing: Iterable[str],
    held: Reader,
    counts: Mapping[str, int],
    open_to_hiding: set[str],
    printed: set[str],
) -> set[str]:
    """For each failing count, the count to hide next: the one tied to it that has the fewest patients.

    A count is tied to a failing count when a chain of declared sums leads from the one to the other through
    counts that are not shown, which are the hidden counts and the counts that no table states. The chain
    ends at a shown count, and that count is a candidate when it is open to hiding. Of the candidates the
    one with the fewest patients is taken, and of several the one whose key comes first.
    """
    links: dict[str, set[str]] = {key: set() for key in held.keys}
    for total, parts in held._totals:
        for key in (total, *parts):
            links[key].update(other for other in (total, *parts) if other != key)
    passable = {key for key in held.keys if held.bounds(key)[0] != held.bounds(key)[1]} - printed
    more: set[str] = set()
    for start in failing:
        seen, frontier, boundary = {start}, [start], set()
        while frontier:
            for other in links[frontier.pop()]:
                if other in seen:
                    continue
                seen.add(other)
                if other in open_to_hiding:
                    boundary.add(other)
                elif other in passable:
                    frontier.append(other)
        if boundary:
            more.add(min(boundary, key=lambda key: (counts[key], key)))
    return more


def audited_rounding(
    truth: Truth,
    k: int,
    *,
    base: int | None = None,
    cohort_size: int | None = None,
    zeros: str = "shown",
    standing: Sequence[Release] = (),
    time_limit: float | None = 10.0,
    solver: Solver | None = None,
) -> tuple[Release, Audit]:
    """Round with summed margins, then redact further cells, round after round, until the audit passes.

    Returns the release and its audit. The start is what :func:`round_summed` prints: the cells from 1 to
    the limit are redacted, every other cell is rounded, and each margin is the sum of the cells shown under
    it. In each round the release is audited, together with the releases in ``standing``, which are held
    with it and are not changed. For every count that fails, one further cell is redacted: of the shown
    cells of this truth that are tied to the failing count through declared sums and counts that are not
    shown, the one with the fewest patients, and of several the one whose key comes first. The policy ends
    when the audit passes, when it leaves a question open, or when nothing is left to redact that is tied to
    a failing count; the audit that comes back says which.

    ``zeros`` chooses the rule that the reader is told, as in :func:`audited_suppression`. With ``"shown"``
    a zero is never redacted and a redacted count is at least 1. A small total with two or more parts that
    are not zero can then not pass, because it is known to be at least 2. With ``"hideable"`` a zero is
    chosen like any other count and a redacted count is zero or more. In both cases a shown count is read
    as under rounding, and a shown zero is a zero.

    Which cells are redacted beyond those up to the limit depends on the true values. A reader who knows
    this rule of choice can learn more than the reader of the audit, which does not use it.
    """
    if not isinstance(zeros, str) or zeros not in ZEROS:
        raise ValueError(f"zeros must be one of {ZEROS}, not {zeros!r}")
    lower = 1 if zeros == "shown" else 0
    start = rule("round-summed", k, base)
    model.check(truth)
    counts = truth.counts
    cells = _cells(truth)
    pattern = {key for key, value in counts.items() if start.show(value) is None}
    while True:
        shown = from_pattern(
            truth,
            pattern,
            policy="audited-rounding",
            k=start.k,
            hidden=(lower, None),
            rounding=start.rounding,
            margins=start.margins,
        )
        held = release.reader(*standing, shown, cohort_size=cohort_size)
        report = release.audit(
            *standing, shown, k=start.k, cohort_size=cohort_size, time_limit=time_limit, solver=solver
        )
        if report.passes is not False:
            return shown, report
        printed = {
            key
            for made in (*standing, shown)
            for table in made.tables.values()
            for key in release._stated(made, release._grid(made.populations, table))
            if table.counts[key] is not None
        }
        open_to_hiding = {key for key in cells if key not in pattern and counts[key] >= lower}
        more = _tied(report.result.failing, held, counts, open_to_hiding, printed)
        if not more:
            return shown, report
        pattern |= more

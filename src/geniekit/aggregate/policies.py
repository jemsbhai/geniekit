"""Release policies: from the true tables of a cohort to a release.

A policy decides, for every count of a :class:`geniekit.aggregate.model.Truth`, whether it is shown, and
how. The policies here need no search. Each applies one rule to every count taken alone:

* ``primary`` hides the counts from 1 to k-1 and shows every other count as it is.
* ``round-independent`` hides the counts from 1 to a limit and rounds every other count, margins included,
  to the nearest multiple of a base, halves up. The limit is the largest count whose rounded value could
  stand for a count from 1 to k-1.

:func:`rule` gives the rule of a policy for one count, :func:`primary` and :func:`round_independent` apply
it to a truth, and :func:`from_pattern` builds a release from a set of counts to hide that was chosen
elsewhere, for example by another tool. A zero is never hidden by a rule.

Every release made here is true for its truth: the true value of each count lies within what the reader of
the release is told about that count. Whether a release protects its small counts is another question, and
the audit of :mod:`geniekit.aggregate.release` answers it.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from numbers import Integral

from . import model, release
from .audit import Solver
from .model import Truth
from .release import Audit, Release, Table

__all__ = [
    "BASES",
    "ZEROS",
    "Rule",
    "audited_suppression",
    "from_pattern",
    "primary",
    "round_independent",
    "rule",
]

# the base to whose multiples counts are rounded, for the thresholds at which it is fixed
BASES = {5: 5, 11: 10}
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
    """

    policy: str
    k: int
    hidden: tuple[int, int | None]
    rounding: tuple[int, int] | None = None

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

    ``base`` is for ``round-independent`` only. Left out, it is 5 at k = 5 and 10 at k = 11, and at any other
    threshold it has to be given.
    """
    k = _integer(k, "k")
    if k < 3:
        raise ValueError("k must be at least 3, so that the sensitive range holds two values or more")
    if name == "primary":
        if base is not None:
            raise ValueError("primary rounds nothing, so it takes no base")
        return Rule("primary", k, (1, k - 1))
    if name == "round-independent":
        if base is None:
            if k not in BASES:
                raise ValueError(f"no base is fixed for k = {k}, so one has to be given")
            base = BASES[k]
        base = _integer(base, "the base")
        if base < 2:
            raise ValueError("the base must be at least 2")
        limit = _rounded(k - 1, base) + (base - 1) // 2
        return Rule("round-independent", k, (1, limit), (base, limit))
    raise ValueError(f"no rule for one count goes by the name {name!r}")


def _apply(truth: Truth, by: Rule) -> Release:
    model.check(truth)
    tables = {
        name: Table(
            table.population,
            table.rows,
            table.columns,
            {key: by.show(value) for key, value in table.counts.items()},
        )
        for name, table in truth.tables.items()
    }
    out = Release(
        cohort=truth.cohort,
        unit=truth.unit,
        policy=by.policy,
        k=by.k,
        hidden=by.hidden,
        populations=truth.populations,
        tables=tables,
        rounding=by.rounding,
    )
    release.check(out)
    return out


def primary(truth: Truth, k: int) -> Release:
    """Hide every count from 1 to k-1, in cells, margins and population sizes alike; show the others."""
    return _apply(truth, rule("primary", k))


def round_independent(truth: Truth, k: int, base: int | None = None) -> Release:
    """Hide every count from 1 to the limit of the rule, and round every other count on its own."""
    return _apply(truth, rule("round-independent", k, base))


def from_pattern(
    truth: Truth,
    hide: Iterable[str],
    *,
    policy: str,
    k: int,
    hidden: tuple[int, int | None],
    rounding: tuple[int, int] | None = None,
) -> Release:
    """A release that hides the counts with the keys in ``hide`` and shows every other count.

    ``policy``, ``k``, ``hidden`` and ``rounding`` are what the release declares. A shown count is exact, or
    rounded when ``rounding`` gives a base and a limit. A count is hidden in every table that holds it.

    The release has to be true. A pattern is refused when the true value of a count to hide lies outside the
    bounds in ``hidden``, and when rounding would show a count from 1 to the limit. The error names the count
    and does not show its value.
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
    )
    release._check_head(head)
    counts = truth.counts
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
        elif head.rounding is not None and 1 <= value <= head.rounding[1]:
            raise ValueError(
                f"{key}: the rounding rule hides this count, and the pattern leaves it to be shown"
            )

    def printed(key: str, value: int) -> int | None:
        if key in pattern:
            return None
        return value if head.rounding is None else _rounded(value, head.rounding[0])

    tables = {
        name: Table(
            table.population,
            table.rows,
            table.columns,
            {key: printed(key, value) for key, value in table.counts.items()},
        )
        for name, table in truth.tables.items()
    }
    out = Release(
        cohort=truth.cohort,
        unit=truth.unit,
        policy=policy,
        k=k,
        hidden=head.hidden,
        populations=truth.populations,
        tables=tables,
        rounding=head.rounding,
    )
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

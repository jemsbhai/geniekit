"""What a reader of an aggregate release can work out about the counts in it.

A release shows some counts, hides others and declares how they relate: the cells of a classification sum
to its margins, and a subset is no larger than its superset. The reader described here holds one or more
releases and nothing else about the patients. A value is possible for a count when at least one assignment
of non-negative integers to all counts agrees with everything the reader knows and gives the count that
value.

:class:`Reader` collects what the reader knows. :func:`solve` then decides, for every count, whether 0 is
possible, which of the values 1 to k-1 are possible, and whether some value from k upward is possible. A
count passes when none of the values 1 to k-1 is possible or all of them are, and a release passes when
every count does. :func:`outcome` says what became of a count whose true value is known.

How a verdict is reached:

* A value is called possible only when an assignment of every count has been found and checked against
  every statement in exact integer arithmetic.
* A value is called impossible when it lies outside the bounds that follow from the statements by integer
  interval arithmetic, or when the solver reports that no assignment exists. The second is the one verdict
  that is taken on trust.
* Anything else is unsettled. It is reported as such and is never read as a pass.

The interval arithmetic can be switched off with ``solve(..., arithmetic=False)``. A value is then ruled
out without the solver only when it lies outside the bounds stated for the count itself, and every other
verdict of impossible is the solver's report. Solving a release both ways and comparing the findings is a
check on the arithmetic and on the solver.

The reader is a stated one. It knows no patient and nothing about how the counts to hide were chosen. A
release that passes has met a criterion against this reader; it has not been shown to be safe against a
reader who knows more.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral
from operator import index as exact_integer
from types import MappingProxyType

__all__ = [
    "ABOVE",
    "FEASIBLE",
    "INFEASIBLE",
    "LIMIT",
    "Finding",
    "Program",
    "Reader",
    "Result",
    "highs",
    "outcome",
    "solve",
]

FEASIBLE = "feasible"
INFEASIBLE = "infeasible"
LIMIT = "limit"
ABOVE = "above"

_MODES = ("sensitive", "all")
_YES, _NO, _OPEN = "yes", "no", "open"


def _integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer, not {type(value).__name__}")
    return int(value)


# ----------------------------------------------------------------------------- what the reader knows
class Reader:
    """Everything one reader knows about a set of counts.

    Each count has a key. A statement about a count taken alone is a pair of bounds. A shown count has equal
    bounds. A hidden count has the bounds that its release policy gives a hidden count: 1 to k-1 when only
    small counts are hidden, 1 and no upper bound when further counts are hidden as well, 0 and no upper
    bound when nothing more is known. Statements about the same key add up, as when one table hides a
    margin that another table shows. Statements that contradict each other are kept: the reader then holds
    a release that cannot be true, and :func:`solve` reports it.

    Relations between counts are sums (:meth:`total`) and inclusions (:meth:`subset`).
    """

    def __init__(self) -> None:
        self._lower: dict[str, int] = {}
        self._upper: dict[str, int | None] = {}
        self._target: dict[str, bool] = {}
        self._totals: list[tuple[str, tuple[str, ...]]] = []
        self._subsets: list[tuple[str, str]] = []

    @property
    def keys(self) -> tuple[str, ...]:
        """The keys of the counts, in the order in which they were first stated."""
        return tuple(self._lower)

    def bounds(self, key: str) -> tuple[int, int | None]:
        """The bounds stated so far for one count; an upper bound of None means there is none."""
        return self._lower[key], self._upper[key]

    def count(self, key: str, lower: int = 0, upper: int | None = None, *, target: bool = True) -> str:
        """State that a count lies between ``lower`` and ``upper``, both included.

        ``target=False`` declares a count that helps to state relations and is not itself judged.
        """
        if not isinstance(key, str):
            raise TypeError(f"a count key must be a string, not {type(key).__name__}")
        if not key:
            raise ValueError("a count key cannot be empty")
        lower = _integer(lower, "lower")
        upper = None if upper is None else _integer(upper, "upper")
        if lower < 0:
            raise ValueError(f"{key}: a count cannot be negative")
        if upper is not None and upper < lower:
            raise ValueError(f"{key}: the upper bound {upper} is below the lower bound {lower}")
        if key not in self._lower:
            self._lower[key], self._upper[key], self._target[key] = lower, upper, bool(target)
            return key
        if self._target[key] != bool(target):
            raise ValueError(f"{key}: already declared with target={self._target[key]}")
        self._lower[key] = max(self._lower[key], lower)
        if upper is not None:
            known = self._upper[key]
            self._upper[key] = upper if known is None else min(known, upper)
        return key

    def shown(self, key: str, value: int) -> str:
        """State that a count is shown with its exact value."""
        value = _integer(value, "value")
        return self.count(key, value, value)

    def hidden(self, key: str, lower: int = 0, upper: int | None = None) -> str:
        """State that a count is hidden, with the bounds that the release policy gives a hidden count."""
        return self.count(key, lower, upper)

    def total(self, total: str, parts: Iterable[str]) -> None:
        """State that one count is the sum of others."""
        parts = tuple(parts)
        if not parts:
            raise ValueError(f"{total}: a sum needs at least one part")
        for key in (total, *parts):
            if key not in self._lower:
                raise KeyError(key)
        if len({total, *parts}) != len(parts) + 1:
            raise ValueError(f"{total}: a count appears twice in one sum")
        self._totals.append((total, parts))

    def subset(self, part: str, whole: str) -> None:
        """State that one count is no larger than another, as a subset is no larger than its superset."""
        for key in (part, whole):
            if key not in self._lower:
                raise KeyError(key)
        if part == whole:
            raise ValueError(f"{part}: a count cannot be a subset of itself")
        self._subsets.append((part, whole))

    def difference(self, key: str, minuend: str, subtrahend: str) -> str:
        """Declare the difference of two counts as a count of its own, which cannot be negative.

        This is how two releases are held together: the difference between a count of a population and
        the same count of a part of it is the count of the patients left out.
        """
        for name in (minuend, subtrahend):
            if name not in self._lower:
                raise KeyError(name)
        self.count(key)
        self.total(minuend, (subtrahend, key))
        return key


# ----------------------------------------------------------------------------- the solver
@dataclass(frozen=True)
class Program:
    """One question for a solver: do integers within the bounds exist that satisfy every row?

    ``lower`` and ``upper`` bound the unknowns in the order of ``keys``; an upper bound of None is absent.
    Each row is ``(terms, at_least, at_most)``, where ``terms`` holds ``(position, coefficient)`` pairs and
    the sum of coefficient times unknown must lie between the two limits; a limit of None is absent.
    """

    keys: tuple[str, ...]
    lower: tuple[int, ...]
    upper: tuple[int | None, ...]
    rows: tuple[tuple[tuple[tuple[int, int], ...], int | None, int | None], ...]


Solver = Callable[[Program, "float | None"], "tuple[str, Sequence[float] | None]"]


def highs(program: Program, time_limit: float | None = None) -> tuple[str, Sequence[float] | None]:
    """Answer a :class:`Program` with the HiGHS solver through ``scipy.optimize.milp``.

    Returns :data:`FEASIBLE` and the values of the unknowns, :data:`INFEASIBLE` and None, :data:`LIMIT` and
    None when the time limit (in seconds) was reached, or another text and None. SciPy is imported here and
    nowhere else, so that everything that needs no solver works without it.
    """
    try:
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import csr_array
    except ImportError as exc:
        raise ImportError(
            "the audit solves integer programs with SciPy, which is not installed; "
            "install it with: pip install geniekit[audit]"
        ) from exc
    n = len(program.keys)
    lower = np.array(program.lower, dtype=float)
    upper = np.array([np.inf if high is None else high for high in program.upper], dtype=float)
    constraints = None
    if program.rows:
        data, row_of, column_of, at_least, at_most = [], [], [], [], []
        for number, (terms, low, high) in enumerate(program.rows):
            for position, coefficient in terms:
                row_of.append(number)
                column_of.append(position)
                data.append(float(coefficient))
            at_least.append(-np.inf if low is None else float(low))
            at_most.append(np.inf if high is None else float(high))
        # 32-bit indices, whatever the platform default: SciPy 1.11 to 1.14 refuse 64-bit ones here
        places = (np.array(row_of, dtype=np.int32), np.array(column_of, dtype=np.int32))
        matrix = csr_array((np.array(data), places), shape=(len(program.rows), n))
        constraints = LinearConstraint(matrix, np.array(at_least), np.array(at_most))
    options: dict[str, object] = {"disp": False}
    if time_limit is not None:
        options["time_limit"] = float(time_limit)
    answer = milp(
        c=np.zeros(n),
        integrality=np.ones(n),
        bounds=Bounds(lower, upper),
        constraints=constraints,
        options=options,
    )
    if answer.status == 0 and answer.x is not None:
        return FEASIBLE, answer.x.tolist()
    if answer.status == 2:
        return INFEASIBLE, None
    if answer.status == 1:
        return LIMIT, None
    return f"other: {answer.message}", None


# ----------------------------------------------------------------------------- results
@dataclass(frozen=True)
class Finding:
    """What the reader can tell about one count at threshold ``k``.

    ``zero`` says whether 0 is possible and ``above`` whether some value from k upward is; each is None
    when unsettled. ``sensitive`` holds the possible values from 1 to k-1 and ``unsettled`` the values
    left open. ``feasible`` is the complete set of possible values when it was asked for and settled, and
    None otherwise. ``passes`` applies the criterion to this count: True when none of the values 1 to k-1
    is possible or all of them are, False when some are and some are ruled out, None while that is open.
    When no assignment exists at all, nothing is possible and ``passes`` is False.
    """

    key: str
    k: int
    zero: bool | None
    sensitive: frozenset[int]
    above: bool | None
    unsettled: frozenset[int]
    feasible: frozenset[int] | None
    passes: bool | None


@dataclass(frozen=True)
class Result:
    """The outcome of :func:`solve`: one :class:`Finding` per judged count, and the verdict on the whole.

    ``consistent`` is True when an assignment of every count is known, False when none exists (the release
    cannot be true) and None when that was not settled. ``arithmetic`` says whether the interval arithmetic
    was used. ``solves`` counts the questions put to the solver, ``rejected`` the answers that claimed an
    assignment which did not check out, ``seconds`` the time taken.
    """

    k: int
    values: str
    arithmetic: bool
    findings: Mapping[str, Finding]
    consistent: bool | None
    solves: int
    rejected: int
    seconds: float
    _work: _Work | None = field(default=None, repr=False, compare=False)

    def __getitem__(self, key: str) -> Finding:
        return self.findings[key]

    @property
    def passes(self) -> bool | None:
        """True when every count passes; False when one fails or no assignment exists; None otherwise."""
        verdicts = [finding.passes for finding in self.findings.values()]
        if self.consistent is False or any(verdict is False for verdict in verdicts):
            return False
        if self.consistent is None or any(verdict is None for verdict in verdicts):
            return None
        return True

    @property
    def failing(self) -> tuple[str, ...]:
        """The keys of the counts that fail, in the order in which they were stated."""
        return tuple(key for key, finding in self.findings.items() if finding.passes is False)

    @property
    def unsettled(self) -> int:
        """How many questions were left open: each unsettled value, and each unsettled range from k upward."""
        return sum(len(finding.unsettled) + (finding.above is None) for finding in self.findings.values())

    def witness(self, key: str, value: int | str) -> dict[str, int]:
        """A checked assignment of every count in which ``key`` takes ``value``.

        With :data:`ABOVE` as the value, the assignment gives the count some value from k upward. A
        KeyError is raised when the count is not judged or no such assignment is known.
        """
        if self._work is None or key not in self.findings:
            raise KeyError(key)
        return self._work.assignment(key, value)


def outcome(finding: Finding, true: int, k: int) -> str | None:
    """What became of a count whose true value is known.

    Returns None when the true value is not from 1 to k-1. Otherwise ``"exact"`` when the true value is
    the only possible one, ``"protected"`` when every value from 1 to k-1 is possible, ``"narrowed"`` when
    neither holds, and ``"unsettled"`` when open questions leave more than one of these standing. A true
    value that the reader rules out means that the reader does not describe the release, and is an error.
    """
    k, true = _integer(k, "k"), _integer(true, "true")
    if k != finding.k:
        raise ValueError(f"the finding was made at k = {finding.k}, not {k}")
    if not 1 <= true < k:
        return None
    small = frozenset(range(1, k))
    if true not in finding.sensitive:
        if true in finding.unsettled:
            return "unsettled"
        raise ValueError(f"{finding.key}: the true value {true} is not possible for this reader")
    if finding.sensitive == small:
        return "protected"
    still_open = finding.unsettled & small
    if not small - finding.sensitive - still_open:
        return "unsettled"  # nothing is ruled out yet, so the count may still turn out protected
    if len(finding.sensitive) > 1 or finding.zero or finding.above:
        return "narrowed"
    if still_open or finding.zero is None or finding.above is None:
        return "unsettled"
    return "exact"


# ----------------------------------------------------------------------------- bounds that follow
def _tighten(
    lower: list[int],
    upper: list[int | None],
    sums: Sequence[tuple[int, tuple[int, ...]]],
    subsets: Sequence[tuple[int, int]],
) -> bool:
    """Tighten bounds in place by integer interval arithmetic; False when they contradict each other.

    A total lies between the sums of the bounds of its parts. A part is at most the upper bound of the
    total less the lower bounds of the other parts, and at least the lower bound of the total less their
    upper bounds. A subset is at most the upper bound of its superset, and the superset at least the lower
    bound of the subset. Every step follows from the statements, so the result holds for every assignment,
    and stopping early only leaves bounds wider than they could be.
    """

    def at_least(i: int, value: int) -> bool:
        if value > lower[i]:
            lower[i] = value
            return True
        return False

    def at_most(i: int, value: int) -> bool:
        known = upper[i]
        if known is None or value < known:
            upper[i] = value
            return True
        return False

    for _ in range(50 + 10 * (len(sums) + len(subsets))):
        changed = False
        for total, parts in sums:
            lows = [lower[part] for part in parts]
            highs_ = [upper[part] for part in parts]
            low_sum = sum(lows)
            high_sum: int | None = 0
            for high in highs_:
                high_sum = None if high is None or high_sum is None else high_sum + high
            changed |= at_least(total, low_sum)
            if high_sum is not None:
                changed |= at_most(total, high_sum)
            top, bottom = upper[total], lower[total]
            for part, low, high in zip(parts, lows, highs_, strict=True):
                if top is not None:
                    changed |= at_most(part, top - (low_sum - low))
                if high_sum is not None and high is not None:
                    changed |= at_least(part, bottom - (high_sum - high))
        for part, whole in subsets:
            changed |= at_least(whole, lower[part])
            top = upper[whole]
            if top is not None:
                changed |= at_most(part, top)
        if any(high is not None and low > high for low, high in zip(lower, upper, strict=True)):
            return False
        if not changed:
            break
    return True


# ----------------------------------------------------------------------------- the work behind solve
class _Component:
    """Counts that are not shown and are tied together by statements, with the assignments found for them."""

    def __init__(self, members: list[int]) -> None:
        self.members = members
        self.position = {index: place for place, index in enumerate(members)}
        self.rows: list[tuple[tuple[tuple[int, int], ...], int | None, int | None]] = []
        self.sums: list[tuple[int, tuple[int, ...]]] = []
        self.subsets: list[tuple[int, int]] = []
        self.assignments: list[tuple[int, ...]] = []
        self.seen: list[dict[int, int]] = [{} for _ in members]
        self.largest: list[int] = [-1 for _ in members]
        self.none_exists = False

    def keep(self, row: tuple[int, ...]) -> int:
        where = len(self.assignments)
        self.assignments.append(row)
        for place, value in enumerate(row):
            self.seen[place].setdefault(value, where)
            best = self.largest[place]
            if best < 0 or value > self.assignments[best][place]:
                self.largest[place] = where
        return where

    def find(self, place: int, value: int, upward: bool) -> int | None:
        """A kept assignment in which one count equals ``value`` or, with ``upward``, is at least that."""
        if not upward:
            return self.seen[place].get(value)
        best = self.largest[place]
        return best if best >= 0 and self.assignments[best][place] >= value else None


class _Work:
    """One run of :func:`solve`: the statements in index form, the questions asked and the answers kept."""

    def __init__(
        self, reader: Reader, k: int, time_limit: float | None, solver: Solver, arithmetic: bool
    ) -> None:
        self.k, self.time_limit, self.solver, self.arithmetic = k, time_limit, solver, arithmetic
        self.keys = list(reader.keys)
        self.index = {key: i for i, key in enumerate(self.keys)}
        self.stated = [reader.bounds(key) for key in self.keys]
        self.target = [reader._target[key] for key in self.keys]
        self.sums = [(self.index[t], tuple(self.index[p] for p in parts)) for t, parts in reader._totals]
        self.subsets = [(self.index[part], self.index[whole]) for part, whole in reader._subsets]
        # the bounds by which a value is ruled out without the solver: the stated ones to begin with,
        # tightened in _build unless the arithmetic is off
        self.lower = [low for low, _ in self.stated]
        self.upper = [high for _, high in self.stated]
        self.fixed: dict[int, int] = {}
        self.components: list[_Component] = []
        self.home: dict[int, tuple[_Component, int]] = {}
        self.contradiction = False
        self.solves = 0
        self.rejected = 0
        self._build()

    # -- structure -----------------------------------------------------------------------------
    def _build(self) -> None:
        # Three kinds of statement never reach the solver and are checked here and in the two loops below:
        # bounds stated for one count that exclude each other, and a sum or an inclusion among counts that
        # are all stated exactly. With the arithmetic on, it finds the same contradictions.
        if any(high is not None and low > high for low, high in self.stated):
            self.contradiction = True
            return
        if self.arithmetic and not _tighten(self.lower, self.upper, self.sums, self.subsets):
            self.contradiction = True
            return
        # A count is taken as known only when it is stated exactly. A count that the bounds above pin down
        # stays an unknown, so that the solver confirms it and every assignment found tests those bounds.
        self.fixed = {i: low for i, (low, high) in enumerate(self.stated) if low == high}
        loose = [i for i in range(len(self.keys)) if i not in self.fixed]
        parent = {i: i for i in loose}

        def root(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for members in [(total, *parts) for total, parts in self.sums] + [*self.subsets]:
            tied = [i for i in members if i in parent]
            for other in tied[1:]:
                parent[root(other)] = root(tied[0])
        groups: dict[int, list[int]] = {}
        for i in loose:
            groups.setdefault(root(i), []).append(i)
        for members in groups.values():
            component = _Component(members)
            self.components.append(component)
            for i in members:
                self.home[i] = (component, component.position[i])
        known = self.fixed.get
        for total, parts in self.sums:
            tied = [i for i in (total, *parts) if i in parent]
            constant = known(total, 0) - sum(known(part, 0) for part in parts)
            if not tied:
                if constant != 0:  # a sum among counts stated exactly that does not add up
                    self.contradiction = True
                    return
                continue
            component = self.home[tied[0]][0]
            terms = tuple((component.position[part], 1) for part in parts if part in parent)
            if total in parent:
                terms += ((component.position[total], -1),)
            component.rows.append((terms, constant, constant))
            component.sums.append((total, parts))
        for part, whole in self.subsets:
            tied = [i for i in (part, whole) if i in parent]
            room = known(whole, 0) - known(part, 0)
            if not tied:
                if room < 0:  # a count stated exactly that is larger than its superset, also stated exactly
                    self.contradiction = True
                    return
                continue
            component = self.home[tied[0]][0]
            terms = tuple(
                (component.position[i], sign) for i, sign in ((part, 1), (whole, -1)) if i in parent
            )
            component.rows.append((terms, None, room))
            component.subsets.append((part, whole))

    @property
    def consistent(self) -> bool | None:
        if self.contradiction or any(component.none_exists for component in self.components):
            return False
        if all(component.assignments for component in self.components):
            return True
        return None

    def _agrees(self, component: _Component, row: Sequence[int]) -> bool:
        """Exact check of one assignment of a component against every statement that touches it."""

        def at(i: int) -> int:
            place = component.position.get(i)
            return self.fixed[i] if place is None else row[place]

        for i in component.members:
            low, high = self.stated[i]
            if at(i) < low or (high is not None and at(i) > high):
                return False
        if any(at(total) != sum(at(part) for part in parts) for total, parts in component.sums):
            return False
        if any(at(part) > at(whole) for part, whole in component.subsets):
            return False
        for i in component.members:
            high = self.upper[i]
            if at(i) < self.lower[i] or (high is not None and at(i) > high):
                raise RuntimeError(
                    f"{self.keys[i]}: an assignment that agrees with every statement lies outside the bounds "
                    "derived from them; this is an error in geniekit and should be reported"
                )
        return True

    # -- questions -----------------------------------------------------------------------------
    def _ask(self, component: _Component, place: int | None, low: int, high: int | None) -> str:
        """Put one question to the solver: an assignment of the component, with one count held in a range.

        The solver is given the stated bounds, not the derived ones. An answer that claims an assignment
        counts only if the assignment passes the exact check; it is then kept.
        """
        lower = [self.stated[i][0] for i in component.members]
        upper = [self.stated[i][1] for i in component.members]
        if place is not None:
            lower[place] = max(lower[place], low)
            known = upper[place]
            if high is not None:
                upper[place] = high if known is None else min(known, high)
        program = Program(
            keys=tuple(self.keys[i] for i in component.members),
            lower=tuple(lower),
            upper=tuple(upper),
            rows=tuple(component.rows),
        )
        self.solves += 1
        status, values = self.solver(program, self.time_limit)
        if status == INFEASIBLE:
            return _NO
        if status != FEASIBLE:
            return _OPEN
        try:
            if values is None:
                raise TypeError("the solver gave no values")
            row = tuple(exact_integer(round(value)) for value in values)
            accepted = (
                len(row) == len(component.members)
                and (place is None or (low <= row[place] and (high is None or row[place] <= high)))
                and self._agrees(component, row)
            )
        except (TypeError, ValueError, OverflowError):
            accepted = False
        if not accepted:
            self.rejected += 1
            return _OPEN
        component.keep(row)
        return _YES

    def open(self) -> None:
        """Look for one assignment of every component. Without one of each, nothing can be called possible."""
        for component in self.components:
            if self._ask(component, None, 0, None) == _NO:
                component.none_exists = True
                return

    def question(self, i: int, low: int, high: int | None) -> str:
        """Can one count equal ``low`` or, when ``high`` is None, be at least ``low``?

        The answer is about the component of the count alone; :meth:`finding` turns it into a verdict.
        """
        if i in self.fixed:
            return _YES if low <= self.fixed[i] and (high is None or self.fixed[i] <= high) else _NO
        ceiling = self.upper[i]
        if (high is not None and high < self.lower[i]) or (ceiling is not None and low > ceiling):
            return _NO  # outside the bounds that follow from the statements, or the stated ones alone
        component, place = self.home[i]
        if component.find(place, low, high is None) is not None:
            return _YES
        return self._ask(component, place, low, high)

    def candidates(self, i: int, complete: bool) -> range:
        """The values to ask about one by one."""
        if not complete:
            return range(0, self.k)
        ceiling = self.upper[i]
        if ceiling is None:
            reason = (
                "no upper bound follows from the statements"
                if self.arithmetic
                else "no upper bound is stated, and with arithmetic=False none is derived"
            )
            raise ValueError(f"{self.keys[i]}: {reason}, so the set of possible values cannot be listed")
        return range(self.lower[i], ceiling + 1)

    def finding(
        self, i: int, answers: dict[int, str], tail: str, complete: bool, consistent: bool | None
    ) -> Finding:
        k, key = self.k, self.keys[i]
        if consistent is False:
            return Finding(
                key, k, False, frozenset(), False, frozenset(), frozenset() if complete else None, False
            )
        # an answer about one component becomes a verdict only when every component has an assignment
        possible = frozenset(value for value, answer in answers.items() if answer == _YES and consistent)
        unsettled = frozenset(value for value, answer in answers.items() if answer != _NO) - possible
        if complete:
            tail = (
                _YES if any(v >= k for v in possible) else (_OPEN if any(v >= k for v in unsettled) else _NO)
            )
        above = (True if consistent else None) if tail == _YES else (False if tail == _NO else None)
        zero = True if 0 in possible else (None if 0 in unsettled else False)
        small = frozenset(range(1, k))
        sensitive, still_open = possible & small, unsettled & small
        if sensitive and small - sensitive - still_open:
            passes: bool | None = False
        elif still_open:
            passes = None
        else:
            passes = True
        feasible = possible if complete and not unsettled else None
        return Finding(key, k, zero, sensitive, above, unsettled, feasible, passes)

    def findings(self, complete: bool) -> dict[str, Finding]:
        targets = [i for i in range(len(self.keys)) if self.target[i]]
        asked: dict[int, tuple[dict[int, str], str]] = {}
        ranges: dict[int, range] = {}
        if self.consistent is not False:
            # the values to ask about are listed first: a count without an upper bound is refused here
            ranges = {i: self.candidates(i, complete) for i in targets}
            self.open()
        if self.consistent is not False:
            for i in targets:
                answers = {value: self.question(i, value, value) for value in ranges[i]}
                asked[i] = (answers, _NO if complete else self.question(i, self.k, None))
        consistent = self.consistent
        return {
            self.keys[i]: self.finding(i, *asked.get(i, ({}, _NO)), complete, consistent) for i in targets
        }

    def assignment(self, key: str, value: int | str) -> dict[str, int]:
        """A checked assignment of every count in which one count takes a value, or a KeyError."""
        if self.consistent is not True:
            raise KeyError(value)
        i = self.index[key]
        chosen: dict[int, int] = {}
        if value != ABOVE and (isinstance(value, bool) or not isinstance(value, Integral)):
            raise KeyError(value)
        upward = value == ABOVE
        wanted = self.k if upward else int(value)
        if i in self.fixed:
            if self.fixed[i] < wanted or (not upward and self.fixed[i] != wanted):
                raise KeyError(value)
        else:
            component, place = self.home[i]
            where = component.find(place, wanted, upward)
            if where is None:
                raise KeyError(value)
            chosen[id(component)] = where
        out = dict(self.fixed)
        for component in self.components:
            row = component.assignments[chosen.get(id(component), 0)]
            out.update(zip(component.members, row, strict=True))
        return {key: out[i] for i, key in enumerate(self.keys)}


def solve(
    reader: Reader,
    k: int,
    *,
    values: str = "sensitive",
    time_limit: float | None = 10.0,
    solver: Solver | None = None,
    arithmetic: bool = True,
) -> Result:
    """Work out what the reader can tell about every judged count at threshold ``k``.

    The sensitive range is 1 to k-1, and ``k`` must be at least 3: with a single sensitive value, a count
    that is known exactly would also have every sensitive value possible. With ``values="sensitive"``
    each count gets a verdict on 0, on each value of the sensitive range and on the values from k upward
    taken together, which is what the criterion and :func:`outcome` need. With ``values="all"`` the
    complete set of possible values is listed; that needs an upper bound for every judged count and suits
    small systems. ``time_limit`` is in seconds per question put to the solver, or None for no limit.
    ``solver`` replaces :func:`highs`; it takes a :class:`Program` and the time limit and returns a status
    and the values found.

    With ``arithmetic=False`` no bounds are derived by interval arithmetic. A value is then ruled out
    without the solver only when it lies outside the bounds stated for the count itself, more questions go
    to the solver, and the complete set of possible values can be listed only when an upper bound is stated
    for every judged count. With every question settled the findings are the same either way, and a
    difference points to an error in the arithmetic or in the solver. With questions left open the two can
    differ, because the arithmetic settles values that the solver then leaves open.
    """
    k = _integer(k, "k")
    if k < 3:
        raise ValueError("k must be at least 3, so that the sensitive range holds two values or more")
    if values not in _MODES:
        raise ValueError(f"values must be one of {_MODES}, not {values!r}")
    if time_limit is not None and not time_limit > 0:
        raise ValueError("time_limit must be positive, or None for no limit")
    if not isinstance(arithmetic, bool):
        raise TypeError(f"arithmetic must be True or False, not {arithmetic!r}")
    started = time.perf_counter()
    work = _Work(reader, k, time_limit, highs if solver is None else solver, arithmetic)
    findings = work.findings(values == "all")
    return Result(
        k=k,
        values=values,
        arithmetic=arithmetic,
        findings=MappingProxyType(findings),
        consistent=work.consistent,
        solves=work.solves,
        rejected=work.rejected,
        seconds=time.perf_counter() - started,
        _work=work,
    )

"""The reader of aggregate releases, on constructed systems only.

A release shows some counts and hides others. The reader works out which values remain possible for every
count. At threshold k a count passes when none of the values 1 to k-1 is possible for it, or all of them
are; a release passes when every count does. Every system below is written by hand or drawn from a seeded
generator. No cohort, synthetic or real, is read.

The tests keep their own description of each system (:class:`Spec`), apart from the package. They use it
to check every assignment the package offers as evidence, and to list all assignments by exhaustive search.
"""

from __future__ import annotations

import random
import sys

import numpy as np
import pytest

from geniekit.aggregate import audit

pytest.importorskip("scipy.optimize", reason="the audit solves integer programs with SciPy")

# What the reader is told about a hidden count taken alone, as lower and upper bounds.
AT_LEAST_ONE = (1, None)  # further counts are hidden besides the small ones, and a zero is never hidden
ANY = (0, None)  # an outside tool chose what to hide: a hidden count is some non-negative integer


def small_only(k: int) -> tuple[int, int]:
    """Only small counts are hidden, so a hidden count lies from 1 to k-1."""
    return 1, k - 1


# ----------------------------------------------------------------------------- the tests' own model
class Spec:
    """A constructed system in plain Python.

    It records the statements a :class:`geniekit.aggregate.audit.Reader` takes, replays them on a reader,
    checks an assignment against them in exact integer arithmetic and lists every assignment by exhaustive
    search. Nothing in it comes from the package under test.
    """

    def __init__(self) -> None:
        self.bounds: dict[str, tuple[int, int | None]] = {}
        self.targets: dict[str, bool] = {}
        self.sums: list[tuple[str, tuple[str, ...]]] = []
        self.subsets: list[tuple[str, str]] = []
        self.calls: list[tuple[str, tuple, dict]] = []

    def _state(self, key: str, lower: int, upper: int | None, target: bool = True) -> str:
        low, high = self.bounds.get(key, (0, None))
        if upper is not None:
            high = upper if high is None else min(high, upper)
        self.bounds[key] = (max(low, lower), high)
        self.targets.setdefault(key, target)
        return key

    def count(self, key: str, lower: int = 0, upper: int | None = None, *, target: bool = True) -> str:
        self.calls.append(("count", (key, lower, upper), {"target": target}))
        return self._state(key, lower, upper, target)

    def shown(self, key: str, value: int) -> str:
        self.calls.append(("shown", (key, value), {}))
        return self._state(key, value, value)

    def hidden(self, key: str, lower: int = 0, upper: int | None = None) -> str:
        self.calls.append(("hidden", (key, lower, upper), {}))
        return self._state(key, lower, upper)

    def total(self, total: str, parts: list[str]) -> None:
        self.calls.append(("total", (total, list(parts)), {}))
        self.sums.append((total, tuple(parts)))

    def subset(self, part: str, whole: str) -> None:
        self.calls.append(("subset", (part, whole), {}))
        self.subsets.append((part, whole))

    def difference(self, key: str, minuend: str, subtrahend: str) -> str:
        self.calls.append(("difference", (key, minuend, subtrahend), {}))
        self.sums.append((minuend, (subtrahend, key)))
        return self._state(key, 0, None)

    def reader(self, shuffle: random.Random | None = None) -> audit.Reader:
        """The statements replayed on a reader, in the order given or, with ``shuffle``, in another order."""
        calls = list(self.calls)
        if shuffle is not None:
            alone = [call for call in calls if call[0] in ("count", "shown", "hidden")]
            relations = [call for call in calls if call[0] not in ("count", "shown", "hidden")]
            shuffle.shuffle(alone)
            shuffle.shuffle(relations)
            calls = alone + relations
        reader = audit.Reader()
        for name, args, kwargs in calls:
            getattr(reader, name)(*args, **kwargs)
        return reader

    def check(self, assignment: dict[str, int]) -> None:
        """Assert that an assignment gives every count an integer that agrees with every statement."""
        assert set(assignment) == set(self.bounds)
        assert all(type(value) is int for value in assignment.values()), assignment
        assert self.agrees(assignment), assignment

    def agrees(self, assignment: dict[str, int]) -> bool:
        """Whether an assignment of every count agrees with every statement."""
        for key, (low, high) in self.bounds.items():
            if assignment[key] < low or (high is not None and assignment[key] > high):
                return False
        if any(assignment[total] != sum(assignment[part] for part in parts) for total, parts in self.sums):
            return False
        return all(assignment[part] <= assignment[whole] for part, whole in self.subsets)

    def possible(self, cap: int) -> dict[str, set[int]]:
        """The values each count takes over all assignments, by exhaustive search.

        ``cap`` must be a number that no count can exceed, such as the size of the base population. The
        search runs over the counts that are not the total of any sum, takes each total from its parts,
        and keeps an assignment only if :meth:`agrees` accepts it. A branch is left early only when the
        interval of a sum can no longer meet the interval of its total.
        """
        box = {
            key: (low, cap if high is None else min(high, cap)) for key, (low, high) in self.bounds.items()
        }
        defined: dict[str, tuple[str, ...]] = {}
        for total, parts in self.sums:
            defined.setdefault(total, parts)
        loose = sorted((key for key in box if key not in defined), key=lambda key: box[key][1] - box[key][0])
        known, order = set(loose), []
        while len(known) < len(box):
            ready = [
                key for key in defined if key not in known and all(part in known for part in defined[key])
            ]
            assert ready, "a spec must not define a count through itself"
            order += ready
            known.update(ready)
        found: dict[str, set[int]] = {key: set() for key in box}
        chosen: dict[str, int] = {}

        def spans() -> dict[str, tuple[int, int]] | None:
            span = {key: (chosen[key], chosen[key]) if key in chosen else box[key] for key in loose}
            for key in order:
                low = max(box[key][0], sum(span[part][0] for part in defined[key]))
                high = min(box[key][1], sum(span[part][1] for part in defined[key]))
                if low > high:
                    return None
                span[key] = (low, high)
            for total, parts in self.sums:
                low = sum(span[part][0] for part in parts)
                high = sum(span[part][1] for part in parts)
                if low > span[total][1] or high < span[total][0]:
                    return None
            if any(span[part][0] > span[whole][1] for part, whole in self.subsets):
                return None
            return span

        def descend(depth: int) -> None:
            span = spans()
            if span is None:
                return
            if depth == len(loose):
                assignment = {key: low for key, (low, _) in span.items()}
                if self.agrees(assignment):
                    for key, value in assignment.items():
                        found[key].add(value)
                return
            key = loose[depth]
            for value in range(box[key][0], box[key][1] + 1):
                chosen[key] = value
                descend(depth + 1)
            del chosen[key]

        descend(0)
        return found


def run(spec: Spec, k: int, **options) -> audit.Result:
    """Solve with the package, then hold the result to what must be true of every result.

    Each value called possible must come with an assignment that the spec accepts, the parts of a finding
    must agree with each other, and the verdict on a count must be the criterion applied to its finding.
    """
    result = audit.solve(spec.reader(), k, **options)
    small = set(range(1, k))
    assert list(result.findings) == [key for key, target in spec.targets.items() if target]
    for key, finding in result.findings.items():
        assert finding.key == key and finding.k == k and finding.sensitive <= small
        claimed = set(finding.sensitive) | ({0} if finding.zero else set())
        if finding.feasible is not None:
            claimed |= set(finding.feasible)
            assert not finding.unsettled and finding.sensitive == finding.feasible & small
            assert finding.zero is (0 in finding.feasible)
            assert finding.above is any(value >= k for value in finding.feasible)
        for value in claimed:
            witness = result.witness(key, value)
            spec.check(witness)
            assert witness[key] == value
        if finding.above:
            witness = result.witness(key, audit.ABOVE)
            spec.check(witness)
            assert witness[key] >= k
        if result.consistent and not finding.unsettled:
            assert finding.passes is (finding.sensitive in (set(), small))
    assert result.failing == tuple(key for key, finding in result.findings.items() if finding.passes is False)
    return result


def line(shown: int, total: int, lower: int, upper: int | None) -> Spec:
    """One line of a table: a shown cell ``x``, hidden cells ``y`` and ``z``, and the shown total ``t``."""
    spec = Spec()
    spec.shown("x", shown)
    spec.hidden("y", lower, upper)
    spec.hidden("z", lower, upper)
    spec.shown("t", total)
    spec.total("t", ["x", "y", "z"])
    return spec


def two_by_two(rows: tuple[int, int], columns: tuple[int, int], lower: int, upper: int | None) -> Spec:
    """A two-way table with shown margins and all four cells hidden."""
    spec = Spec()
    spec.shown("n", sum(rows))
    for i, value in enumerate(rows):
        spec.shown(f"r{i}", value)
    for j, value in enumerate(columns):
        spec.shown(f"c{j}", value)
    for i in range(2):
        for j in range(2):
            spec.hidden(f"x{i}{j}", lower, upper)
    spec.total("n", ["r0", "r1"])
    spec.total("n", ["c0", "c1"])
    for i in range(2):
        spec.total(f"r{i}", [f"x{i}0", f"x{i}1"])
        spec.total(f"c{i}", [f"x0{i}", f"x1{i}"])
    return spec


def parity() -> Spec:
    """Three overlapping pairs of unseen counts and the sum ``t`` of the pairs, which can only be even."""
    spec = Spec()
    for key in "abc":
        spec.count(key, 0, 5, target=False)
    for key in "pqs":
        spec.count(key, target=False)
    spec.hidden("t", 0, 9)
    spec.total("p", ["a", "b"])
    spec.total("q", ["b", "c"])
    spec.total("s", ["a", "c"])
    spec.total("t", ["p", "q", "s"])
    return spec


# ----------------------------------------------------------------------------- single lines of a table
def test_the_reader_in_a_few_lines():
    reader = audit.Reader()
    reader.shown("b", 30)
    reader.shown("t", 33)
    reader.hidden("a", lower=1, upper=4)  # only small counts are hidden, and k is 5
    reader.total("t", ["a", "b"])  # a declared sum
    result = audit.solve(reader, k=5, values="all")
    assert result["a"].feasible == {3} and result.passes is False
    assert audit.outcome(result["a"], true=3, k=5) == "exact"
    assert result.witness("a", 3) == {"b": 30, "t": 33, "a": 3}


def test_one_hidden_cell_beside_a_shown_total_is_exact():
    for lower, upper in (small_only(5), AT_LEAST_ONE, ANY):
        spec = Spec()
        spec.hidden("a", lower, upper)
        spec.shown("b", 30)
        spec.shown("t", 33)
        spec.total("t", ["a", "b"])
        result = run(spec, 5, values="all")
        a = result["a"]
        assert a.feasible == {3} and a.sensitive == {3} and a.zero is False and a.above is False
        assert a.passes is False and result.passes is False and result.consistent is True
        assert audit.outcome(a, true=3, k=5) == "exact"
        assert result.failing == ("a",) and result.unsettled == 0
        # without the complete set the verdict is the same
        brief = run(spec, 5)
        assert brief["a"].feasible is None and brief["a"].sensitive == {3} and brief["a"].zero is False
        assert brief["a"].above is False and audit.outcome(brief["a"], true=3, k=5) == "exact"


@pytest.mark.parametrize(("lower", "upper"), [small_only(5), AT_LEAST_ONE])
def test_two_hidden_cells_that_sum_to_two_are_both_exact(lower, upper):
    result = run(line(60, 62, lower, upper), 5, values="all")
    for key in ("y", "z"):
        assert result[key].feasible == {1} and audit.outcome(result[key], true=1, k=5) == "exact"
    assert result.passes is False and result.failing == ("y", "z")


def test_two_hidden_cells_that_sum_to_two_are_narrowed_when_a_hidden_count_may_be_zero():
    result = run(line(60, 62, *ANY), 5, values="all")
    y = result["y"]
    assert y.feasible == {0, 1, 2} and y.zero is True and y.sensitive == {1, 2} and y.above is False
    assert audit.outcome(y, true=1, k=5) == "narrowed" and y.passes is False and result.passes is False


def test_a_count_that_can_only_be_zero_or_its_true_value_is_narrowed():
    spec = line(60, 61, *ANY)  # the two hidden cells sum to 1
    y = run(spec, 5, values="all")["y"]
    assert y.feasible == {0, 1} and y.zero is True and y.sensitive == {1} and y.above is False
    assert audit.outcome(y, true=1, k=5) == "narrowed" and y.passes is False
    assert audit.outcome(run(spec, 5)["y"], true=1, k=5) == "narrowed"


@pytest.mark.parametrize(
    ("rule", "k", "feasible", "fate", "passes"),
    [
        (small_only(5), 5, {4}, "exact", False),  # both are at most 4, so both are 4
        (AT_LEAST_ONE, 5, set(range(1, 8)), "protected", True),
        (AT_LEAST_ONE, 11, set(range(1, 8)), "narrowed", False),  # 8, 9 and 10 are ruled out
        (small_only(11), 11, set(range(1, 8)), "narrowed", False),
        (ANY, 5, set(range(0, 9)), "protected", True),
    ],
)
def test_two_hidden_cells_that_sum_to_eight(rule, k, feasible, fate, passes):
    result = run(line(60, 68, *rule), k, values="all")
    for key in ("y", "z"):
        assert result[key].feasible == feasible and result[key].passes is passes
        assert audit.outcome(result[key], true=4, k=k) == fate
    assert result.passes is passes
    assert result["x"].passes is True and result["t"].passes is True  # shown and not small


def twenty() -> Spec:
    """The line 3, 17, 17, 50 with total 87, in which the 3 and one 17 are hidden."""
    spec = Spec()
    spec.shown("c", 17)
    spec.shown("d", 50)
    spec.shown("t", 87)
    return spec


def test_a_hidden_pair_that_sums_to_twenty_is_protected():
    spec = twenty()
    spec.hidden("small", *AT_LEAST_ONE)
    spec.hidden("partner", *AT_LEAST_ONE)
    spec.total("t", ["small", "partner", "c", "d"])
    result = run(spec, 5, values="all")
    assert result["small"].feasible == set(range(1, 20)) == result["partner"].feasible
    assert audit.outcome(result["small"], true=3, k=5) == "protected"
    assert audit.outcome(result["partner"], true=17, k=5) is None  # 17 is not a small count
    assert result.passes is True and result.failing == ()
    brief = run(spec, 5)
    assert brief["small"].sensitive == {1, 2, 3, 4} and brief["small"].zero is False
    assert brief["small"].above is True and brief.passes is True


def test_a_pair_said_to_be_small_cannot_sum_to_twenty():
    # the release claims that only small counts are hidden, which the shown numbers contradict
    spec = twenty()
    spec.hidden("small", *small_only(5))
    spec.hidden("partner", *small_only(5))
    spec.total("t", ["small", "partner", "c", "d"])
    result = run(spec, 5, values="all")
    assert result.consistent is False and result.passes is False
    assert result["small"].feasible == frozenset() and result["small"].passes is False
    with pytest.raises(ValueError, match="not possible"):
        audit.outcome(result["small"], true=3, k=5)


def test_knowing_how_the_partner_was_chosen_narrows_a_count_the_reader_calls_protected():
    """A limit of this reader, kept here on purpose.

    The reader knows the rule for a hidden count taken alone. It does not know how the further counts to
    hide were chosen. Suppose the choice was the smallest cell that is not small itself: then the partner
    is at least 5 and no larger than the smallest shown cell, 17, and the small count is at most 4.
    A reader who knows that concludes 3 or 4, while the reader audited here sees 1 to 19.
    """
    informed = twenty()
    informed.hidden("small", *small_only(5))
    informed.hidden("partner", 5, 17)
    informed.total("t", ["small", "partner", "c", "d"])
    result = run(informed, 5, values="all")
    assert result["small"].feasible == {3, 4} and result.passes is False
    assert audit.outcome(result["small"], true=3, k=5) == "narrowed"


# ----------------------------------------------------------------------------- the criterion
@pytest.mark.parametrize(
    ("value", "k", "passes"),
    [
        (0, 5, True),
        (3, 5, False),
        (4, 5, False),
        (5, 5, True),
        (5, 11, False),
        (10, 11, False),
        (11, 11, True),
    ],
)
def test_a_shown_count_passes_unless_it_is_small(value, k, passes):
    spec = Spec()
    spec.shown("a", value)
    result = run(spec, k, values="all")
    assert result["a"].feasible == {value} and result["a"].passes is passes and result.passes is passes
    assert result.solves == 0  # nothing is hidden, so there is nothing to solve


def test_a_hidden_count_fails_when_only_some_small_values_remain():
    # row totals 22 and 18, column totals 20 and 20, every cell at least 1: x00 and x01 lie from 3 to 19
    spec = two_by_two((22, 18), (20, 20), *AT_LEAST_ONE)
    result = run(spec, 5, values="all")
    assert result["x00"].feasible == set(range(3, 20)) == result["x01"].feasible
    assert result["x10"].feasible == set(range(1, 18)) == result["x11"].feasible
    assert result["x00"].passes is False and result["x10"].passes is True
    assert result.passes is False and result.failing == ("x00", "x01")
    # with the true table 3, 19, 17, 1 the small corner is narrowed and the other is protected
    assert audit.outcome(result["x00"], true=3, k=5) == "narrowed"
    assert audit.outcome(result["x11"], true=1, k=5) == "protected"
    brief = run(spec, 5)
    assert brief["x00"].sensitive == {3, 4} and brief["x00"].zero is False and brief["x00"].above is True
    assert brief.failing == ("x00", "x01")


def test_a_hidden_count_passes_when_no_small_value_remains():
    # x + y = 28, x = 5 + v and y = 5 + w with v and w at least 1: x and y lie from 6 to 22
    spec = Spec()
    spec.shown("t", 28)
    spec.shown("five", 5)
    for key in ("x", "y", "v", "w"):
        spec.hidden(key, *AT_LEAST_ONE)
    spec.total("t", ["x", "y"])
    spec.total("x", ["five", "v"])
    spec.total("y", ["five", "w"])
    result = run(spec, 5, values="all")
    assert result["x"].feasible == set(range(6, 23)) == result["y"].feasible
    assert result["v"].feasible == set(range(1, 18)) == result["w"].feasible
    assert result["x"].sensitive == frozenset() and result["x"].above is True and result["x"].passes is True
    assert result.passes is True


# ----------------------------------------------------------------------------- rounding
def rounded_pair(n: int, x: int, base: int, limit: int) -> tuple[Spec, int]:
    """Two levels of a population of published size ``n``: ``x`` is redacted, the other is shown rounded.

    Counts from 1 to ``limit`` are redacted and every other count is rounded to the nearest multiple of
    ``base``, halves up. The reader knows the interval of counts that round to the shown value.
    """
    other = n - x
    assert 1 <= x <= limit < other
    shown = base * ((other + base // 2) // base)
    spec = Spec()
    spec.shown("n", n)
    spec.hidden("x", 1, limit)
    spec.count("other", shown - base // 2, shown + (base - 1) // 2)
    spec.total("n", ["x", "other"])
    return spec, shown


@pytest.mark.parametrize("n", range(40, 45))
@pytest.mark.parametrize("x", range(1, 8))
def test_rounding_to_five_beside_a_published_total(n, x):
    spec, shown = rounded_pair(n, x, base=5, limit=7)
    result = run(spec, 5, values="all")
    gap = n - shown
    small = {1, 2, 3, 4}
    feasible = set(range(max(1, gap - 2), min(7, gap + 2) + 1))
    assert result["x"].feasible == feasible
    assert (small <= feasible) is (gap in (2, 3))  # only then are 1, 2, 3 and 4 all possible
    assert result["x"].passes is (feasible & small in (set(), small))
    if x <= 4:
        fate = audit.outcome(result["x"], true=x, k=5)
        assert (fate == "protected") is (gap in (2, 3))
        assert (fate == "exact") is (x == 1 and n % 5 == 4)


@pytest.mark.parametrize(
    ("n", "x", "feasible", "fate"),
    [
        (100, 6, set(range(6, 15)), "narrowed"),  # the other level is shown as 90, so it lies from 85 to 94
        (105, 9, set(range(1, 11)), "protected"),  # shown as 100, from 95 to 104: every value from 1 to 10
        (106, 1, {1}, "exact"),  # 105 is shown as 110, from 105 to 114, and 106 less at least 105 leaves 1
    ],
)
def test_rounding_to_ten_beside_a_published_total(n, x, feasible, fate):
    spec, _ = rounded_pair(n, x, base=10, limit=14)
    result = run(spec, 11, values="all")
    assert result["x"].feasible == feasible and audit.outcome(result["x"], true=x, k=11) == fate


# ----------------------------------------------------------------------------- two releases held together
def test_the_difference_of_two_shown_counts_is_exact():
    spec = Spec()
    spec.shown("all|x", 40)
    spec.shown("rest|x", 37)
    spec.difference("gone|x", "all|x", "rest|x")
    result = run(spec, 5, values="all")
    assert result["gone|x"].feasible == {3} and audit.outcome(result["gone|x"], true=3, k=5) == "exact"
    assert result["all|x"].passes is True and result["rest|x"].passes is True
    assert result.passes is False and result.failing == ("gone|x",)


def test_a_difference_is_exact_when_the_second_release_gives_its_count_away():
    # the second release hides the count, and shows the total of its line and the other cell
    spec = Spec()
    spec.shown("all|x", 40)
    spec.hidden("rest|x", *ANY)
    spec.shown("rest|y", 63)
    spec.shown("rest", 100)
    spec.total("rest", ["rest|x", "rest|y"])
    spec.difference("gone|x", "all|x", "rest|x")
    result = run(spec, 5, values="all")
    assert result["rest|x"].feasible == {37} and result["gone|x"].feasible == {3}
    assert audit.outcome(result["gone|x"], true=3, k=5) == "exact" and result.passes is False


def test_a_difference_is_protected_when_the_second_count_stays_hidden():
    spec = Spec()
    spec.shown("all|x", 40)
    spec.hidden("rest|x", *AT_LEAST_ONE)
    spec.difference("gone|x", "all|x", "rest|x")
    result = run(spec, 5, values="all")
    assert result["rest|x"].feasible == set(range(1, 41)) and result["gone|x"].feasible == set(range(0, 40))
    assert audit.outcome(result["gone|x"], true=3, k=5) == "protected" and result.passes is True


# ----------------------------------------------------------------------------- statements about one count
def test_a_margin_hidden_in_one_table_and_shown_in_another_gives_the_cell_away():
    spec = Spec()
    spec.shown("n", 20)
    spec.hidden("n|v=1", *ANY)
    spec.hidden("n|v=2", *ANY)
    spec.total("n", ["n|v=1", "n|v=2"])
    alone = run(spec, 5, values="all")
    assert alone["n|v=1"].feasible == set(range(0, 21)) and alone.passes is True
    # a second table, protected on its own, shows the same margin
    spec.shown("n|v=2", 17)
    together = run(spec, 5, values="all")
    assert together["n|v=1"].feasible == {3} and together["n|v=2"].feasible == {17}
    assert audit.outcome(together["n|v=1"], true=3, k=5) == "exact" and together.passes is False


def test_statements_that_contradict_each_other_leave_no_assignment():
    spec = Spec()
    spec.shown("a", 17)
    spec.shown("a", 18)
    result = run(spec, 5, values="all")
    assert result.consistent is False and result.passes is False and result["a"].feasible == frozenset()
    # shown counts that break a declared sum
    spec = Spec()
    spec.shown("a", 30)
    spec.shown("b", 5)
    spec.shown("t", 33)
    spec.total("t", ["a", "b"])
    result = run(spec, 5)
    assert result.consistent is False and result.passes is False and result.solves == 0
    assert all(finding.passes is False for finding in result.findings.values())
    with pytest.raises(KeyError):
        result.witness("a", 30)
    # a release that cannot be true does not pass, even when it holds no count to judge
    unseen = audit.Reader()
    unseen.count("a", 3, 3, target=False)
    unseen.count("a", 4, 4, target=False)
    result = audit.solve(unseen, 5)
    assert result.findings == {} and result.consistent is False and result.passes is False
    nothing = audit.solve(audit.Reader(), 5)
    assert nothing.findings == {} and nothing.consistent is True and nothing.passes is True


def test_a_subset_is_no_larger_than_its_superset():
    spec = Spec()
    spec.shown("failed by 9 months", 6)
    spec.hidden("failed by 6 months", *AT_LEAST_ONE)
    spec.subset("failed by 6 months", "failed by 9 months")
    result = run(spec, 5, values="all")
    assert result["failed by 6 months"].feasible == set(range(1, 7)) and result.passes is True
    # a superset of 3 leaves 1, 2 and 3, and is itself a small count that is shown
    spec = Spec()
    spec.shown("failed by 9 months", 3)
    spec.hidden("failed by 6 months", *AT_LEAST_ONE)
    spec.subset("failed by 6 months", "failed by 9 months")
    result = run(spec, 5, values="all")
    assert result["failed by 6 months"].feasible == {1, 2, 3}
    assert result.failing == ("failed by 9 months", "failed by 6 months")
    # two hidden counts with a shown sum of 10: the one that is no larger than the other is at most 5
    spec = Spec()
    spec.shown("t", 10)
    spec.hidden("part", *ANY)
    spec.hidden("whole", *ANY)
    spec.total("t", ["part", "whole"])
    spec.subset("part", "whole")
    result = run(spec, 5, values="all")
    assert result["part"].feasible == set(range(0, 6)) and result["whole"].feasible == set(range(5, 11))


def test_possible_values_can_have_gaps():
    # each of a, b and c is counted in two of the three pairs, so the sum of the pairs is even
    result = run(parity(), 5, values="all")
    assert result["t"].feasible == {0, 2, 4, 6, 8}
    brief = run(parity(), 5)
    t = brief["t"]
    assert t.zero is True and t.sensitive == {2, 4} and t.above is True and t.unsettled == frozenset()
    assert t.passes is False and audit.outcome(t, true=2, k=5) == "narrowed"


def test_counts_that_only_carry_relations_are_not_judged():
    result = run(parity(), 5)
    assert set(result.findings) == {"t"}
    for key in "abcpqs":
        with pytest.raises(KeyError):
            result[key]
    # they are still part of every assignment offered as evidence
    assert set(result.witness("t", 2)) == set("abcpqst")


# ----------------------------------------------------------------------------- against exhaustive search
RULES = ("small only", "at least one", "any")


def state(spec: Spec, key: str, true: int, rule: str, k: int, rng: random.Random, further: float) -> None:
    """State one count of a drawn table the way a release under ``rule`` would.

    Small counts are always hidden. Under the two rules that allow it, each other count is hidden as well
    with probability ``further``.
    """
    small = 1 <= true < k
    if rule == "small only":
        hide, bounds = small, small_only(k)
    elif rule == "at least one":
        hide, bounds = small or (true >= 1 and rng.random() < further), AT_LEAST_ONE
    else:
        hide, bounds = small or rng.random() < further, ANY
    if hide:
        spec.hidden(key, *bounds)
    else:
        spec.shown(key, true)


def drawn_table(rng: random.Random) -> tuple[Spec, int, int]:
    """A two-way table with margins and a shown total."""
    k = rng.choice((3, 5, 5, 11))
    rule, further = rng.choice(RULES), rng.choice((0.2, 0.5, 1.0))
    n_rows, n_columns = rng.choice(((2, 2), (2, 3), (3, 2)))
    largest = 6 if n_rows == n_columns else 3  # keeps the exhaustive search short
    cells = [[rng.randint(0, largest) for _ in range(n_columns)] for _ in range(n_rows)]
    rows = [sum(row) for row in cells]
    columns = [sum(row[j] for row in cells) for j in range(n_columns)]
    spec = Spec()
    spec.shown("n", sum(rows))
    for i in range(n_rows):
        state(spec, f"r{i}", rows[i], rule, k, rng, further)
    for j in range(n_columns):
        state(spec, f"c{j}", columns[j], rule, k, rng, further)
    for i in range(n_rows):
        for j in range(n_columns):
            state(spec, f"x{i}{j}", cells[i][j], rule, k, rng, further)
    spec.total("n", [f"r{i}" for i in range(n_rows)])
    spec.total("n", [f"c{j}" for j in range(n_columns)])
    for i in range(n_rows):
        spec.total(f"r{i}", [f"x{i}{j}" for j in range(n_columns)])
    for j in range(n_columns):
        spec.total(f"c{j}", [f"x{i}{j}" for i in range(n_rows)])
    return spec, k, sum(rows)


def drawn_linked_tables(rng: random.Random) -> tuple[Spec, int, int]:
    """Two two-way tables on one population that share their row margins, each protected on its own."""
    k = rng.choice((3, 5))
    joint = [[[rng.randint(0, 3) for _ in range(2)] for _ in range(2)] for _ in range(2)]
    rows = [sum(map(sum, joint[i])) for i in range(2)]
    spec = Spec()
    spec.shown("n", sum(rows))
    for name, axis in (("y", 1), ("z", 2)):
        rule, further = rng.choice(RULES), rng.choice((0.2, 0.5, 1.0))
        cells = [
            [sum(joint[i][j][m] if axis == 1 else joint[i][m][j] for m in range(2)) for j in range(2)]
            for i in range(2)
        ]
        for i in range(2):
            state(spec, f"r{i}", rows[i], rule, k, rng, further)  # stated once per table
        for j in range(2):
            state(spec, f"{name}{j}", cells[0][j] + cells[1][j], rule, k, rng, further)
            for i in range(2):
                state(spec, f"{name}{i}{j}", cells[i][j], rule, k, rng, further)
        spec.total("n", [f"{name}0", f"{name}1"])
        for i in range(2):
            spec.total(f"r{i}", [f"{name}{i}0", f"{name}{i}1"])
            spec.total(f"{name}{i}", [f"{name}0{i}", f"{name}1{i}"])
    spec.total("n", ["r0", "r1"])
    return spec, k, sum(rows)


def drawn_nested_releases(rng: random.Random) -> tuple[Spec, int, int]:
    """One classification released for a population and for a part of it, with differences as targets."""
    k = rng.choice((3, 5))
    levels = range(rng.choice((2, 3)))
    rest = [rng.randint(0, 6) for _ in levels]
    gone = [rng.randint(0, 3) for _ in levels]
    spec = Spec()
    spec.shown("all", sum(rest) + sum(gone))
    rule, further = rng.choice(RULES), rng.choice((0.2, 0.5, 1.0))
    for level in levels:
        state(spec, f"all|{level}", rest[level] + gone[level], rule, k, rng, further)
    rule, further = rng.choice(RULES), rng.choice((0.2, 0.5, 1.0))
    state(spec, "rest", sum(rest), rule, k, rng, further)
    for level in levels:
        state(spec, f"rest|{level}", rest[level], rule, k, rng, further)
    spec.total("all", [f"all|{level}" for level in levels])
    spec.total("rest", [f"rest|{level}" for level in levels])
    spec.difference("gone", "all", "rest")
    for level in levels:
        if rng.random() < 0.5:
            spec.difference(f"gone|{level}", f"all|{level}", f"rest|{level}")
        else:  # the nesting alone, without a count for the difference
            spec.subset(f"rest|{level}", f"all|{level}")
    return spec, k, sum(rest) + sum(gone)


def drawn_table_with_an_error(rng: random.Random) -> tuple[Spec, int, int]:
    """A drawn table in which one shown count is off by one, so that the release may contradict itself."""
    spec, k, cap = drawn_table(rng)
    position = rng.choice([i for i, call in enumerate(spec.calls) if call[0] == "shown"])
    key, value = spec.calls[position][1]
    spec.calls[position] = ("shown", (key, value + 1), {})
    spec.bounds[key] = (value + 1, value + 1)
    return spec, k, cap + 1


DRAWN = (
    [(drawn_table, seed) for seed in range(16)]
    + [(drawn_linked_tables, seed) for seed in range(8)]
    + [(drawn_nested_releases, seed) for seed in range(10)]
    + [(drawn_table_with_an_error, seed) for seed in range(10)]
)


@pytest.mark.parametrize(("draw", "seed"), DRAWN, ids=[f"{draw.__name__}-{seed}" for draw, seed in DRAWN])
def test_the_solver_agrees_with_exhaustive_search(draw, seed):
    spec, k, cap = draw(random.Random(seed))
    listed = spec.possible(cap)
    exists = all(listed.values())
    assert exists or not any(listed.values())
    small = set(range(1, k))
    complete = run(spec, k, values="all")
    brief = run(spec, k)
    for result in (complete, brief):
        assert result.consistent is exists and result.unsettled == 0 and result.rejected == 0
        assert set(result.findings) == set(spec.bounds)
        for key, values in listed.items():
            finding = result[key]
            assert finding.sensitive == values & small, key
            assert finding.zero is (0 in values) and finding.above is any(v >= k for v in values), key
            assert finding.passes is (exists and values & small in (set(), small)), key
        assert result.passes is (
            exists and all(values & small in (set(), small) for values in listed.values())
        )
    for key, values in listed.items():
        assert complete[key].feasible == values, key


def test_the_drawn_systems_cover_what_they_are_meant_to():
    """The comparison above is only worth its name if the draws are varied."""
    seen = {"inconsistent": 0, "passes": 0, "fails": 0, "exact": 0, "restated": 0}
    for draw, seed in DRAWN:
        spec, k, _ = draw(random.Random(seed))
        result = audit.solve(spec.reader(), k)
        seen["inconsistent"] += result.consistent is False
        seen["passes"] += result.passes is True
        seen["fails"] += result.consistent is True and result.passes is False
        seen["exact"] += any(
            len(f.sensitive) == 1 and f.zero is False and f.above is False for f in result.findings.values()
        )
        names = [call[1][0] for call in spec.calls if call[0] in ("shown", "hidden")]
        seen["restated"] += len(names) != len(set(names))
    assert all(count >= 3 for count in seen.values()), seen


# ----------------------------------------------------------------------------- evidence
def test_every_possible_value_comes_with_an_assignment_that_checks_out():
    spec = two_by_two((22, 18), (20, 20), *AT_LEAST_ONE)
    result = audit.solve(spec.reader(), 5, values="all")
    checked = 0
    for key, finding in result.findings.items():
        for value in finding.feasible:
            witness = result.witness(key, value)
            assert witness[key] == value and set(witness) == set(spec.bounds)
            assert all(type(v) is int for v in witness.values())
            spec.check(witness)
            checked += 1
    assert checked == 5 + 17 * 4  # five shown counts, and seventeen values for each of the four cells
    assert result.witness("x00", audit.ABOVE)["x00"] >= 5
    for key, value in (("x00", 2), ("x00", 20), ("n", 39)):  # values that are not possible
        with pytest.raises(KeyError):
            result.witness(key, value)
    with pytest.raises(KeyError):
        result.witness("missing", 1)


@pytest.mark.parametrize("status", [audit.LIMIT, "other: the solver gave up"])
def test_a_question_the_solver_does_not_settle_is_counted_and_never_read_as_a_pass(status):
    def stuck(program, time_limit):
        return status, None

    spec = line(60, 68, *AT_LEAST_ONE)  # with a working solver this release passes
    result = run(spec, 5, solver=stuck)
    y = result["y"]
    assert y.sensitive == frozenset() and y.unsettled == {1, 2, 3, 4} and y.zero is False and y.above is None
    assert y.passes is None and result.passes is None and result.consistent is None
    # open: 1 to 4 and the values from 5 upward for y and for z, and whether x and t can be as shown at all
    assert result.unsettled == 12 and result.rejected == 0 and result.solves > 0
    assert result["x"].passes is True  # 60 is shown: none of 1 to 4 is possible, whatever the solver does
    assert audit.outcome(y, true=4, k=5) == "unsettled"
    assert run(spec, 5, values="all", solver=stuck)["y"].feasible is None
    # a release that fails needs no solver to fail
    alone = Spec()
    alone.shown("extra", 3)
    assert run(alone, 5, solver=stuck).passes is False
    # beside counts that the solver leaves open it is still never a pass
    spec.shown("extra", 3)
    assert run(spec, 5, solver=stuck).passes is not True


def test_nothing_is_called_possible_until_an_assignment_of_every_count_is_known():
    spec = line(60, 68, *AT_LEAST_ONE)
    spec.shown("m", 20)  # a second line that shares no count with the first
    spec.hidden("u", *AT_LEAST_ONE)
    spec.hidden("v", *AT_LEAST_ONE)
    spec.total("m", ["u", "v"])

    def stuck_on_the_second_line(program, time_limit):
        return (audit.LIMIT, None) if "u" in program.keys else audit.highs(program, time_limit)

    result = run(spec, 5, solver=stuck_on_the_second_line)
    assert result.consistent is None and result.passes is None
    for key in ("y", "u"):
        assert result[key].sensitive == frozenset() and result[key].unsettled == {1, 2, 3, 4}
    with pytest.raises(KeyError):
        result.witness("y", 4)
    assert run(spec, 5).passes is True  # with every question answered the two lines pass


def test_one_open_question_is_reported_for_the_count_it_concerns():
    def silent_on_one(program, time_limit):
        position = program.keys.index("t")
        if program.lower[position] == program.upper[position] == 1:
            return audit.LIMIT, None
        return audit.highs(program, time_limit)

    result = run(parity(), 5, solver=silent_on_one)
    t = result["t"]
    assert t.unsettled == {1} and t.sensitive == {2, 4} and t.zero is True and t.above is True
    assert result.unsettled == 1 and result.consistent is True
    # 3 is ruled out and 2 and 4 are not, so the count fails whatever the answer about 1 would be
    assert t.passes is False and result.passes is False
    assert audit.outcome(t, true=2, k=5) == "narrowed"
    assert run(parity(), 5, values="all", solver=silent_on_one)["t"].feasible is None


@pytest.mark.parametrize(
    "answer",
    [
        [0, 0],
        [0.5, 0.5],
        [1, 1],
        [8, 0],
        [4],
        [4, 4, 4],
        None,
        ["4", "4"],
        [float("nan"), 4.0],
        [float("inf"), 4],
    ],
    ids=str,
)
def test_an_answer_that_breaks_a_statement_is_rejected(answer):
    def wrong(program, time_limit):
        return audit.FEASIBLE, answer

    result = run(line(60, 68, *AT_LEAST_ONE), 5, solver=wrong)
    assert result.rejected == result.solves > 0 and result.consistent is None and result.passes is None
    assert result["y"].sensitive == frozenset() and result["y"].unsettled == {1, 2, 3, 4}


def test_an_answer_that_breaks_an_inclusion_is_rejected():
    # 7 and 3 sum to 10 and lie within their bounds, but the first count must be no larger than the second
    spec = Spec()
    spec.shown("t", 10)
    spec.hidden("part", *ANY)
    spec.hidden("whole", *ANY)
    spec.total("t", ["part", "whole"])
    spec.subset("part", "whole")

    def the_wrong_way_round(program, time_limit):
        return audit.FEASIBLE, [{"part": 7, "whole": 3}[key] for key in program.keys]

    result = run(spec, 5, solver=the_wrong_way_round)
    assert result.rejected == result.solves > 0 and result.consistent is None and result.passes is None


def test_the_solver_is_taken_at_its_word_when_it_says_that_no_assignment_exists():
    """The one answer that is not checked, which is why the comparison with exhaustive search exists."""

    def no(program, time_limit):
        return audit.INFEASIBLE, None

    result = run(line(60, 68, *AT_LEAST_ONE), 5, solver=no)  # a release that passes with a working solver
    assert result.consistent is False and result.passes is False and result.rejected == 0


def test_an_answer_is_accepted_only_for_what_it_shows():
    def fours(program, time_limit):
        return audit.FEASIBLE, [4.0000001, 3.9999999]

    result = run(line(60, 68, *AT_LEAST_ONE), 5, solver=fours)
    # 4 and 4 is an assignment, so 4 is possible; it says nothing about 1, 2 and 3
    assert result.consistent is True and result["y"].sensitive == {4} and result["y"].unsettled == {1, 2, 3}
    assert result["y"].passes is None and result.passes is None and 0 < result.rejected < result.solves
    assert result.witness("y", 4) == {"x": 60, "y": 4, "z": 4, "t": 68}


def test_an_answer_may_come_as_numpy_values():
    def as_array(program, time_limit):
        status, values = audit.highs(program, time_limit)
        return status, (None if values is None else np.array(values))

    def as_integers(program, time_limit):
        status, values = audit.highs(program, time_limit)
        return status, (None if values is None else [np.int64(round(value)) for value in values])

    for solver in (as_array, as_integers):
        result = run(line(60, 68, *AT_LEAST_ONE), 5, solver=solver)
        assert result.passes is True and result.rejected == 0
        assert all(type(value) is int for value in result.witness("y", 1).values())


def test_highs_answers_a_program_directly():
    def program(lower, upper, *rows):
        return audit.Program(keys=("a", "b"), lower=lower, upper=upper, rows=rows)

    both = ((0, 1), (1, 1))  # a + b
    status, values = audit.highs(program((1, 1), (None, None), (both, 8, 8)))
    a, b = (round(value) for value in values)
    assert status == audit.FEASIBLE and a + b == 8 and a >= 1 and b >= 1
    assert audit.highs(program((1, 1), (None, None), (both, 1, 1))) == (audit.INFEASIBLE, None)
    assert audit.highs(program((5, 0), (9, 4), (both, 8, 8)), time_limit=5)[0] == audit.FEASIBLE
    assert audit.highs(program((0, 0), (5, 2), (both, 8, 8)))[0] == audit.INFEASIBLE  # at most 5 + 2
    # a row may be bounded on one side only: a - b is at least 3, and a + b is at most 4
    status, values = audit.highs(program((0, 0), (None, None), (((0, 1), (1, -1)), 3, None), (both, None, 4)))
    a, b = (round(value) for value in values)
    assert status == audit.FEASIBLE and a - b >= 3 and a + b <= 4
    # only integers count: twice a count is never 3
    assert audit.highs(program((0, 0), (9, 9), (((0, 2),), 3, 3)))[0] == audit.INFEASIBLE
    assert audit.highs(program((0, 0), (9, 9), (((0, 2),), 4, 4)))[0] == audit.FEASIBLE
    # without rows any integers within the bounds will do
    status, values = audit.highs(program((2, 3), (2, None)))
    assert status == audit.FEASIBLE and round(values[0]) == 2 and round(values[1]) >= 3


def test_the_complete_set_needs_an_upper_bound():
    spec = Spec()
    spec.hidden("a", *AT_LEAST_ONE)
    result = run(spec, 5)
    assert result["a"].sensitive == {1, 2, 3, 4} and result["a"].above is True and result.passes is True
    with pytest.raises(ValueError, match="upper bound"):
        audit.solve(spec.reader(), 5, values="all")


def test_the_order_of_statements_does_not_change_the_findings():
    for spec in (two_by_two((22, 18), (20, 20), *AT_LEAST_ONE), parity(), line(60, 68, *ANY)):
        first = audit.solve(spec.reader(), 5, values="all")
        for seed in range(3):
            again = audit.solve(spec.reader(shuffle=random.Random(seed)), 5, values="all")
            assert set(again.findings) == set(first.findings)
            for key, finding in first.findings.items():
                assert again[key].feasible == finding.feasible and again[key].passes is finding.passes


# ----------------------------------------------------------------------------- statements and what is refused
def test_statements_about_one_count_add_up():
    reader = audit.Reader()
    reader.hidden("a")
    assert reader.bounds("a") == (0, None)  # hidden, and nothing more is known
    reader.hidden("a", 1, 9)
    reader.count("a", 0, 7)
    reader.hidden("a", 2)
    reader.hidden("a", 1, 8)  # weaker than what is already known, so it changes nothing
    assert reader.bounds("a") == (2, 7) and reader.keys == ("a",)
    first = audit.solve(reader, 5, values="all")
    assert first["a"].feasible == set(range(2, 8)) and first.passes is False
    assert audit.solve(reader, 5, values="all")["a"].feasible == first["a"].feasible  # a reader can be reused
    reader.shown("a", 5)
    assert reader.bounds("a") == (5, 5) and audit.solve(reader, 5).passes is True
    # a statement that contradicts the others is kept: the reader then holds a release that cannot be true
    reader.shown("a", 6)
    assert reader.bounds("a") == (6, 5)
    result = audit.solve(reader, 5)
    assert result.consistent is False and result.passes is False


def test_statements_that_make_no_sense_are_refused():
    reader = audit.Reader()
    with pytest.raises(ValueError):
        reader.count("a", -1)
    with pytest.raises(ValueError):
        reader.count("a", 3, 2)
    for value in (2.5, 3.0, "3", True, None):
        with pytest.raises(TypeError):
            reader.shown("a", value)
    for key in (3, None, b"a"):
        with pytest.raises(TypeError):
            reader.count(key)
    with pytest.raises(ValueError):
        reader.count("")
    assert reader.keys == ()  # a refused statement leaves nothing behind
    reader.shown("a", np.int64(7))
    reader.hidden("b", np.int32(1), np.int64(4))
    reader.shown("t", 9)
    reader.count("unseen", target=False)
    assert reader.keys == ("a", "b", "t", "unseen") and reader.bounds("b") == (1, 4)
    with pytest.raises(ValueError):
        reader.total("t", [])
    with pytest.raises(ValueError):
        reader.total("t", ["a", "a"])
    with pytest.raises(ValueError):
        reader.total("t", ["a", "t"])
    with pytest.raises(ValueError):
        reader.subset("a", "a")
    with pytest.raises(ValueError):
        reader.count("unseen")  # it was declared as a count that is not judged
    for call in (
        lambda: reader.total("t", ["a", "missing"]),
        lambda: reader.total("missing", ["a"]),
        lambda: reader.subset("a", "missing"),
        lambda: reader.subset("missing", "a"),
        lambda: reader.difference("d", "missing", "a"),
        lambda: reader.difference("d", "a", "missing"),
        lambda: reader.bounds("missing"),
    ):
        with pytest.raises(KeyError):
            call()
    assert "d" not in reader.keys
    reader.total("t", ["a", "b"])
    result = audit.solve(reader, 5, values="all")
    assert result["b"].feasible == {2} and type(result.witness("b", 2)["a"]) is int


def test_thresholds_and_modes_that_cannot_be_judged_are_refused():
    reader = audit.Reader()
    reader.shown("a", 7)
    for k in (0, 1, 2, -5):  # at k = 2 one value is both the only small value and all of them
        with pytest.raises(ValueError):
            audit.solve(reader, k)
    for k in (5.0, "5", True, None):
        with pytest.raises(TypeError):
            audit.solve(reader, k)
    with pytest.raises(ValueError):
        audit.solve(reader, 5, values="some")
    assert audit.solve(reader, np.int64(3)).k == 3


def test_a_time_limit_must_be_positive():
    reader = line(60, 68, *AT_LEAST_ONE).reader()
    for limit in (0, -1, -0.5):
        with pytest.raises(ValueError):
            audit.solve(reader, 5, time_limit=limit)
    assert audit.solve(reader, 5, time_limit=30).passes is True


def test_outcome_is_about_small_true_values_the_reader_allows():
    result = run(line(60, 68, *small_only(5)), 5)  # both hidden cells are 4
    y = result["y"]
    assert audit.outcome(y, true=4, k=5) == "exact"
    assert audit.outcome(result["x"], true=60, k=5) is None and audit.outcome(y, true=0, k=5) is None
    with pytest.raises(ValueError, match="not possible"):
        audit.outcome(y, true=3, k=5)
    with pytest.raises(ValueError, match="k = 5"):
        audit.outcome(y, true=4, k=11)
    with pytest.raises(TypeError):
        audit.outcome(y, true=4.0, k=5)


def test_a_missing_scipy_is_reported_with_the_extra_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "scipy.optimize", None)
    with pytest.raises(ImportError, match=r"geniekit\[audit\]"):
        audit.solve(line(60, 68, *AT_LEAST_ONE).reader(), 5)
    # when nothing is hidden there is nothing to solve, and SciPy is not needed
    shown = audit.Reader()
    shown.shown("a", 3)
    assert audit.solve(shown, 5).passes is False


def test_a_result_reports_its_settings_and_effort():
    result = run(line(60, 68, *AT_LEAST_ONE), 5)
    assert result.k == 5 and result.values == "sensitive" and run(parity(), 11, values="all").values == "all"
    assert type(result.solves) is int and result.solves > 0 and result.rejected == 0
    assert isinstance(result.seconds, float) and result.seconds >= 0
    assert list(result.findings) == ["x", "y", "z", "t"] and result["y"].key == "y" and result["y"].k == 5
    with pytest.raises(KeyError):
        result["missing"]
    # a time limit per question is passed on to the solver, and None means no limit
    limits = []

    def recording(program, time_limit):
        limits.append(time_limit)
        return audit.highs(program, time_limit)

    audit.solve(line(60, 68, *AT_LEAST_ONE).reader(), 5, time_limit=2.5, solver=recording)
    audit.solve(line(60, 68, *AT_LEAST_ONE).reader(), 5, time_limit=None, solver=recording)
    assert set(limits) == {2.5, None}


# ----------------------------------------------------------------------------- the arithmetic switched off
def unasked(program, time_limit):
    """A solver for cases in which no question may reach it."""
    raise AssertionError("no question should reach the solver")


def stated_from_above(spec: Spec) -> bool:
    """Whether an upper bound is stated for every judged count of a system."""
    return all(spec.bounds[key][1] is not None for key, target in spec.targets.items() if target)


def test_a_result_reports_whether_the_arithmetic_was_used():
    spec = line(60, 68, *AT_LEAST_ONE)
    assert run(spec, 5, arithmetic=False).arithmetic is False
    assert run(spec, 5, arithmetic=True).arithmetic is True and run(spec, 5).arithmetic is True
    for value in (0, 1, None, "off"):
        with pytest.raises(TypeError, match="True or False"):
            audit.solve(spec.reader(), 5, arithmetic=value)


@pytest.mark.parametrize(("draw", "seed"), DRAWN, ids=[f"{draw.__name__}-{seed}" for draw, seed in DRAWN])
def test_the_findings_are_the_same_without_the_arithmetic(draw, seed):
    spec, k, _ = draw(random.Random(seed))
    with_it, without = run(spec, k), run(spec, k, arithmetic=False)
    assert without.unsettled == 0 and without.rejected == 0
    assert without.consistent is with_it.consistent and without.passes is with_it.passes
    assert dict(without.findings) == dict(with_it.findings)
    assert without.solves >= with_it.solves  # the arithmetic only ever spares the solver a question
    if stated_from_above(spec):  # then the complete sets can be listed both ways
        complete = run(spec, k, values="all", arithmetic=False)
        assert dict(complete.findings) == dict(run(spec, k, values="all").findings)


def test_the_drawn_systems_put_the_switch_to_work():
    """The comparison above says little unless the arithmetic settles questions in the drawn systems."""
    seen = {"more questions": 0, "complete sets": 0}
    for draw, seed in DRAWN:
        spec, k, _ = draw(random.Random(seed))
        with_it = audit.solve(spec.reader(), k)
        without = audit.solve(spec.reader(), k, arithmetic=False)
        seen["more questions"] += without.solves > with_it.solves
        seen["complete sets"] += stated_from_above(spec)
    assert all(count >= 3 for count in seen.values()), seen


def test_without_the_arithmetic_the_solver_is_asked_what_the_arithmetic_rules_out():
    # row totals 22 and 18, column totals 20 and 20, every cell at least 1: x00 lies from 3 to 19
    spec = two_by_two((22, 18), (20, 20), *AT_LEAST_ONE)

    def asked_whether_x00_is_one(**options) -> tuple[audit.Result, int]:
        asked = []

        def recording(program, time_limit):
            place = program.keys.index("x00")
            asked.append(program.lower[place] == program.upper[place] == 1)
            return audit.highs(program, time_limit)

        return run(spec, 5, solver=recording, **options), sum(asked)

    without, times = asked_whether_x00_is_one(arithmetic=False)
    assert times == 1 and without["x00"].sensitive == {3, 4}
    with_it, times = asked_whether_x00_is_one()
    assert times == 0  # 1 lies below the bound that follows from the margins, so there is nothing to ask
    assert dict(without.findings) == dict(with_it.findings) and without.solves > with_it.solves


def test_without_the_arithmetic_statements_the_solver_never_sees_are_checked_directly():
    def shown(**counts: int) -> Spec:
        spec = Spec()
        for key, value in counts.items():
            spec.shown(key, value)
        return spec

    broken_sum = shown(a=30, b=5, t=33)
    broken_sum.total("t", ["a", "b"])
    broken_inclusion = shown(part=7, whole=6)
    broken_inclusion.subset("part", "whole")
    shown_twice = shown(a=17)
    shown_twice.shown("a", 18)
    excluded = Spec()  # at least 6 and at most 5, and neither statement is exact
    excluded.count("a", 6)
    excluded.count("a", 0, 5)
    beside_a_hidden_pair = line(60, 68, *AT_LEAST_ONE)  # on its own this line passes
    for key, value in (("a", 30), ("b", 5), ("u", 33)):
        beside_a_hidden_pair.shown(key, value)
    beside_a_hidden_pair.total("u", ["a", "b"])
    for spec in (broken_sum, broken_inclusion, shown_twice, excluded, beside_a_hidden_pair):
        result = run(spec, 5, arithmetic=False, solver=unasked)
        assert result.consistent is False and result.passes is False and result.solves == 0
        assert all(finding.passes is False for finding in result.findings.values())
        assert dict(result.findings) == dict(run(spec, 5).findings)
    # shown counts that agree with each other need no solver either, and pass
    sound = shown(a=30, b=5, t=35)
    sound.total("t", ["a", "b"])
    sound.subset("b", "a")
    result = run(sound, 5, arithmetic=False, solver=unasked)
    assert result.consistent is True and result.passes is True and result.solves == 0


def test_without_the_arithmetic_the_solver_finds_a_release_that_cannot_be_true():
    spec = twenty()  # two counts that are said to be small cannot sum to 20
    spec.hidden("small", *small_only(5))
    spec.hidden("partner", *small_only(5))
    spec.total("t", ["small", "partner", "c", "d"])
    with_it, without = run(spec, 5), run(spec, 5, arithmetic=False)
    assert with_it.consistent is False and with_it.solves == 0  # the bounds that follow exclude each other
    assert without.consistent is False and without.passes is False and without.solves == 1
    assert dict(without.findings) == dict(with_it.findings)
    assert run(spec, 5, values="all", arithmetic=False)["small"].feasible == frozenset()


@pytest.mark.parametrize("status", [audit.LIMIT, "other: the solver gave up"])
def test_without_the_arithmetic_an_open_question_is_still_never_read_as_a_pass(status):
    def stuck(program, time_limit):
        return status, None

    spec = line(60, 68, *AT_LEAST_ONE)
    with_it, without = run(spec, 5, solver=stuck), run(spec, 5, solver=stuck, arithmetic=False)
    y = without["y"]
    assert y.sensitive == frozenset() and y.unsettled == {1, 2, 3, 4} and y.zero is False and y.above is None
    assert y.passes is None and without.passes is None and without.consistent is None
    assert without.unsettled == 12 and without.rejected == 0 and without.solves > 0
    assert dict(without.findings) == dict(with_it.findings)  # every bound that matters here is a stated one
    # what the arithmetic settles stays open without it: the margins rule out 1 and 2 for x00
    table = two_by_two((22, 18), (20, 20), *AT_LEAST_ONE)
    assert run(table, 5, solver=stuck)["x00"].unsettled == {3, 4}
    left_open = run(table, 5, solver=stuck, arithmetic=False)
    assert left_open["x00"].unsettled == {1, 2, 3, 4} and left_open.passes is None


@pytest.mark.parametrize("answer", [[0, 0], [0.5, 0.5], [1, 1], [8, 0], [4], None], ids=str)
def test_without_the_arithmetic_an_answer_that_breaks_a_statement_is_rejected(answer):
    def wrong(program, time_limit):
        return audit.FEASIBLE, answer

    result = run(line(60, 68, *AT_LEAST_ONE), 5, solver=wrong, arithmetic=False)
    assert result.rejected == result.solves > 0 and result.consistent is None and result.passes is None
    assert result["y"].sensitive == frozenset() and result["y"].unsettled == {1, 2, 3, 4}


def test_without_the_arithmetic_an_answer_counts_only_for_what_it_shows():
    def fours(program, time_limit):
        return audit.FEASIBLE, [4.0000001, 3.9999999]

    result = run(line(60, 68, *AT_LEAST_ONE), 5, solver=fours, arithmetic=False)
    assert result.consistent is True and result["y"].sensitive == {4} and result["y"].unsettled == {1, 2, 3}
    assert result["y"].passes is None and result.passes is None and 0 < result.rejected < result.solves

    def no(program, time_limit):
        return audit.INFEASIBLE, None

    refuted = run(line(60, 68, *AT_LEAST_ONE), 5, solver=no, arithmetic=False)
    assert refuted.consistent is False and refuted.passes is False and refuted.rejected == 0


def test_without_the_arithmetic_the_complete_set_needs_stated_upper_bounds():
    stated = line(60, 68, *small_only(11))  # each hidden cell is stated to lie from 1 to 10
    without, with_it = run(stated, 11, values="all", arithmetic=False), run(stated, 11, values="all")
    assert without["y"].feasible == set(range(1, 8)) == with_it["y"].feasible
    assert dict(without.findings) == dict(with_it.findings) and without.solves > with_it.solves
    # a cell that is only said to be at least 1 gets its upper bound of 7 from the sum, by the arithmetic
    derived = line(60, 68, *AT_LEAST_ONE)
    assert run(derived, 5, values="all")["y"].feasible == set(range(1, 8))
    with pytest.raises(ValueError, match="arithmetic"):
        audit.solve(derived.reader(), 5, values="all", arithmetic=False)
    # the verdicts need no upper bound
    brief = run(derived, 5, arithmetic=False)
    assert brief["y"].sensitive == {1, 2, 3, 4} and brief["y"].above is True and brief.passes is True

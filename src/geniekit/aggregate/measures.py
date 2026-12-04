"""What a release tells about whole groups of patients: a measure beside the verdict of an audit.

The audit of a release says whether a reader can narrow a small count. A release can pass that audit and
still tell something about every patient of a group. When all patients of one sex, of one institution, or
of one level of race and ethnicity have the same value of a variable, and the reader can see from the
release that they do, then the value is known for each of them.

:func:`group_disclosure` counts how often that is so in the true tables of a cohort, and how often the
reader can establish it from the release. It is a measure, and it is not part of passing. It returns numbers
only: counts of pairs of a group and a variable, with no name of a group and no level.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from . import release
from .audit import Finding
from .model import MISSING, Truth, check
from .release import Audit

__all__ = [
    "GROUPS",
    "GroupDisclosure",
    "group_disclosure",
]

GROUPS = ("sex", "institution", "race_ethnicity")

_ZERO, _MORE, _OPEN = "zero", "more", "open"


@dataclass(frozen=True)
class GroupDisclosure:
    """The outcome of :func:`group_disclosure`: counts of pairs of a group and a row variable.

    ``pairs`` counts the pairs in which, by the true tables, every patient of the group has the same value
    of the row variable, other than a missing one. ``established`` counts those of them that the reader can
    establish from the release, and ``unsettled`` those for which that was left open. ``variables`` names
    the group variables for which the truth holds two-way tables of the cohort. A group variable that is not
    among them adds no pair.
    """

    pairs: int
    established: int
    unsettled: int
    variables: tuple[str, ...]


def _says(finding: Finding) -> str | None:
    """What a finding says of a count whose true value is 0, or None when it rules that value out."""
    if finding.zero is False:
        return None
    if finding.sensitive or finding.above:
        return _MORE
    if finding.unsettled or finding.above is None or finding.zero is None:
        return _OPEN
    return _ZERO


def group_disclosure(truth: Truth, audit: Audit, *, groups: Iterable[str] = GROUPS) -> GroupDisclosure:
    """Count the pairs of a group and a row variable in which a release tells the value of a whole group.

    ``truth`` holds the true tables, and ``audit`` is the audit of a release of that truth, taken alone or
    with other releases held together. A group is a level of one of ``groups`` that holds at least one
    patient, and the patients without a value of such a variable are a group as well. The pairs are looked
    for in the two-way tables of the cohort in which one variable is one of ``groups``. The other variable
    of the table is the row variable of the pair, and a table of two group variables is read both ways.

    A pair is counted when one cell of the line of the group holds every patient of the group, and the level
    of that cell is not :data:`geniekit.aggregate.model.MISSING`. The reader has established the pair when
    the finding of every other cell of that line leaves 0 as its only possible value, whether the 0 is shown
    or follows from other counts. The reader does not have to know that the group holds a patient. A pair is
    unsettled when no other cell of the line is known to have a possible value above 0 and a question about
    one of them was left open.

    A ValueError is raised for an audit that holds no finding for a cell that is needed, and for one that
    rules out the true value of such a cell: it is then not the audit of a release of this truth.
    """
    check(truth)
    if not isinstance(audit, Audit):
        raise TypeError("the audit of a release of the truth is needed")
    if isinstance(groups, str):
        raise TypeError("groups must be the names of the group variables, not one text")
    groups = tuple(groups)
    cohort = next(name for name, population in truth.populations.items() if population.subset_of is None)
    levels = truth.populations[cohort].variables
    findings = audit.result.findings
    read: set[tuple[str, str]] = set()
    pairs = established = unsettled = 0
    for name, table in truth.tables.items():
        if table.population != cohort or table.columns is None or table.columns == table.rows:
            continue
        for group, other in ((table.rows, table.columns), (table.columns, table.rows)):
            if group not in groups or (group, other) in read:
                continue
            read.add((group, other))
            for level in levels[group]:
                size = table.counts[release.key(cohort, **{group: level})]
                line = {value: release.key(cohort, **{group: level, other: value}) for value in levels[other]}
                same = [value for value, count in line.items() if table.counts[count] == size]
                if size == 0 or not same or same[0] == MISSING:
                    continue
                pairs += 1
                said = []
                for value, count in line.items():
                    if value == same[0]:
                        continue
                    if count not in findings:
                        raise ValueError(f"table {name}: the audit holds no finding for one of its cells")
                    says = _says(findings[count])
                    if says is None:
                        raise ValueError(
                            f"table {name}: the audit rules out the true value of one of its cells"
                        )
                    said.append(says)
                if _MORE in said:
                    continue
                if _OPEN in said:
                    unsettled += 1
                else:
                    established += 1
    variables = tuple(name for name in groups if any(group == name for group, _ in read))
    return GroupDisclosure(pairs=pairs, established=established, unsettled=unsettled, variables=variables)

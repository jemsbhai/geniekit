"""The tables of a server: the releases that the ledgers of its cohorts hold.

A ledger keeps every release that was given out for a cohort, and a release enters it only when the audit of
all of them, held together, passes. This module reads the ledger of a cohort that the server serves. A
release is listed by what its log declares, and it is given as the files of its release folder, as the ledger
holds them: the log ``release.json``, one file for each table under ``tables`` and, where the release has
statistics, one file for each under ``statistics``. With the files comes the SHA-256 that the ledger records
for them, so a reader can compare what was received with the ledger.

Every count that a server tells about a cohort is in these files. The list of the releases, the audit of a
ledger and the words of a refusal hold no count and no key of one. Of the audit of a ledger the server tells
the verdict and nothing else, because an audit names the counts that fail.
"""

from __future__ import annotations

import re
from typing import Annotated

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ResourceNotFoundError, ToolError
from pydantic import BaseModel, Field

from ..aggregate import ledger, release
from .cohorts import IN_USE, NOT_MADE, WAIT, Cohorts, RefusedError
from .metadata import ANNOTATIONS, _described
from .settings import Settings

__all__ = [
    "RELEASE",
    "RELEASES",
    "VERDICTS",
    "AuditedRelease",
    "AuditedReleases",
    "LedgerAudit",
    "ListedRelease",
    "ListedTable",
    "Tables",
    "register",
]

#: The addresses of the resources. Both are templates: the name of a cohort and the number of a release fill
#: them in.
RELEASES = "geniekit://cohorts/{cohort}/releases"
RELEASE = "geniekit://cohorts/{cohort}/releases/{number}"

#: The verdicts of an audit, as the package names them.
VERDICTS = ("pass", "fail", "unsettled")

# the number of a release in an address: written in one way, and no larger than a ledger can number
_NUMBER = re.compile(r"[1-9][0-9]{0,5}\Z")

#: The argument that names a cohort of the server.
Name = Annotated[str, Field(description="Name of a cohort, as list_cohorts gives it.")]


# ----------------------------------------------------------------------------- what the tools give
class ListedTable(BaseModel):
    """One table of a release, as the log of the release declares it."""

    name: str = Field(description="Name of the table. Its file is tables/<name>.csv.")
    rows: str = Field(description="Variable that classifies the rows.")
    columns: str | None = Field(description="Variable that classifies the columns. A one-way table has none.")
    population: str = Field(description="Name of the population that the table counts, as the log has it.")
    label: str = Field(description="Label of that population.")
    part_of: str | None = Field(
        description="Name of the population that it is a part of. The whole cohort is a part of none."
    )
    where: dict[str, list[str]] = Field(
        description=(
            "The filter that defines the population: each filter variable with its chosen levels. It is "
            "empty for the whole cohort, and for a part whose log gives no definition."
        )
    )


class ListedRelease(BaseModel):
    """One release of a ledger, by what its log declares."""

    number: int = Field(
        description="Number of the release in the ledger, from 1 in the order in which they were given out."
    )
    sha256: str = Field(description="SHA-256 that the ledger records for the files of the release.")
    policy: str = Field(description="Policy that made the release, as its log names it.")
    tables: list[ListedTable] = Field(description="The tables of the release.")
    statistics: list[str] = Field(
        description="Names of its files of statistics. A release of counts alone has none."
    )


class AuditedReleases(BaseModel):
    """The releases that the ledger of a cohort holds, a part of the list at a time."""

    cohort: str = Field(description="Name of the cohort, which is the name of its ledger folder.")
    total: int = Field(description="Number of releases that the ledger holds.")
    offset: int = Field(description="Number of releases that were passed over.")
    releases: list[ListedRelease] = Field(
        description="The releases from the offset on, up to the limit, in the order of their numbers."
    )


class AuditedRelease(BaseModel):
    """One release of a ledger, as the files that the ledger holds."""

    cohort: str = Field(description="Name of the cohort, which is the name of its ledger folder.")
    number: int = Field(description="Number of the release in the ledger.")
    sha256: str = Field(
        description=(
            "SHA-256 that the ledger records for the release. It is taken over a text with one line for each "
            "file: the path of the file, a space, and the SHA-256 of the bytes of the file, which are its "
            "text in UTF-8. The lines are sorted, and each ends with a line feed."
        )
    )
    files: dict[str, str] = Field(
        description=(
            "The text of each file under its path in the release folder: release.json, tables/<name>.csv "
            "and, where the release has statistics, statistics/<name>.csv."
        )
    )


class LedgerAudit(BaseModel):
    """The verdict of the audit of everything that the ledger of a cohort holds."""

    cohort: str = Field(description="Name of the cohort, which is the name of its ledger folder.")
    verdict: str = Field(description=f"{VERDICTS[0]}, {VERDICTS[1]} or {VERDICTS[2]}.")
    threshold: int = Field(description="Threshold k at which everything in the ledger is audited.")
    cohort_size: int = Field(description="Published number of patients of the cohort.")
    releases: int = Field(description="Number of releases that were audited together.")


# ----------------------------------------------------------------------------- helpers
def _entry(number: int, sha256: str, made: release.Release) -> ListedRelease:
    """One release of a ledger as the list gives it: what its log declares, and no count."""
    tables = []
    for name, table in made.tables.items():
        population = made.populations[table.population]
        tables.append(
            ListedTable(
                name=name,
                rows=table.rows,
                columns=table.columns,
                population=table.population,
                label=population.label,
                part_of=population.subset_of,
                where={variable: list(levels) for variable, levels in population.where.items()},
            )
        )
    return ListedRelease(
        number=number, sha256=sha256, policy=made.policy, tables=tables, statistics=list(made.statistics)
    )


def _no_release(name: str, number: object, held: int) -> str:
    """The words of the server for a number under which a ledger holds no release."""
    if held == 0:
        known = "It holds no release yet."
    elif held == 1:
        known = "It holds one release, which has the number 1."
    else:
        known = f"Its releases have the numbers 1 to {held}."
    return f"The ledger of the cohort {name} has no release {number}. {known}"


# ----------------------------------------------------------------------------- the tables of a server
class Tables:
    """The tables of one server: the releases that the ledgers of its cohorts hold.

    A ledger is read anew for every question, under its lock, so a release that entered it while the server
    runs is told from the next question on. Nothing is kept between two questions, and nothing is written.
    """

    def __init__(self, settings: Settings, served: Cohorts) -> None:
        if settings.ledgers is None:
            raise ValueError("a server without a folder of ledgers holds no release")
        self.settings = settings
        self.cohorts = served

    # -- reading a ledger ------------------------------------------------------
    def _list(self, name: str, limit: int | None = None, offset: int = 0) -> AuditedReleases:
        """The releases of a served cohort from ``offset`` on; a :class:`RefusedError` for any other name."""
        held = self.cohorts.held(name)
        last = len(held.releases) if limit is None else offset + limit
        entries = [
            _entry(number, held.digests[number - 1], held.releases[number - 1])
            for number in range(offset + 1, min(last, len(held.releases)) + 1)
        ]
        return AuditedReleases(cohort=name, total=len(held.releases), offset=offset, releases=entries)

    def _one(self, name: str, number: int) -> AuditedRelease:
        """One release of a served cohort as its files; a :class:`RefusedError` for what is not there."""
        held = self.cohorts.held(name)
        if not 1 <= number <= len(held.releases):
            raise RefusedError(_no_release(name, number, len(held.releases)))
        try:
            files = ledger.files(self.settings.ledgers / name, number, within=WAIT)
            texts = {path: data.decode("utf-8") for path, data in files.items()}
        except TimeoutError:
            raise RefusedError(f"The cohort {name} is not served. {IN_USE}") from None
        except (ValueError, LookupError, OSError):
            raise RefusedError(f"The cohort {name} is not served. {NOT_MADE}") from None
        return AuditedRelease(cohort=name, number=number, sha256=ledger.digest(files), files=texts)

    def _audit(self, name: str) -> LedgerAudit:
        """The verdict on everything that the ledger of a served cohort holds, and no more of the audit."""
        held = self.cohorts.held(name)
        if not held.releases:
            raise RefusedError(
                f"The ledger of the cohort {name} holds no release, so there is nothing to audit."
            )
        try:
            report = held.audit(time_limit=self.settings.time_limit, within=self.settings.within)
        except release.FormatError:
            raise RefusedError(
                f"The releases of the cohort {name} cannot be held together, so they are not audited."
            ) from None
        return LedgerAudit(
            cohort=name,
            verdict=report.verdict,
            threshold=held.k,
            cohort_size=held.cohort_size,
            releases=len(held.releases),
        )

    # -- the tools -------------------------------------------------------------
    def list_audited_releases(
        self,
        cohort: Name,
        limit: Annotated[int, Field(ge=1, le=500, description="Largest number of releases to list.")] = 50,
        offset: Annotated[int, Field(ge=0, description="Number of releases to pass over.")] = 0,
    ) -> AuditedReleases:
        """List the releases that the ledger of a cohort holds.

        A ledger keeps every release that was given out for a cohort, in the order in which they were given
        out. A release entered it only when the audit of all of them, held together, passed. For each
        release: its number in the ledger, the SHA-256 that the ledger records for its files, the policy
        that made it, and its tables. A table is told by its name, by the variables of its rows and columns,
        and by the population that it counts, with the filter that defines a part of the cohort.

        The list holds no count. The counts of a release are in its files, which get_audited_release gives.
        The releases come a part at a time: ask again with a higher offset for the next part.
        """
        try:
            return self._list(cohort, limit, offset)
        except RefusedError as refused:
            raise ToolError(str(refused)) from None

    def get_audited_release(
        self,
        cohort: Name,
        number: Annotated[
            int, Field(ge=1, description="Number of the release, as list_audited_releases gives it.")
        ],
    ) -> AuditedRelease:
        """Give one release of a cohort as the files that its ledger holds.

        The files are the log release.json, one file for each table under tables and, where the release has
        statistics, one file for each under statistics. Each is given as its text under its path. The log
        declares the cohort, the policy, the threshold, the populations with the levels of their variables,
        and the tables. A hidden count is printed as the marker that the log names, and the log says between
        which bounds a hidden count lies and how a shown count is to be read.

        With the files come the number of the release and the SHA-256 that the ledger records for it, so
        that the files can be compared with the ledger. Every count that this server tells about a cohort is
        in such files.
        """
        try:
            return self._one(cohort, number)
        except RefusedError as refused:
            raise ToolError(str(refused)) from None

    def audit_cohort(self, cohort: Name) -> LedgerAudit:
        """Audit everything that the ledger of a cohort holds, held together, and give the verdict.

        The audit works out what a reader who holds every release of the ledger can tell about each count,
        at the threshold of the ledger and with the published size of the cohort. The verdict is pass when
        the reader can narrow no count down within the values from 1 to one below the threshold: for every
        count these values are all possible or all ruled out. It is fail when that does not hold, and
        unsettled when a question was still open after the time that the operator of the server allows. A
        pass is a statement about this reader. It is no guarantee of privacy.

        Of the audit the answer holds the verdict and nothing else. Beside it are the cohort, the threshold,
        the published size and the number of releases that were audited. No count is named. Nothing is
        written, and the ledger stays as it is.
        """
        try:
            return self._audit(cohort)
        except RefusedError as refused:
            raise ToolError(str(refused)) from None

    # -- the resources ---------------------------------------------------------
    def releases_of(self, cohort: str) -> AuditedReleases:
        """The releases that the ledger of one cohort holds, each by what its log declares.

        It holds what the tool list_audited_releases gives, for every release of the ledger at once, and no
        count.
        """
        try:
            return self._list(cohort)
        except RefusedError as refused:
            raise ResourceNotFoundError(str(refused)) from None

    def release_of(self, cohort: str, number: str) -> AuditedRelease:
        """One release of a cohort as the files that its ledger holds, with its number and its SHA-256.

        It holds what the tool get_audited_release gives. The number is written as the list of the releases
        gives it, without a leading zero.
        """
        try:
            if _NUMBER.match(number) is None:
                raise RefusedError(_no_release(cohort, number, len(self.cohorts.held(cohort).releases)))
            return self._one(cohort, int(number))
        except RefusedError as refused:
            raise ResourceNotFoundError(str(refused)) from None


# ----------------------------------------------------------------------------- registration
def register(server: MCPServer, settings: Settings, served: Cohorts) -> Tables:
    """Add the tools and the resources of this module to ``server``, in a fixed order.

    They read the ledgers of the cohorts that the server serves, so ``served`` is the
    :class:`~geniekit.server.cohorts.Cohorts` of a server that has a folder of ledgers. The
    :class:`Tables` of the server is returned.
    """
    held = Tables(settings, served)
    tools = (
        (held.list_audited_releases, "List the releases of a cohort"),
        (held.get_audited_release, "Give one release of a cohort"),
        (held.audit_cohort, "Audit the releases of a cohort together"),
    )
    for tool, title in tools:
        server.add_tool(tool, title=title, description=_described(tool), annotations=ANNOTATIONS)
    resources = (
        (held.releases_of, RELEASES, "releases", "Releases of a cohort"),
        (held.release_of, RELEASE, "release", "One release of a cohort: its files"),
    )
    for function, address, name, title in resources:
        server.resource(
            address,
            name=name,
            title=title,
            description=_described(function),
            mime_type="application/json",
        )(function)
    return held

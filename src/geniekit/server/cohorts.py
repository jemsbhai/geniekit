"""The cohorts that a server serves, and what it tells about them without a count.

A server serves the cohorts that have a ledger in the folder of the ledgers, and no other. The name of a
cohort is the name of its ledger folder. ``synthetic_<COHORT>_<patients>_<seed>`` names a synthetic cohort,
which the server generates from its name. Any other name is the folder of a release, ``<COHORT>_<version>``,
which the server reads from the folder of the releases, and only where the operator has set that folder.

A ledger is served when it is one that ``geniekit ledger make`` makes for the name of its folder: the name
has the form that the command takes, the ledger names the same cohort, it counts patients, and it holds the
number of patients that the name settles. Any other ledger is listed with the reason and is not served.

The table of patients of a cohort is built once, at the first question that needs it: the cohort is
harmonized with the defaults of the package, and the analytic table is made with the default index event
and line rules and brought to one row per patient. No tool of this module returns the table or a count from
it. A count of a cohort is told only in a release of its ledger, and a synthetic cohort is held to the same
rule. What is told is the published size of a cohort, the threshold of its ledger, and its row variables
with their levels, which every release of those variables declares as well.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Annotated

import pandas as pd
from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ResourceNotFoundError, ToolError
from pydantic import BaseModel, Field

from .. import aggregate, harmonize, io, releases, synthetic
from ..aggregate import ledger, model
from ..io.cohort import CLINICAL_TABLES, GENOMIC_TABLES
from .metadata import ANNOTATIONS, _declared_only, _described, _label, _unknown_cohort
from .settings import Settings

__all__ = [
    "COHORT",
    "COHORTS",
    "IN_USE",
    "KINDS",
    "NOT_MADE",
    "NO_FOLDER",
    "NO_RELEASES",
    "WAIT",
    "CohortDescription",
    "Cohorts",
    "ListedCohort",
    "RefusedError",
    "RowVariable",
    "ServedCohorts",
    "SyntheticCohort",
    "register",
    "summarize_synthetic_cohort",
]

#: The addresses of the resources. The second one is a template: the name of a cohort fills it in.
COHORTS = "geniekit://cohorts"
COHORT = "geniekit://cohorts/{cohort}"

#: The two kinds of cohort: one that the server generates from its name, and the folder of a release.
KINDS = ("synthetic", "release")

#: Seconds that a question waits for the lock of a ledger.
WAIT = 10.0

#: Why a cohort that has a ledger is not served, in the words of the server.
NOT_MADE = "Its folder does not hold a ledger as geniekit ledger make makes one for this name."
NO_RELEASES = "The server was started without a folder of releases, so it reads no release."
NO_FOLDER = "The folder of releases holds no folder of this name."
IN_USE = "Its ledger was in use and could not be read in time. Ask again."

_PREFIX = "synthetic_"
_UNIT = "patient"


# ----------------------------------------------------------------------------- what the tools give
class SyntheticCohort(BaseModel):
    """What a synthetic cohort is made of, with no count of what it holds."""

    name: str = Field(description="Name of the cohort, as a ledger and this server name it.")
    cohort: str = Field(description="Label of the public cohort whose format it follows.")
    version: str = Field(description="Version of the public release whose format it follows.")
    n_patients: int = Field(description="Number of patients, as it was asked for.")
    seed: int = Field(description="Seed of the generator, as it was asked for.")
    clinical_tables: list[str] = Field(
        description=(
            "Clinical tables that the generator makes for this cohort. A generated cohort lacks a table "
            "that would have no row."
        )
    )
    genomic_tables: list[str] = Field(description="Genomic tables that the generator makes for this cohort.")


class ListedCohort(BaseModel):
    """One cohort that has a ledger in the folder of the ledgers."""

    cohort: str = Field(description="Name of the cohort, which is the name of its ledger folder.")
    kind: str = Field(
        description=(
            f"{KINDS[0]} for a cohort that the server generates from its name, {KINDS[1]} for the folder "
            "of a release."
        )
    )
    served: bool = Field(description="Whether the server serves the cohort.")
    reason: str | None = Field(description="Why the cohort is not served. A served cohort has none.")
    unit: str | None = Field(description="What the releases of the ledger count.")
    threshold: int | None = Field(description="Threshold k at which everything in the ledger is audited.")
    cohort_size: int | None = Field(description="Published number of patients of the cohort.")
    releases: int | None = Field(description="Number of releases that the ledger holds.")


class ServedCohorts(BaseModel):
    """The cohorts that have a ledger, and the limit of a request for a table."""

    limit: int | None = Field(
        description=(
            "Largest number of cells of a cohort that one request for a table may bring in: the product of "
            "the numbers of levels of the variables that the request names, the level Missing included. A "
            "server that gives no table on demand has none."
        )
    )
    cohorts: list[ListedCohort] = Field(description="The cohorts, in the order of their names.")


class RowVariable(BaseModel):
    """One row variable of a cohort."""

    name: str = Field(description="Name of the variable.")
    levels: list[str] = Field(description="Its levels, in the order in which a release lists them.")


class CohortDescription(BaseModel):
    """One served cohort: its ledger, and its row variables with their levels."""

    cohort: str = Field(description="Name of the cohort, which is the name of its ledger folder.")
    kind: str = Field(description=f"{KINDS[0]} or {KINDS[1]}.")
    public_cohort: str = Field(description="Label of the public cohort whose format the data follow.")
    version: str | None = Field(description="Version of the release, as the data state it.")
    unit: str = Field(description="What the releases of the ledger count.")
    threshold: int = Field(description="Threshold k at which everything in the ledger is audited.")
    cohort_size: int = Field(description="Published number of patients of the cohort.")
    variables: list[RowVariable] = Field(
        description="The row variables, in the order of the columns of the table of patients."
    )


# ----------------------------------------------------------------------------- a synthetic cohort
#: The argument that names the public cohort whose format a synthetic cohort follows.
Label = Annotated[
    str,
    Field(
        description=(
            f"The public cohort whose format the cohort follows: {', '.join(releases.COHORTS[:-1])} or "
            f"{releases.COHORTS[-1]}; upper and lower case are the same."
        )
    ),
]


def summarize_synthetic_cohort(
    cohort: Label,
    n_patients: Annotated[int, Field(ge=1, description="How many patients the cohort has.")] = 200,
    seed: Annotated[
        int, Field(ge=0, description="Seed of the generator. The same seed gives the same cohort.")
    ] = 0,
    ctx: Context | None = None,
) -> SyntheticCohort:
    """Say what a synthetic cohort is made of, without a count.

    The package generates a synthetic cohort in the format of a public release from a seed. No patient in
    it is real, and nothing about it is a finding. The answer gives the name of the cohort, which reads
    synthetic_<COHORT>_<patients>_<seed>, and the clinical and genomic tables that the generator makes for
    its public cohort. An operator serves such a cohort by making a ledger of that name.

    The answer holds no number of rows and no number of patients of a table. A count of a cohort is told
    only in a release of its ledger, and a synthetic cohort is held to the same rule. No cohort is generated
    for this answer.
    """
    _declared_only(ctx, summarize_synthetic_cohort)
    label = _label(cohort)
    if label is None:
        raise ToolError(_unknown_cohort(cohort))
    public = releases.get_release(label)
    made = {"mutations", "cna", "fusions" if public.schema_generation == 1 else "sv"}
    return SyntheticCohort(
        name=f"{_PREFIX}{label}_{n_patients}_{seed}",
        cohort=label,
        version=public.version,
        n_patients=n_patients,
        seed=seed,
        clinical_tables=[table for table in CLINICAL_TABLES if table in public.clinical],
        genomic_tables=[table for table in GENOMIC_TABLES if table in made],
    )


# ----------------------------------------------------------------------------- the cohorts of a server
class RefusedError(Exception):
    """A question about a cohort that the server does not answer.

    Its text is in the words of the server and holds no count, so a tool can pass it on as it is.
    """


def _kind(name: str) -> str:
    """The kind of cohort that a name stands for."""
    return KINDS[0] if name[: len(_PREFIX)].lower() == _PREFIX else KINDS[1]


def _as_made(name: str, held: ledger.Ledger) -> bool:
    """Whether a ledger is one that ``geniekit ledger make`` makes for the name of its folder."""
    if ledger.COHORT_NAME.match(name) is None:
        return False
    try:
        known = ledger.published_size(name)
    except ValueError:
        return False
    if held.cohort != name or held.unit != _UNIT:
        return False
    return known is None or held.cohort_size == known[0]


class Cohorts:
    """The cohorts of one server: the ledgers that it finds, and the tables of patients that it has built.

    The folder of the ledgers is read anew for every question, so a ledger that an operator makes while the
    server runs is served from the next question on. A table of patients is built once and kept.
    """

    def __init__(self, settings: Settings) -> None:
        if settings.ledgers is None:
            raise ValueError("a server without a folder of ledgers serves no cohort")
        self.settings = settings
        self._built: dict[str, tuple[str, str | None, pd.DataFrame]] = {}
        self._building = threading.Lock()

    # -- the ledgers -----------------------------------------------------------
    def names(self) -> list[str]:
        """The names of the cohorts that have a ledger: the subfolders that hold the index of one."""
        found = []
        for entry in sorted(self.settings.ledgers.iterdir(), key=lambda entry: entry.name):
            if entry.is_dir() and (entry / ledger.INDEX).is_file():
                found.append(entry.name)
        return found

    def folder(self, name: str) -> Path:
        """The ledger folder of a served cohort; a :class:`RefusedError` for any other name."""
        return self.settings.ledgers / self.served(name).cohort

    def _read(self, name: str) -> tuple[ListedCohort, ledger.Ledger | None]:
        """What the server tells about one cohort of :meth:`names`, and its ledger where that can be read."""
        kind = _kind(name)
        nothing = {"unit": None, "threshold": None, "cohort_size": None, "releases": None}
        try:
            held = ledger.read(self.settings.ledgers / name, within=WAIT)
        except TimeoutError:
            return ListedCohort(cohort=name, kind=kind, served=False, reason=IN_USE, **nothing), None
        except (ValueError, OSError):
            return ListedCohort(cohort=name, kind=kind, served=False, reason=NOT_MADE, **nothing), None
        reason = None
        if not _as_made(name, held):
            reason = NOT_MADE
        elif kind == KINDS[1]:
            if self.settings.releases is None:
                reason = NO_RELEASES
            elif not (self.settings.releases / name).is_dir():
                reason = NO_FOLDER
        entry = ListedCohort(
            cohort=name,
            kind=kind,
            served=reason is None,
            reason=reason,
            unit=held.unit,
            threshold=held.k,
            cohort_size=held.cohort_size,
            releases=len(held.releases),
        )
        return entry, held

    def _listed(self, name: str) -> ListedCohort:
        """What the server tells about one cohort of :meth:`names`, and whether it serves it."""
        return self._read(name)[0]

    def _served(self, name: str) -> tuple[ListedCohort, ledger.Ledger]:
        """One cohort that the server serves, and its ledger; a :class:`RefusedError` for any other name."""
        names = self.names()
        if name not in names:
            known = f"Its cohorts are {', '.join(names)}." if names else "It has none."
            raise RefusedError(f"This server has no cohort {name!r}. {known}")
        entry, held = self._read(name)
        if held is None or not entry.served:
            raise RefusedError(f"The cohort {name} is not served. {entry.reason}")
        return entry, held

    def served(self, name: str) -> ListedCohort:
        """One cohort that the server serves; a :class:`RefusedError` in its words for any other name."""
        return self._served(name)[0]

    def held(self, name: str) -> ledger.Ledger:
        """The ledger of a served cohort as it stands; a :class:`RefusedError` for any other name.

        The ledger is read anew, under its lock, so it holds every release that was given out by then.
        """
        return self._served(name)[1]

    # -- the table of patients -------------------------------------------------
    def patients(self, name: str) -> pd.DataFrame:
        """The table of patients of a served cohort, one row per patient. It is not to be changed."""
        return self._data(self.served(name))[2]

    def _data(self, entry: ListedCohort) -> tuple[str, str | None, pd.DataFrame]:
        """The label and the version of the data of a served cohort, and its table of patients."""
        name = entry.cohort
        with self._building:
            if name in self._built:
                return self._built[name]
            made = synthetic.parse_name(name)
            if made is not None:
                data = synthetic.generate(made[0], n_patients=made[1], seed=made[2])
                table = self._table(data)
            else:
                try:
                    data = io.load_release(self.settings.releases / name)
                    table = self._table(data)
                except (OSError, ValueError, KeyError):
                    raise RefusedError(
                        f"The release of the cohort {name} cannot be read as a cohort, so it is not served."
                    ) from None
            if len(table) != entry.cohort_size:
                raise RefusedError(
                    f"The data of the cohort {name} do not have the number of patients of its ledger, so it "
                    "is not served."
                )
            self._built[name] = (data.cohort, data.version, table)
            return self._built[name]

    @staticmethod
    def _table(data: io.CohortData) -> pd.DataFrame:
        """The table of patients of a cohort, with the defaults of the package."""
        return aggregate.first_index_cancers(aggregate.analytic_table(harmonize.harmonize(data)))

    def _describe(self, name: str) -> CohortDescription:
        """What the server tells about one served cohort; a :class:`RefusedError` for any other name."""
        entry = self.served(name)
        label, version, table = self._data(entry)
        try:
            variables = [
                RowVariable(name=variable, levels=list(model.classify(table[variable])[0]))
                for variable in model.row_variables(table)
            ]
        except ValueError:
            raise RefusedError(
                f"The variables of the cohort {name} cannot be told as a release declares them, so it is "
                "not served."
            ) from None
        return CohortDescription(
            cohort=name,
            kind=entry.kind,
            public_cohort=label,
            version=version,
            unit=entry.unit,
            threshold=entry.threshold,
            cohort_size=entry.cohort_size,
            variables=variables,
        )

    # -- the tools and the resources -------------------------------------------
    def list_cohorts(self, ctx: Context | None = None) -> ServedCohorts:
        """List the cohorts that this server holds a ledger for.

        A ledger keeps every release that was given out for a cohort, and everything in it is audited
        together at one threshold. For each cohort: its name, whether it is a synthetic cohort or the folder
        of a release, whether the server serves it, the threshold of its ledger, the published number of
        patients, and how many releases the ledger holds. A cohort that is not served comes with the reason.

        The published size of a cohort is the only number about its patients here. Every other count of a
        cohort is told in a release of its ledger and nowhere else.

        With the cohorts comes the limit of a request for a table, where the server gives tables on demand:
        the largest number of cells of a cohort that one request may bring in. It is a setting of the server
        and says nothing about a cohort.
        """
        _declared_only(ctx, self.list_cohorts)
        return ServedCohorts(limit=self.settings.limit, cohorts=[self._listed(name) for name in self.names()])

    def describe_cohort(
        self,
        cohort: Annotated[str, Field(description="Name of a cohort, as list_cohorts gives it.")],
        ctx: Context | None = None,
    ) -> CohortDescription:
        """Give the row variables of one cohort and their levels, without a count.

        The row variables are the columns of the table of patients that take few values. A table of the
        cohort is asked for by these names, and a filter by these levels. The levels come in the order in
        which a release lists them, and the rows without a value form the level Missing, which comes last.

        No count is given. A count of the cohort is told only in a release of its ledger. The first question
        about a cohort builds its table of patients, which takes some seconds.
        """
        _declared_only(ctx, self.describe_cohort)
        try:
            return self._describe(cohort)
        except RefusedError as refused:
            raise ToolError(str(refused)) from None

    def cohorts(self) -> ServedCohorts:
        """The cohorts that this server holds a ledger for, and the limit of a request for a table.

        It holds what the tool list_cohorts gives. The published size of a cohort is the only number about
        its patients here.
        """
        return self.list_cohorts()

    def cohort(self, cohort: str) -> CohortDescription:
        """One cohort of the server: the threshold of its ledger, and its row variables with their levels.

        It holds what the tool describe_cohort gives, and no count.
        """
        try:
            return self._describe(cohort)
        except RefusedError as refused:
            raise ResourceNotFoundError(str(refused)) from None


# ----------------------------------------------------------------------------- registration
def register(server: MCPServer, settings: Settings) -> Cohorts | None:
    """Add what this module offers under ``settings`` to ``server``, in a fixed order.

    Every server says what a synthetic cohort is made of. The tools and the resources on the cohorts of a
    server are added only where the folder of the ledgers was set, and their :class:`Cohorts` is returned.
    """
    server.add_tool(
        summarize_synthetic_cohort,
        title="Say what a synthetic cohort is made of",
        description=_described(summarize_synthetic_cohort),
        annotations=ANNOTATIONS,
    )
    if settings.ledgers is None:
        return None
    held = Cohorts(settings)
    tools = (
        (held.list_cohorts, "List the cohorts of the server"),
        (held.describe_cohort, "Give the variables of a cohort"),
    )
    for tool, title in tools:
        server.add_tool(tool, title=title, description=_described(tool), annotations=ANNOTATIONS)
    resources = (
        (held.cohorts, COHORTS, "cohorts", "Cohorts of the server"),
        (held.cohort, COHORT, "cohort", "One cohort: its row variables and their levels"),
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

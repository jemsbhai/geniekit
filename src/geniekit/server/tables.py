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

The tools that answer with the files of a release name the table view of the server
(:mod:`geniekit.server.views`). A host that shows MCP Apps shows these files there as tables, and the view
gets nothing but the answer of the tool.

A server whose operator set a limit also gives a table on demand. A request names a cohort, one or two of its
row variables, filters on levels of further ones, and a policy. Its table is counted, the policy makes its
release with everything that the ledger holds standing, and the release enters the ledger only when the audit
of all of them, held together, passes. The answer is then that release, as its files. A request whose audit
fails or is not settled in time is refused, and so is one that would bring in more cells of the cohort than
the limit allows. A refusal names its kind and the terms of the request, and nothing that depends on the data.

The audit of a ledger and a request for a table can take a while. Their work is done in a worker thread, and
the server answers other calls meanwhile. A caller that asked for progress is told every :data:`INTERVAL`
seconds how much time has passed since its call, and nothing else: a report is tied to no step of the work,
because the steps of an audit depend on the data. A caller that gives up stops the work at the next question
that the audit puts to its solver. From there on no question is put, and the audit is left open, as the
package leaves one whose time has passed, so nothing enters the ledger for such a call. A request that puts
no further question runs to its end, and its release is then in the ledger although no one received it.

A server whose operator allows tasks answers such a call with a handle where it is still in work after a
moment, for a client that supports that (:mod:`geniekit.server.tasks`). The work is the same. A call that
may become a task is told nothing while it runs, and it is stopped through its task.
"""

from __future__ import annotations

import queue
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from functools import partial
from pathlib import Path
from typing import Annotated, Literal, TypeVar

import anyio
from anyio import from_thread, lowlevel, to_thread
from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ResourceNotFoundError, ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from ..aggregate import audit, ledger, model, release
from . import tasks, views
from .cohorts import IN_USE, NOT_MADE, WAIT, Cohorts, RefusedError
from .metadata import ANNOTATIONS, _declared_only, _described
from .settings import Settings
from .tokens import _scoped

__all__ = [
    "ENTERS",
    "INTERVAL",
    "REFUSALS",
    "RELEASE",
    "RELEASES",
    "VERDICTS",
    "WORKING",
    "AuditedRelease",
    "AuditedReleases",
    "LedgerAudit",
    "ListedRelease",
    "ListedTable",
    "RequestedTable",
    "Tables",
    "register",
]

#: The addresses of the resources. Both are templates: the name of a cohort and the number of a release fill
#: them in.
RELEASES = "geniekit://cohorts/{cohort}/releases"
RELEASE = "geniekit://cohorts/{cohort}/releases/{number}"

#: The verdicts of an audit, as the package names them.
VERDICTS = ("pass", "fail", "unsettled")

#: The kinds of refusal of a request for a table: the audit of its release with everything that the ledger
#: holds fails, that audit is not settled in time, or the request is too large for the limit of the server.
REFUSALS = ("fail", "unsettled", "too_large")

#: What the tool that asks for a table declares about itself: it enters a release in a ledger and removes
#: nothing, a second call enters a second release, and it reaches nothing outside the server.
ENTERS = ToolAnnotations(
    read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=False
)

#: Seconds between two reports of progress to a caller that asked for them. The first report comes after as
#: long, so a call that is answered sooner sends none.
INTERVAL = 1.0

#: What a report of progress says, in fixed words. Its value is the time in seconds since the call, which is
#: the number of the report times the interval, and it has no total.
WORKING = "The server is working on this call. The value is the time in seconds since the call came in."

# the number of a release in an address: written in one way, and no larger than a ledger can number
_NUMBER = re.compile(r"[1-9][0-9]{0,5}\Z")

# what the work of a call gives back
_Told = TypeVar("_Told")

#: The argument that names a cohort of the server.
Name = Annotated[str, Field(description="Name of a cohort, as list_cohorts gives it.")]

#: The arguments of a request for a table.
Rows = Annotated[
    str,
    Field(
        description=(
            "Variable that classifies the rows: a row variable of the cohort, as describe_cohort gives it."
        )
    ),
]
Columns = Annotated[
    str | None,
    Field(
        description=(
            "Variable that classifies the columns: another row variable of the cohort. Left out, the table "
            "has rows alone."
        )
    ),
]
Filters = Annotated[
    dict[str, list[str]] | None,
    Field(
        description=(
            "The part of the cohort that the table counts: each filter variable with its chosen levels. A "
            "filter variable is a row variable of the cohort that does not classify the table. Its chosen "
            "levels are at least one of its levels and not all of them, each once. Left out, the table "
            "counts the whole cohort."
        )
    ),
]
Policy = Annotated[
    Literal[ledger.POLICIES],
    Field(
        description=(
            f"Policy that makes the release. {ledger.POLICIES[0]} hides the small counts, and "
            f"{ledger.POLICIES[1]} rounds the counts and leaves the small ones out. Each then takes further "
            "counts away until the release passes its audit together with everything that the ledger "
            "holds. A request has to name its policy."
        )
    ),
]
Threshold = Annotated[
    int | None,
    Field(
        description=(
            "Threshold k of the request. It can be left out. A request that names it has to name the "
            "threshold of the ledger of the cohort, which list_cohorts gives."
        )
    ),
]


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


class RequestedTable(BaseModel):
    """What a request for a table is answered with: its release as the ledger entered it, or a refusal."""

    cohort: str = Field(description="Name of the cohort, which is the name of its ledger folder.")
    rows: str = Field(description="Variable that classifies the rows, as the request named it.")
    columns: str | None = Field(description="Variable that classifies the columns. A one-way table has none.")
    filters: dict[str, list[str]] = Field(
        description=(
            "The filters of the request: each filter variable, in the order of the names, with its chosen "
            "levels in the order in which the cohort lists them. It is empty for the whole cohort."
        )
    )
    policy: str = Field(description="Policy that the request named.")
    threshold: int = Field(description="Threshold k of the ledger, at which the request was taken.")
    verdict: str | None = Field(
        description=(
            f"Verdict of the audit of the release together with everything that the ledger held: "
            f"{VERDICTS[0]} for an answered request, {VERDICTS[1]} or {VERDICTS[2]} for a refused one. A "
            "request that is too large is not audited and has none."
        )
    )
    refusal: str | None = Field(
        description=(
            f"Kind of the refusal: {REFUSALS[0]} where the audit fails, {REFUSALS[1]} where it was not "
            f"settled in the time that the operator of the server allows, and {REFUSALS[2]} where the "
            "request would bring in more cells of the cohort than the limit that list_cohorts gives. An "
            "answered request has none."
        )
    )
    number: int | None = Field(
        description="Number under which the ledger holds the release. A refused request has none."
    )
    sha256: str | None = Field(
        description=(
            "SHA-256 that the ledger records for the release, taken as get_audited_release says. A refused "
            "request has none."
        )
    )
    files: dict[str, str] | None = Field(
        description=(
            "The text of each file of the release under its path in the release folder: release.json and "
            "tables/<name>.csv. A refused request has none."
        )
    )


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


def _no_variable(cohort: str, variable: str, known: Mapping[str, object]) -> str:
    """The words of the server for a variable that is no row variable of a cohort."""
    return f"The cohort {cohort} has no row variable {variable!r}. Its row variables are {', '.join(known)}."


def _one_variable(rows: str) -> str:
    """The words of the server for a table whose rows and columns name the same variable."""
    return f"A table has two different variables, and {rows} was given for its rows and for its columns."


def _in_table(variable: str) -> str:
    """The words of the server for a filter variable that classifies the table as well."""
    return f"The variable {variable} classifies the table, so it cannot be its filter as well."


def _no_level(cohort: str, variable: str, level: str, known: Sequence[str]) -> str:
    """The words of the server for a level that a row variable of a cohort does not have."""
    return (
        f"The variable {variable} of the cohort {cohort} has no level {level!r}. Its levels are "
        f"{', '.join(known)}."
    )


def _asked(
    cohort: str,
    levels: Mapping[str, Sequence[str]],
    rows: str,
    columns: str | None,
    filters: Mapping[str, Sequence[str]],
) -> dict[str, list[str]]:
    """Check the terms of a request against the row variables of a cohort, and give its filters.

    ``levels`` holds the row variables of the cohort, each with its levels, as the server tells them. Every
    variable of the request has to be one of them, and every chosen level a level of its variable. The
    filters come back with their variables in the order of the names and the chosen levels in the order of
    the cohort. What the cohort does not have, and a request that names no table of it, raises a
    :class:`RefusedError` in the words of the server, which are made of the terms of the request and of this
    list alone.
    """
    for variable in (rows, columns, *filters):
        if variable is not None and variable not in levels:
            raise RefusedError(_no_variable(cohort, variable, levels))
    if columns == rows:
        raise RefusedError(_one_variable(rows))
    where = {}
    for variable in sorted(filters):
        chosen, known = list(filters[variable]), levels[variable]
        if variable in (rows, columns):
            raise RefusedError(_in_table(variable))
        for level in chosen:
            if level not in known:
                raise RefusedError(_no_level(cohort, variable, level, known))
            if chosen.count(level) > 1:
                raise RefusedError(f"The filter on {variable} names its level {level} more than once.")
        if not 0 < len(chosen) < len(known):
            raise RefusedError(
                f"The filter on {variable} names {'every' if chosen else 'no'} level of the variable. A "
                "filter names at least one level of its variable and not all of them."
            )
        where[variable] = [level for level in known if level in chosen]
    return where


def _entered(folder: Path, number: int) -> dict[str, bytes]:
    """The files of a release that has entered a ledger: the bytes of each under its path in its folder.

    A release that the index of a ledger names is never written again, so its files are read without the lock
    of the ledger. An answered request then does not wait behind the next request for the same ledger.
    """
    root = folder / ledger.RELEASES / f"{number:06d}"
    found = {path.relative_to(root).as_posix(): path for path in root.rglob("*") if path.is_file()}
    return {name: found[name].read_bytes() for name in sorted(found)}


class _Solvers:
    """The threads in which a server calls the solver of the package: started when needed, and never ended.

    The solver that the package calls through SciPy keeps threads of its own for each thread that calls it,
    and it takes them down when that thread ends. On Windows, on a machine with many processors, this has
    ended in an access violation at the end of a worker thread, and in a process that stood still where
    many short threads called the solver. The work of a call runs in a worker thread, which ends sooner or
    later, so the work does not call the solver itself. It hands each question to one of the threads here
    and waits for the answer.

    A question goes to a thread that is free, and a further thread is started where none is, so a question
    never waits behind another one. No thread here ends while its process lives. They are daemon threads, so
    they keep no process from ending, and they end with it without taking anything down.
    """

    def __init__(self) -> None:
        self._asked: queue.SimpleQueue[tuple[Future, Callable[[], object]]] = queue.SimpleQueue()
        self._counting = threading.Lock()
        self._free = 0
        self._started = 0

    def ask(self, question: Callable[[], _Told]) -> _Told:
        """Have ``question`` called in one of the threads, and give back what it returns.

        The thread that asks waits until the question is answered. What the question raises is raised here.
        """
        answered: Future[_Told] = Future()
        with self._counting:
            if self._free:
                self._free -= 1
            else:
                self._started += 1
                threading.Thread(
                    target=self._answer, name=f"geniekit solver {self._started}", daemon=True
                ).start()
            self._asked.put((answered, question))
        return answered.result()

    def _answer(self) -> None:
        """Answer one question after the other, for as long as the process lives."""
        while True:
            answered, question = self._asked.get()
            try:
                found = question()
            except BaseException as raised:
                with self._counting:
                    self._free += 1
                answered.set_exception(raised)
            else:
                # the thread counts as free before the answer is out, so that whoever asks next finds it
                with self._counting:
                    self._free += 1
                answered.set_result(found)


# the threads of this process in which a server calls the solver
_SOLVERS = _Solvers()


def _solver(given_up: Callable[[], bool] | None) -> audit.Solver:
    """The solver of one call: that of the package, until the caller of the call has given up.

    From then on it puts no question to the solver of the package and answers each as one that was not
    settled in its time. An audit whose questions are answered so is left open, which is how the package
    stops one whose time has passed, and nothing is entered in a ledger for it. ``given_up`` says whether the
    caller has given up. A call from Python has no caller who could, and gives None.

    The solver of the package is looked up at every question, in the ledger module, where a ledger takes it
    for a request that has a time. It is not called in the thread that asks, which may end soon: the
    question is handed to a thread that never ends (:class:`_Solvers`), and the thread that asks waits for
    its answer.
    """

    def answer(program: audit.Program, time_limit: float | None) -> tuple[str, Sequence[float] | None]:
        if given_up is not None and given_up():
            return audit.LIMIT, None
        return _SOLVERS.ask(partial(ledger.highs, program, time_limit))

    return answer


async def _timed(ctx: Context | None, work: Callable[[Callable[[], bool]], _Told]) -> _Told:
    """Do the work of one call in a worker thread, and tell its caller meanwhile how much time has passed.

    ``work`` is not async. It is given a function that says whether the caller has given up, and what it
    returns is the answer of the call. ``ctx`` is the context of the call, and a call from Python has none.

    While the work runs, a caller that asked for progress gets a report every :data:`INTERVAL` seconds. Its
    value is the time in seconds since the call, taken as the number of the report times the interval, it
    has no total, and its message is :data:`WORKING`. So a report holds nothing that depends on the work,
    and it is tied to no step of the work, since the steps of an audit depend on the data. No report follows
    the answer. A call that the server may answer with a task gets no report at all.

    A caller gives up by canceling its call. The work is not interrupted: it learns of it where it asks, and
    is to end soon after. What it returns then reaches no one, and the call ends as a canceled one. What it
    raises is raised here as for any other call.
    """
    gone = anyio.get_cancelled_exc_class()
    started = anyio.current_time()

    def given_up() -> bool:
        try:
            from_thread.check_cancelled()
        except gone:
            return True
        return False

    async def report(to: Context) -> None:
        count = 0
        while True:
            count += 1
            await anyio.sleep_until(started + count * INTERVAL)
            await to.report_progress(count * INTERVAL, message=WORKING)

    failed: Exception | None = None
    async with anyio.create_task_group() as reports:
        if ctx is not None and not tasks.detached():
            reports.start_soon(report, ctx)
        try:
            told = await to_thread.run_sync(work, given_up)
        except Exception as error:
            # carried out of the task group, which would hand it on inside a group of exceptions
            failed = error
        reports.cancel_scope.cancel()
    if failed is not None:
        raise failed
    # what the work returned for a caller that has given up reaches no one: the call ends as a canceled one
    await lowlevel.checkpoint_if_cancelled()
    return told


# ----------------------------------------------------------------------------- the tables of a server
class Tables:
    """The tables of one server: the releases that the ledgers of its cohorts hold.

    A ledger is read anew for every question, under its lock, so a release that entered it while the server
    runs is told from the next question on. Nothing is kept between two questions. Nothing is written but the
    release of an answered request for a table, which the ledger of its cohort enters.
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

    def _audit(self, name: str, given_up: Callable[[], bool] | None = None) -> LedgerAudit:
        """The verdict on everything that the ledger of a served cohort holds, and no more of the audit.

        ``given_up`` says whether the caller has given up. From then on the audit puts no further question
        to its solver, and it is left open.
        """
        held = self.cohorts.held(name)
        if not held.releases:
            raise RefusedError(
                f"The ledger of the cohort {name} holds no release, so there is nothing to audit."
            )
        try:
            report = held.audit(
                time_limit=self.settings.time_limit, within=self.settings.within, solver=_solver(given_up)
            )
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

    def _request(
        self,
        name: str,
        rows: str,
        columns: str | None,
        filters: Mapping[str, Sequence[str]],
        policy: str,
        threshold: int | None,
        given_up: Callable[[], bool] | None = None,
    ) -> RequestedTable:
        """Put one request for a table through the ledger of a served cohort, and give what it is answered.

        A cohort that is not served, a variable or a level that it does not have, and another threshold than
        that of its ledger raise a :class:`RefusedError` before anything is counted. Of the answer of the
        ledger the release of an answered request is passed on, or the verdict of a refused one, and nothing
        else.

        ``given_up`` says whether the caller has given up. A request whose caller has given up when its
        table is counted is left open, and the ledger is not asked. After that the audit of the request puts
        no further question to its solver once the caller has given up, and it is left open as well. A
        request that puts no further question runs to its end, and its release enters the ledger.
        """
        if self.settings.limit is None:
            raise ValueError("a server without a limit gives no table on demand")
        described = self.cohorts._describe(name)
        levels = {each.name: each.levels for each in described.variables}
        where = _asked(name, levels, rows, columns, filters)
        if threshold is not None and threshold != described.threshold:
            raise RefusedError(
                f"The ledger of the cohort {name} has the threshold {described.threshold}, and the request "
                f"names {threshold}. A request names the threshold of the ledger or leaves it out."
            )
        asked = {
            "cohort": name,
            "rows": rows,
            "columns": columns,
            "filters": where,
            "policy": policy,
            "threshold": described.threshold,
        }
        nothing = {"number": None, "sha256": None, "files": None}
        try:
            truth = model.request(
                self.cohorts.patients(name),
                rows,
                columns,
                limit=self.settings.limit,
                cohort=name,
                filters=where or None,
            )
        except model.LimitError:
            return RequestedTable(**asked, verdict=None, refusal=REFUSALS[2], **nothing)
        if given_up is not None and given_up():
            return RequestedTable(**asked, verdict=VERDICTS[2], refusal=REFUSALS[1], **nothing)
        folder = self.settings.ledgers / name
        try:
            answer = ledger.add(
                folder,
                truth,
                policy,
                time_limit=self.settings.time_limit,
                within=self.settings.within,
                solver=_solver(given_up),
            )
        except (ledger.LedgerError, OSError):
            raise RefusedError(f"The cohort {name} is not served. {NOT_MADE}") from None
        if answer.number is None:
            return RequestedTable(**asked, verdict=answer.verdict, refusal=answer.verdict, **nothing)
        files = _entered(folder, answer.number)
        return RequestedTable(
            **asked,
            verdict=answer.verdict,
            refusal=None,
            number=answer.number,
            sha256=ledger.digest(files),
            files={path: data.decode("utf-8") for path, data in files.items()},
        )

    # -- the tools -------------------------------------------------------------
    def list_audited_releases(
        self,
        cohort: Name,
        limit: Annotated[int, Field(ge=1, le=500, description="Largest number of releases to list.")] = 50,
        offset: Annotated[int, Field(ge=0, description="Number of releases to pass over.")] = 0,
        ctx: Context | None = None,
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
        _declared_only(ctx, self.list_audited_releases)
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
        ctx: Context | None = None,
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

        A host that shows MCP Apps shows this answer in the table view of the server: what the log declares,
        and every table as its file prints it. The view shows nothing that these files do not hold.
        """
        _declared_only(ctx, self.get_audited_release)
        try:
            return self._one(cohort, number)
        except RefusedError as refused:
            raise ToolError(str(refused)) from None

    async def audit_cohort(self, cohort: Name, ctx: Context | None = None) -> LedgerAudit:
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

        An audit can take a while. A caller that asked for progress is told from time to time how many
        seconds have passed since its call, and nothing else. A caller that gives up stops the audit: no
        further question is put to its solver.
        """
        _declared_only(ctx, self.audit_cohort)
        try:
            return await _timed(ctx, partial(self._audit, cohort))
        except RefusedError as refused:
            raise ToolError(str(refused)) from None

    async def request_table(
        self,
        cohort: Name,
        rows: Rows,
        columns: Columns = None,
        filters: Filters = None,
        *,
        policy: Policy,
        threshold: Threshold = None,
        ctx: Context | None = None,
    ) -> RequestedTable:
        """Ask for a table of a cohort that its ledger does not hold yet, and get its release or a refusal.

        The request names one or two row variables of the cohort, and filters where the table is to count a
        part of the cohort. The table is counted, and the policy makes its release so that it passes the
        audit together with everything that the ledger of the cohort holds. When that audit passes, the
        release enters the ledger and is the answer: its files as get_audited_release gives them, with its
        number in the ledger and its SHA-256. A hidden count is printed as the marker that the log
        release.json names. A pass is a statement about a reader who holds every release of the ledger. It
        is no guarantee of privacy.

        A request is refused where the audit fails, where it is not settled in the time that the operator of
        the server allows, and where the request would bring in more cells of the cohort than the limit that
        list_cohorts gives. A refusal names its kind and repeats the terms of the request. It holds no
        count, and the ledger stays as it was.

        A cohort that is not served, a variable or a level that the cohort does not have, another threshold
        than that of its ledger, and an argument that this tool does not declare are errors in the words of
        the server, and nothing is counted for them. Every answered request enters a release, also when the
        ledger holds the same table already: look in list_audited_releases first.

        A request can take a while. A caller that asked for progress is told from time to time how many
        seconds have passed since its call, and nothing else. A caller that gives up stops the request at
        the next question that its audit puts to the solver: the request is then left open, and nothing
        enters the ledger for it. A request that puts no further question runs to its end, so its release
        can be in the ledger although no one received it: look in list_audited_releases before asking again.

        A host that shows MCP Apps shows the answer in the table view of the server: the release of an
        answered request as its tables, and of a refused request the kind of the refusal and its terms.

        Over HTTP this tool needs a token with the scope geniekit:tables, beside the scope to read. A call
        whose token lacks it is refused, and nothing is counted for it.
        """
        _scoped(self.request_table)
        _declared_only(ctx, self.request_table)
        try:
            work = partial(self._request, cohort, rows, columns, filters or {}, policy, threshold)
            return await _timed(ctx, work)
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
    :class:`~geniekit.server.cohorts.Cohorts` of a server that has a folder of ledgers. The tool that asks
    for a table is added only where the limit of a request was set. The two tools that answer with the files
    of a release name the table view, and the view is added after the resources, so that a tool names no view
    that the server does not give. The :class:`Tables` of the server is returned.
    """
    held = Tables(settings, served)
    tools = (
        (held.list_audited_releases, "List the releases of a cohort", None),
        (held.get_audited_release, "Give one release of a cohort", views.SHOWN),
        (held.audit_cohort, "Audit the releases of a cohort together", None),
    )
    for tool, title, view in tools:
        server.add_tool(tool, title=title, description=_described(tool), annotations=ANNOTATIONS, meta=view)
    if settings.limit is not None:
        server.add_tool(
            held.request_table,
            title="Ask for a table of a cohort",
            description=_described(held.request_table),
            annotations=ENTERS,
            meta=views.SHOWN,
        )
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
    views.register(server)
    return held

"""The prompts of a server, and the completion of what a user fills in.

A prompt is a request in plain words that the user of a host program picks from a list. The user fills in its
arguments, and the text that the server makes of them goes into the conversation as if the user had typed it.
Every prompt of this server asks for an answer from its tools, names them in the order in which they are to
be called, and says what the answer may hold. A count of a cohort is told only in a release of its ledger, so
the prompt for a table leads to the audited releases that the ledger holds. On a server that gives tables on
demand it leads on to the request for a table that the ledger does not hold yet, and on any other server to
nothing else.

The text of a prompt is made of fixed words and of its arguments. Each argument is checked against a list
that the server tells anyway: the variables and the tables of the data dictionary, the cohorts that it
serves, the row variables of a cohort and their levels. What is not on its list is refused in the words of
the server, so a prompt holds no text of a caller beyond a name of such a list, and it holds no count.

Completion gives these lists while a user fills in an argument of a prompt or a placeholder of an address:
the names that start with what was typed, at most :data:`MOST` in one answer. It gives names only, and each
of them is one that a tool or a resource of the server tells as well.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated

from anyio import to_thread
from mcp import MCPError
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.prompts import Prompt
from mcp.types import (
    INVALID_PARAMS,
    Completion,
    CompletionArgument,
    CompletionContext,
    PromptReference,
    ResourceTemplateReference,
)
from pydantic import Field

from .. import dictionary, releases
from ..aggregate import ledger
from .cohorts import COHORT, Cohorts, RefusedError
from .metadata import DICTIONARY_TABLE, _described, _label, lookup_variable
from .settings import Settings
from .tables import RELEASE, RELEASES, _in_table, _no_level, _no_variable, _one_variable

__all__ = ["MOST", "PROMPTS", "Prompts", "compare_variable", "register"]

#: The names of the prompts, in the order in which a server lists them. Every server offers the first one,
#: and a server that has a folder of ledgers offers all three.
PROMPTS = ("compare_variable", "explore_cohort", "ask_for_table")

#: The largest number of names in one answer of a completion, as the protocol sets it.
MOST = 100

# what a list of names is made from: the arguments that the user has filled in already
_Names = Callable[[dict[str, str]], list[str]]

#: The argument that names a cohort of the server.
Name = Annotated[str, Field(description="Name of a cohort that the server serves, as list_cohorts gives it.")]


# ----------------------------------------------------------------------------- helpers
def _refusal(words: str) -> MCPError:
    """An argument that is not taken: the error of the protocol for it, in the words of the server."""
    return MCPError(code=INVALID_PARAMS, message=words)


def _given(value: str | None) -> str | None:
    """An argument that may be left out: None where it was left out or left empty."""
    return value if value is not None and value.strip() else None


def _steps(*paragraphs: str) -> str:
    """The text of a prompt: its paragraphs, with an empty line between two of them."""
    return "\n\n".join(paragraphs)


# ----------------------------------------------------------------------------- the lists of the metadata
def _public(chosen: dict[str, str]) -> list[str]:
    """The labels of the public cohorts."""
    return list(releases.COHORTS)


def _tables_of_cohort(chosen: dict[str, str]) -> list[str]:
    """The tables of the data dictionary: those of a chosen cohort, or all of them where none is chosen."""
    label = _label(chosen["cohort"]) if "cohort" in chosen else None
    if label is None:
        return list(dictionary.TABLES)
    declared = set(dictionary.load().variables(label)["table"])
    return [table for table in dictionary.TABLES if table in declared]


def _tables_of_variable(chosen: dict[str, str]) -> list[str]:
    """The tables of the data dictionary: those that declare a chosen variable, or all of them."""
    name = chosen.get("variable", "").strip().lower()
    declaring = set(dictionary.load().lookup(name)["table"])
    return [table for table in dictionary.TABLES if not declaring or table in declaring]


def _declared(chosen: dict[str, str]) -> list[str]:
    """The variables of the data dictionary by the alphabet: those of a chosen table, or all of them."""
    frame = dictionary.load().frame
    if chosen.get("table") in dictionary.TABLES:
        frame = frame[frame["table"] == chosen["table"]]
    return sorted(frame["variable"].unique())


# ----------------------------------------------------------------------------- the prompt on the metadata
def compare_variable(
    variable: Annotated[str, Field(description="Name of a variable, as the Variable Synopses write it.")],
    table: Annotated[
        str | None,
        Field(
            description=(
                f"One table of the data dictionary: {', '.join(dictionary.TABLES[:-1])} or "
                f"{dictionary.TABLES[-1]}. Left out, every table that declares the variable is covered."
            )
        ),
    ] = None,
) -> str:
    """Ask how the cohorts declare a variable and how the package harmonizes it.

    The answer is to come from the metadata that the package ships: how each cohort declares the variable,
    where the declarations differ, and which rules of the crosswalk name it. No cohort is read for it, and it
    holds no count.
    """
    table = _given(table)
    if table is not None and table not in dictionary.TABLES:
        raise _refusal(f"Unknown table {table!r}. The tables are {', '.join(dictionary.TABLES)}.")
    try:
        name = lookup_variable(variable, table).variable
    except ToolError as refused:
        raise _refusal(str(refused)) from None
    within = f" in the table {table}" if table else ""
    chosen = f" with the table {table}" if table else ""
    return _steps(
        f"How do the AACR Project GENIE BPC cohorts declare the variable {name}{within}, and how does "
        "geniekit harmonize it?",
        "Answer from the metadata tools of this server. They read no cohort, so the answer holds no count of "
        "patients.",
        f"1. Call lookup_variable for {name}{chosen}. For each table that declares the variable, say which "
        "cohorts declare it and which do not, and where the label, the type or the permitted values differ "
        "between the cohorts.",
        f"2. Call list_crosswalk_rules{chosen} and pick the rules whose variables name {name}. Say what each "
        "of them does and what its basis is. If no rule names the variable, say that the package leaves it "
        "as it is.",
        "3. Keep to what the two tools return, and say so where they leave a question open.",
    )


# ----------------------------------------------------------------------------- the prompts of a server
class Prompts:
    """The prompts of one server, and the completion of what a user fills in.

    ``served`` is the :class:`~geniekit.server.cohorts.Cohorts` of a server that has a folder of ledgers. It
    is None for a server without one, which has the prompt on the metadata and the lists of the metadata
    alone. ``settings`` are the settings of the server: where they hold the limit of a request, the prompt
    for a table leads on to the tool that asks for one. Nothing is kept between two questions.
    """

    def __init__(self, served: Cohorts | None = None, settings: Settings | None = None) -> None:
        self.cohorts = served
        self.on_demand = settings is not None and settings.limit is not None

    # -- the cohorts of the server ---------------------------------------------
    def _served(self) -> Cohorts:
        """The cohorts of the server; a ValueError for a server without a folder of ledgers."""
        if self.cohorts is None:
            raise ValueError("a server without a folder of ledgers has no prompt on a cohort")
        return self.cohorts

    def _levels_of(self, name: str) -> dict[str, list[str]]:
        """The row variables of a served cohort, each with its levels; a :class:`RefusedError` otherwise."""
        described = self._served()._describe(name)
        return {variable.name: variable.levels for variable in described.variables}

    # -- the prompts on a cohort -----------------------------------------------
    def explore_cohort(self, cohort: Name) -> str:
        """Ask what a cohort of the server is and what its ledger holds.

        The answer is to give the row variables of the cohort with their levels, and the tables that its
        ledger holds already. Beside the published size of the cohort it holds no count: a count is told only
        in a release of the ledger.
        """
        try:
            self._served().served(cohort)
        except RefusedError as refused:
            raise _refusal(str(refused)) from None
        return _steps(
            f"What can I ask about the cohort {cohort} on this server?",
            f"1. Call describe_cohort for {cohort}. Give its row variables, each with its levels, and beside "
            "them the threshold of its ledger and its published number of patients.",
            f"2. Call list_audited_releases for {cohort}, part by part where the ledger holds more releases "
            "than one answer lists. Say which tables the ledger holds already: for each one the variables of "
            "its rows and its columns, the part of the cohort that it counts, and the number of its release.",
            "3. Apart from the published number of patients, neither answer holds a count, so give no other. "
            "This server tells a count of a cohort only in a release of its ledger, which "
            "get_audited_release gives. Do not estimate a count.",
        )

    def ask_for_table(
        self,
        cohort: Name,
        rows: Annotated[
            str,
            Field(
                description=(
                    "Variable that classifies the rows: a row variable of the cohort, as describe_cohort "
                    "gives it."
                )
            ),
        ],
        columns: Annotated[
            str | None,
            Field(
                description=(
                    "Variable that classifies the columns: another row variable of the cohort. Left out, the "
                    "table has rows alone."
                )
            ),
        ] = None,
        filter_variable: Annotated[
            str | None,
            Field(
                description=(
                    "Variable of a filter: a further row variable of the cohort. With filter_level it "
                    "restricts the table to a part of the cohort."
                )
            ),
        ] = None,
        filter_level: Annotated[
            str | None,
            Field(
                description=(
                    "Level of filter_variable. The table then counts the patients of this level alone."
                )
            ),
        ] = None,
    ) -> str:
        """Ask for a table of a cohort from the audited releases of its ledger.

        The table is named by the variable of its rows, by the variable of its columns where it has two, and
        by one filter where it counts a part of the cohort. The answer is to come from the releases that the
        ledger of the cohort holds and from nothing else: the table as its file prints it, with the number
        and the SHA-256 of its release. Where the ledger holds no such table, the answer is the plain
        statement of that. On a server that gives tables on demand the table is asked for first, and it
        enters the ledger when its audit passes.
        """
        try:
            levels = self._levels_of(cohort)
        except RefusedError as refused:
            raise _refusal(str(refused)) from None
        columns, filter_variable, filter_level = (
            _given(columns),
            _given(filter_variable),
            _given(filter_level),
        )
        for variable in (rows, columns, filter_variable):
            if variable is not None and variable not in levels:
                raise _refusal(_no_variable(cohort, variable, levels))
        if columns == rows:
            raise _refusal(_one_variable(rows))
        if (filter_variable is None) != (filter_level is None):
            raise _refusal("A filter has a variable and a level, and one of the two was left out.")
        if filter_variable is None:
            asked = "for all patients"
            counted = "the whole cohort, so that its filter (where) is empty"
        else:
            if filter_variable in (rows, columns):
                raise _refusal(_in_table(filter_variable))
            if filter_level not in levels[filter_variable]:
                raise _refusal(_no_level(cohort, filter_variable, filter_level, levels[filter_variable]))
            asked = f"for the patients whose {filter_variable} is {filter_level}"
            counted = (
                f"the part of the cohort whose filter (where) holds {filter_variable} with the one level "
                f"{filter_level} and nothing else"
            )
        if columns is None:
            table, classified, turned = rows, f"the rows {rows} and no columns", ""
        else:
            table, classified = f"{rows} by {columns}", f"the rows {rows} and the columns {columns}"
            turned = " A table that has the two variables the other way round holds the same counts."
        if not self.on_demand:
            last = (
                "4. If no release of the ledger holds the table, say so. This server gives no table that its "
                "ledger does not hold.",
            )
        else:
            terms = [f"the rows {rows}"]
            if columns is not None:
                terms.append(f"the columns {columns}")
            if filter_variable is not None:
                terms.append(f"the filter {filter_variable} with the one level {filter_level}")
            last = (
                "4. If no release of the ledger holds the table, ask for it. First ask me which policy is to "
                f"make its release, {ledger.POLICIES[0]} or {ledger.POLICIES[1]}, unless I have named one. "
                f"Then call request_table for {cohort} with {', '.join(terms)} and that policy, and leave "
                "the threshold out.",
                "5. An answered request comes with the files of its release, which has entered the ledger: "
                "give the table as in the steps 2 and 3. A refused request comes with the kind of its "
                "refusal and with no count: say that the table was refused and of which kind, and give no "
                "count for it.",
            )
        return _steps(
            f"Show me a table of the cohort {cohort}: {table}, {asked}.",
            "This server tells a count of a cohort only in a release of its ledger. Answer from the audited "
            "releases of that ledger and from nothing else.",
            f"1. Call list_audited_releases for {cohort}, part by part where the ledger holds more releases "
            f"than one answer lists. Look for a table with {classified} that counts {counted}.{turned}",
            f"2. If a release holds the table, call get_audited_release for {cohort} with the number of that "
            "release. Read the log release.json first: it says how a hidden count is marked, between which "
            "bounds it lies, and how a shown count is to be read. Then give the table as its file prints it, "
            "with the number and the SHA-256 of the release.",
            "3. Give a count only as a file of a release prints it. Leave a hidden count hidden, and do not "
            "estimate a count.",
            *last,
        )

    # -- the lists of a server -------------------------------------------------
    def _names(self, chosen: dict[str, str]) -> list[str]:
        """The cohorts that the server serves, in the order of their names."""
        return [entry.cohort for entry in self._served().list_cohorts().cohorts if entry.served]

    def _chosen_levels(self, chosen: dict[str, str]) -> dict[str, list[str]]:
        """The row variables of a chosen cohort with their levels; none where no served cohort is chosen."""
        try:
            return self._levels_of(chosen["cohort"])
        except (KeyError, RefusedError):
            return {}

    def _variables(self, *others: str) -> _Names:
        """The row variables of a chosen cohort, without those that were chosen for the ``others``."""

        def names(chosen: dict[str, str]) -> list[str]:
            taken = {chosen.get(other) for other in others}
            return [name for name in self._chosen_levels(chosen) if name not in taken]

        return names

    def _levels(self, chosen: dict[str, str]) -> list[str]:
        """The levels of a chosen filter variable of a chosen cohort, in the order of a release."""
        return list(self._chosen_levels(chosen).get(chosen.get("filter_variable", ""), []))

    def _numbers(self, chosen: dict[str, str]) -> list[str]:
        """The numbers of the releases that the ledger of a chosen cohort holds."""
        try:
            held = self._served().held(chosen["cohort"])
        except (KeyError, RefusedError):
            return []
        return [str(number) for number in range(1, len(held.releases) + 1)]

    def _arguments(self) -> dict[str, dict[str, _Names]]:
        """The prompts of the server, each with the list behind every argument."""
        known: dict[str, dict[str, _Names]] = {
            PROMPTS[0]: {"variable": _declared, "table": _tables_of_variable},
        }
        if self.cohorts is not None:
            known[PROMPTS[1]] = {"cohort": self._names}
            known[PROMPTS[2]] = {
                "cohort": self._names,
                "rows": self._variables("columns", "filter_variable"),
                "columns": self._variables("rows", "filter_variable"),
                "filter_variable": self._variables("rows", "columns"),
                "filter_level": self._levels,
            }
        return known

    def _placeholders(self) -> dict[str, dict[str, _Names]]:
        """The address templates of the server, each with the list behind every placeholder."""
        known: dict[str, dict[str, _Names]] = {
            DICTIONARY_TABLE: {"cohort": _public, "table": _tables_of_cohort},
        }
        if self.cohorts is not None:
            known[COHORT] = {"cohort": self._names}
            known[RELEASES] = {"cohort": self._names}
            known[RELEASE] = {"cohort": self._names, "number": self._numbers}
        return known

    # -- completion ------------------------------------------------------------
    def _complete(
        self,
        ref: PromptReference | ResourceTemplateReference,
        argument: CompletionArgument,
        context: CompletionContext | None,
    ) -> Completion:
        """The names for one argument that start with what was typed, the first :data:`MOST` of them."""
        chosen = dict(context.arguments or {}) if context is not None else {}
        if isinstance(ref, PromptReference):
            prompts = self._arguments()
            if ref.name not in prompts:
                raise _refusal(
                    f"This server has no prompt {ref.name!r}. Its prompts are {', '.join(prompts)}."
                )
            lists = prompts[ref.name]
        else:
            templates = self._placeholders()
            if ref.uri not in templates:
                raise _refusal(
                    f"This server has no address template {ref.uri!r}. Its address templates are "
                    f"{', '.join(templates)}."
                )
            lists = templates[ref.uri]
        names = lists[argument.name](chosen) if argument.name in lists else []
        typed = argument.value.casefold()
        found = [name for name in names if name.casefold().startswith(typed)]
        return Completion(values=found[:MOST], total=len(found), has_more=len(found) > MOST)

    async def complete(
        self,
        ref: PromptReference | ResourceTemplateReference,
        argument: CompletionArgument,
        context: CompletionContext | None,
    ) -> Completion:
        """Give the names that start with what a user has typed into an argument or a placeholder.

        ``ref`` names a prompt of the server or one of its address templates, ``argument`` the argument or
        the placeholder with what was typed so far, and ``context`` holds what the user has filled in
        already. Upper and lower case are the same for what was typed, and a name is given in its one
        spelling. The answer holds at most :data:`MOST` names, in the order in which the server tells them
        elsewhere, with the number of all names that start so. A list that depends on a cohort or on a
        variable is empty until that one is chosen, and so is the list of an argument that has none.

        A prompt or an address that the server does not have is refused in its words. The names are looked
        up in a worker thread, because the first question about a cohort builds its table of patients.
        """
        return await to_thread.run_sync(self._complete, ref, argument, context)


# ----------------------------------------------------------------------------- registration
def register(server: MCPServer, served: Cohorts | None = None, settings: Settings | None = None) -> Prompts:
    """Add the prompts and the completion to ``server``, in a fixed order.

    Every server gets the prompt on the metadata. The two prompts on a cohort are added only for a server
    that has a folder of ledgers, whose :class:`~geniekit.server.cohorts.Cohorts` is ``served``. With the
    ``settings`` of a server that gives tables on demand, the prompt for a table names the tool that asks for
    one. The one completion of the server answers for every argument of these prompts and for every
    placeholder of its addresses. The :class:`Prompts` of the server is returned.
    """
    held = Prompts(served, settings)
    offered = [(compare_variable, "Compare a variable across the cohorts")]
    if served is not None:
        offered.append((held.explore_cohort, "Get to know a cohort"))
        offered.append((held.ask_for_table, "Ask for a table of a cohort"))
    for prompt, title in offered:
        server.add_prompt(Prompt.from_function(prompt, title=title, description=_described(prompt)))
    server.completion()(held.complete)
    return held

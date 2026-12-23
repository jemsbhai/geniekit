"""The server object and how it is served.

:func:`build` makes the server for the settings of an operator, with every tool, resource and prompt that
these settings allow, and :func:`instructions` gives what such a server tells a client about itself.
:func:`run` serves it over standard input and output, where a client starts the server as a subprocess and
the two exchange one JSON-RPC message per line.
"""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator, Callable

from mcp.server import MCPServer

from .._version import __version__
from . import cohorts, metadata, prompts, tables, writes
from .settings import Settings

__all__ = ["INSTRUCTIONS", "NAME", "WITH_LEDGERS", "WITH_LIMIT", "WITH_OUT", "build", "instructions", "run"]

#: The name under which the server presents itself to a client.
NAME = "geniekit"

#: What a client is told about the server as a whole. A host program may pass it on to its model.
INSTRUCTIONS = (
    "This server belongs to the Python package geniekit for the six public AACR Project GENIE BPC cohorts "
    "(NSCLC, CRC, BrCa, PANC, Prostate, BLADDER). Four of its tools answer from the metadata that the "
    "package ships, and no cohort is read for them. list_public_releases lists the public releases. "
    "lookup_variable shows how each cohort declares a variable, and list_variable_differences lists the "
    "variables that the cohorts do not declare alike. list_crosswalk_rules lists the rules by which the "
    "package harmonizes the cohorts. The same metadata can be read as resources: geniekit://registry, "
    "geniekit://dictionary and geniekit://crosswalk. summarize_synthetic_cohort says what a synthetic "
    "cohort is made of: the package generates such a cohort from a seed, and no patient in it is real."
)

#: What a server that has a folder of ledgers tells in addition.
WITH_LEDGERS = (
    "This server holds ledgers. A ledger keeps every release that was given out for a cohort, and a count "
    "of a cohort is told only in a release of its ledger. list_cohorts lists the cohorts that have a "
    "ledger, and describe_cohort gives the variables of one cohort with their levels and no count. "
    "list_audited_releases lists the releases that the ledger of a cohort holds, get_audited_release gives "
    "one of them as its files, and audit_cohort audits all of them together and gives the verdict. The "
    "same can be read as resources: geniekit://cohorts, and geniekit://cohorts/ followed by the name of a "
    "cohort. That address followed by /releases lists the releases of the cohort, and followed by "
    "/releases/ and a number it gives one release."
)

#: What a server that gives tables on demand tells in addition.
WITH_LIMIT = (
    "This server gives a table on demand. request_table counts one table of a cohort, makes its release "
    "with the policy that the request names, and audits that release together with everything that the "
    "ledger of the cohort holds. When the audit passes, the release enters the ledger and is the answer, "
    "as its files. Otherwise the request is refused, and the answer names the kind of the refusal and no "
    "count. A request may bring in a limited number of cells of a cohort, and list_cohorts tells that "
    "limit."
)

#: What a server that has a folder for written files tells in addition.
WITH_OUT = (
    "This server writes files. write_synthetic_cohort generates a synthetic cohort and writes its tables as "
    "CSV files into a new folder, below the folder that the operator set for written files. Before it "
    "writes, the server asks the user to confirm, and it writes only after a yes. The answer of the tool "
    "names the folder and tells no count."
)


def instructions(settings: Settings | None = None) -> str:
    """What a server with these settings tells a client about itself."""
    settings = Settings() if settings is None else settings
    told = [INSTRUCTIONS]
    if settings.ledgers is not None:
        told.append(WITH_LEDGERS)
    if settings.limit is not None:
        told.append(WITH_LIMIT)
    if settings.out is not None:
        told.append(WITH_OUT)
    return " ".join(told)


def _shared(settings: Settings) -> Callable[[MCPServer], contextlib.AbstractAsyncContextManager[Settings]]:
    """What the handlers of a server share while it serves: its settings.

    The SDK calls the function that is returned when the server starts to serve, and hands what it gives to
    every call, in its context. So a function that the SDK runs for a tool finds the settings of the server
    that was called, also where one process holds two servers.
    """

    @contextlib.asynccontextmanager
    async def serving(server: MCPServer) -> AsyncIterator[Settings]:
        yield settings

    return serving


def build(settings: Settings | None = None) -> MCPServer:
    """Make the server for ``settings``, or for no setting at all.

    Every call makes a new server object. Its tools, its resources and its prompts are added in a fixed
    order, so that two servers with the same settings list the same of each in the same order. What needs
    a setting is there only where the setting was given. A tool that writes comes after the tools that read
    and after the one that asks for a table.
    """
    settings = Settings() if settings is None else settings
    server = MCPServer(
        NAME, instructions=instructions(settings), version=__version__, lifespan=_shared(settings)
    )
    metadata.register(server)
    served = cohorts.register(server, settings)
    if served is not None:
        tables.register(server, settings, served)
    writes.register(server, settings)
    prompts.register(server, served, settings)
    return server


def run(settings: Settings | None = None) -> int:
    """Serve over standard input and output until the client closes them, and return the exit code 0.

    Standard output carries the messages of the protocol and nothing else. What the server logs goes to
    standard error.
    """
    build(settings).run(transport="stdio")
    return 0

"""The server object and how it is served.

:func:`build` makes the server for the settings of an operator, with every tool that these settings
allow. :func:`run` serves it over standard input and output, where a client starts the server as a
subprocess and the two exchange one JSON-RPC message per line.
"""

from __future__ import annotations

from mcp.server import MCPServer

from .._version import __version__
from . import metadata
from .settings import Settings

__all__ = ["INSTRUCTIONS", "NAME", "build", "run"]

#: The name under which the server presents itself to a client.
NAME = "geniekit"

#: What a client is told about the server as a whole. A host program may pass it on to its model.
INSTRUCTIONS = (
    "This server belongs to the Python package geniekit for the six public AACR Project GENIE BPC cohorts "
    "(NSCLC, CRC, BrCa, PANC, Prostate, BLADDER). Its tools answer from the metadata that the package "
    "ships, and no cohort is read for them. list_public_releases lists the public releases. "
    "lookup_variable shows how each cohort declares a variable, and list_variable_differences lists the "
    "variables that the cohorts do not declare alike. list_crosswalk_rules lists the rules by which the "
    "package harmonizes the cohorts. The same metadata can be read as resources: geniekit://registry, "
    "geniekit://dictionary and geniekit://crosswalk."
)


def build(settings: Settings | None = None) -> MCPServer:
    """Make the server for ``settings``, or for no setting at all.

    Every call makes a new server object. Its tools are added in a fixed order, so that two servers with
    the same settings list the same tools in the same order.
    """
    server = MCPServer(NAME, instructions=INSTRUCTIONS, version=__version__)
    metadata.register(server)
    return server


def run(settings: Settings | None = None) -> int:
    """Serve over standard input and output until the client closes them, and return the exit code 0.

    Standard output carries the messages of the protocol and nothing else. What the server logs goes to
    standard error.
    """
    build(settings).run(transport="stdio")
    return 0

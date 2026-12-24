"""A server for the Model Context Protocol (MCP) on top of the package.

The server needs the extra ``mcp`` (``pip install geniekit[mcp]``), which brings the Python SDK of the
protocol. ``geniekit mcp`` starts it. The command line imports this package for that command alone, so
that everything else works without the SDK. A server speaks with one client on standard input and output,
or it listens for its clients over HTTP, where no request is taken without an access token.

Modules: ``settings`` (what an operator sets), ``app`` (the server object and how it is served),
``metadata`` (tools and resources on the metadata that the package ships), ``cohorts`` (the cohorts that
a server serves, and what it tells about them without a count), ``tables`` (the releases that the ledgers
of these cohorts hold, which carry every count that a server tells, and the request for a table, which
enters a release in a ledger), ``views`` (the table view, in which a host that shows MCP Apps shows a release
as its tables), ``writes`` (the files that a server writes below the folder of its operator,
each after the user has said yes), ``prompts`` (the requests in plain words that a user picks, and the
completion of what the user fills in), ``tokens`` (the check of the access token that a request over
HTTP carries, and the scope that a tool asks of that token) and ``tasks`` (a long call that is answered
with a handle which its caller polls, for a client that supports the Tasks extension of the protocol; this
part is experimental, and a server has it only where its operator allows tasks).
"""

from .app import build, run
from .settings import Settings

__all__ = ["Settings", "build", "run"]

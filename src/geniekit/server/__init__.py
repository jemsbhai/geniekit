"""A server for the Model Context Protocol (MCP) on top of the package.

The server needs the extra ``mcp`` (``pip install geniekit[mcp]``), which brings the Python SDK of the
protocol. ``geniekit mcp`` starts it. The command line imports this package for that command alone, so
that everything else works without the SDK.

Modules: ``settings`` (what an operator sets), ``app`` (the server object and how it is served) and
``metadata`` (tools and resources on the metadata that the package ships).
"""

from .app import build, run
from .settings import Settings

__all__ = ["Settings", "build", "run"]

"""The settings of a server.

Every setting is an argument of ``geniekit mcp``, given by the operator who starts the server. No setting
is read from the environment, and a server offers nothing that needs a setting which was not given.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["Settings"]


@dataclass(frozen=True, kw_only=True)
class Settings:
    """The settings of one server, fixed when it is made.

    There is no setting yet: the tools on the metadata of the package need none. Each setting comes with
    the part of the server that uses it, as a field that is given by name.
    """

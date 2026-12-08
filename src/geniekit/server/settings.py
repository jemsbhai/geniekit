"""The settings of a server.

Every setting is an argument of ``geniekit mcp``, given by the operator who starts the server. No setting
is read from the environment, and a server offers nothing that needs a setting which was not given.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

__all__ = ["Settings"]

# how a message names the folder of a setting
_FOLDERS = {"ledgers": "the folder of the ledgers", "releases": "the folder of the releases"}


@dataclass(frozen=True, kw_only=True)
class Settings:
    """The settings of one server, fixed when it is made.

    ``ledgers`` is the folder of the ledgers. It holds one subfolder for each cohort, named as the cohort and
    made with ``geniekit ledger make``. A server serves the cohorts that have a ledger there and no other,
    and without this folder it serves no cohort.

    ``releases`` is the folder that holds the release folders, each named ``<COHORT>_<version>`` as
    ``geniekit download`` names it. It is the setting of the holder of access: without it a server reads no
    release, and with it a server reads only a release that has a ledger. So it is given only together with
    ``ledgers``.

    Each of the two is the path of a folder that exists, and is held as a :class:`~pathlib.Path`. A setting
    that cannot stand raises a ValueError. Each further setting comes with the part of the server that uses
    it, as a field that is given by name.
    """

    ledgers: Path | None = None
    releases: Path | None = None

    def __post_init__(self) -> None:
        for name, words in _FOLDERS.items():
            given = getattr(self, name)
            if given is None:
                continue
            if not isinstance(given, (str, os.PathLike)):
                raise TypeError(f"{name} must be the path of a folder, not {type(given).__name__}")
            folder = Path(given)
            if not folder.is_dir():
                raise ValueError(f"{words}, {folder}, does not exist or is no folder")
            object.__setattr__(self, name, folder)
        if self.releases is not None and self.ledgers is None:
            raise ValueError(
                f"{_FOLDERS['releases']} is given without {_FOLDERS['ledgers']}, and a release that has no "
                "ledger is never read"
            )

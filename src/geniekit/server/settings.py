"""The settings of a server.

Every setting is an argument of ``geniekit mcp``, given by the operator who starts the server. No setting
is read from the environment, and a server offers nothing that needs a setting which was not given.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path
from urllib.parse import urlsplit

__all__ = ["Settings"]

# how a message names the folder of a setting
_FOLDERS = {
    "ledgers": "the folder of the ledgers",
    "releases": "the folder of the releases",
    "out": "the folder of the written files",
}

# how a message names a setting of the token check
_TOKENS = {
    "issuer": "the address of the issuer of the tokens",
    "resource": "the address of the server",
    "keys": "the key set of the issuer",
}

# how a message names the limit of a request for a table
_LIMIT = "the limit of a request for a table"

# how a message names a time of an audit
_TIMES = {
    "within": "the time in which an audit has to be settled",
    "time_limit": "the time for one question of an audit",
}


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

    ``within`` is the time in seconds in which an audit of the server has to be settled, and ``time_limit``
    the time in seconds for one question that an audit puts to its solver. An audit that is not settled when
    its time has passed is left open, and its verdict is then unsettled. Both have a value where the operator
    gives none: 60 seconds and 10 seconds.

    ``limit`` is the largest number of cells of a cohort that one request for a table may bring in. It has no
    value where the operator gives none, and a server without it gives no table on demand. A table is given
    through the ledger of its cohort, so the limit is given only together with ``ledgers``.

    ``out`` is the folder of the written files. The tools of a server write below it and nowhere else, and
    a server without it offers no tool that writes. A ledger and a release are no place for such files, so
    this folder is neither of the two folders above, lies in neither and holds neither.

    ``issuer``, ``resource`` and ``keys`` are the settings of the token check, which a server makes over
    HTTP. ``issuer`` is the address of the authorization server whose tokens the server takes, as a token
    names it. ``resource`` is the address under which clients reach the server, for which a token has to be
    issued. ``keys`` is the key set of the issuer: the path of a JSON file, or an https address from which
    the set is fetched. The three are given together, and a server without them checks no token. The two
    addresses are http or https addresses without a fragment, held as the texts that were given, since a
    token is compared with them letter for letter. The key set is held as a :class:`~pathlib.Path` where
    it is a file, and as a text where it is an address.

    Each of the three folders is the path of a folder that exists, and is held as a :class:`~pathlib.Path`.
    Each of the two times is a positive number, and is held as a float. The limit is a whole number from 1
    on, and is held as an int. A setting that cannot stand raises a ValueError. Each further setting comes
    with the part of the server that uses it, as a field that is given by name.
    """

    ledgers: Path | None = None
    releases: Path | None = None
    within: float = 60.0
    time_limit: float = 10.0
    limit: int | None = None
    out: Path | None = None
    issuer: str | None = None
    resource: str | None = None
    keys: Path | str | None = None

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
        for name, words in _TIMES.items():
            given = getattr(self, name)
            if isinstance(given, bool) or not isinstance(given, Real):
                raise TypeError(f"{name} must be a number of seconds, not {type(given).__name__}")
            try:
                seconds = float(given)
            except OverflowError:
                seconds = math.inf
            if not (math.isfinite(seconds) and seconds > 0):
                raise ValueError(f"{words}, {given}, is not a positive number of seconds")
            object.__setattr__(self, name, seconds)
        if self.limit is not None:
            if isinstance(self.limit, bool) or not isinstance(self.limit, Integral):
                raise TypeError(f"limit must be a whole number of cells, not {type(self.limit).__name__}")
            if self.limit < 1:
                raise ValueError(f"{_LIMIT}, {self.limit}, is not a whole number of cells from 1 on")
            if self.ledgers is None:
                raise ValueError(
                    f"{_LIMIT} is given without {_FOLDERS['ledgers']}, and a table is given only through a "
                    "ledger"
                )
            object.__setattr__(self, "limit", int(self.limit))
        if self.out is not None:
            for name in ("ledgers", "releases"):
                other = getattr(self, name)
                if other is not None and _overlap(self.out, other):
                    raise ValueError(
                        f"{_FOLDERS['out']}, {self.out}, is, holds or lies in {_FOLDERS[name]}, {other}, "
                        "and a tool writes into no ledger and no release"
                    )
        for name in ("issuer", "resource"):
            given = getattr(self, name)
            if given is None:
                continue
            if not isinstance(given, str):
                raise TypeError(f"{name} must be an address as a text, not {type(given).__name__}")
            if not _address(given):
                raise ValueError(f"{_TOKENS[name]}, {given}, is no http or https address without a fragment")
        if self.keys is not None:
            if not isinstance(self.keys, (str, os.PathLike)):
                raise TypeError(
                    f"keys must be the path of a file or an https address, not {type(self.keys).__name__}"
                )
            if isinstance(self.keys, str) and self.keys.lower().startswith(("http://", "https://")):
                if not (self.keys.lower().startswith("https://") and _address(self.keys)):
                    raise ValueError(
                        f"{_TOKENS['keys']}, {self.keys}, is no https address, and a key set is fetched "
                        "over https alone"
                    )
            else:
                file = Path(self.keys)
                if not file.is_file():
                    raise ValueError(f"{_TOKENS['keys']}, {file}, does not exist or is no file")
                object.__setattr__(self, "keys", file)
        missing = [words for name, words in _TOKENS.items() if getattr(self, name) is None]
        if 0 < len(missing) < len(_TOKENS):
            first, second, third = _TOKENS.values()
            raise ValueError(
                f"the token check needs {first}, {second} and {third} together, and {missing[0]} is not given"
            )


def _address(given: str) -> bool:
    """Whether a text is an http or https address with a host, without a fragment and without a blank."""
    try:
        parts = urlsplit(given)
    except ValueError:
        return False
    plain = given == given.strip() and not any(letter.isspace() for letter in given)
    return plain and parts.scheme in ("http", "https") and bool(parts.hostname) and "#" not in given


def _overlap(one: Path, other: Path) -> bool:
    """Whether two folders are the same folder, or one of them lies in the other."""
    one, other = one.resolve(), other.resolve()
    return one == other or one in other.parents or other in one.parents

"""The ledger of a cohort: the releases that were given out, held on disk and audited together.

A release that passes its audit alone can still give a small count away when a reader holds it together
with another release of the same cohort. A ledger keeps every release that was given out for a cohort, and
a new release enters it only when the audit of all of them, held together, passes.

A ledger is a folder. It holds the index, ``ledger.json``, the folder ``releases`` with one release folder
for each release, numbered from ``000001`` in the order in which they were given out, and the lock file,
``ledger.lock``. The index names the cohort, the unit that is counted, the threshold k, the published number
of patients of the cohort, and for each release its number and its SHA-256, which :func:`digest` takes over
the files of the release folder. It holds no time, so the same requests leave the same files.

:func:`make` makes the ledger of a cohort and fixes its threshold and its number of patients. Everything in
a ledger is audited at that threshold, and every audit is given that number. A ledger offers no way to
change either, and none to remove a release.

:func:`add` answers a request. It is one step under the lock of the ledger: the releases are read from disk
and compared with the index, the policy of the request makes its release with these releases standing, and
the release is written and entered in the index only when the audit of all of them passes. A request whose
audit fails or is not settled is refused. The answer then holds the verdict, and the ledger is left as it
was. :func:`admit` takes a release that was made beforehand through the same step, as it is. :func:`read`
gives a ledger as it stands, and it is under the lock as well. So is :func:`files`, which gives the files of
one release as the ledger holds them.

The lock is taken through the operating system on the lock file, so it holds between processes, and it ends
with the process that has it. It is meant for a local disk. A request can be given the time within which it
has to be answered. That time covers the wait for the lock and the work of the policy, and a request that
is not settled when it has passed is refused.

A step that is stopped between its two writes leaves a release folder that the index does not name. So a
step leaves a mark before it writes, a file that names the number of the release that it is about to write,
such as ``writing-000007``, and takes it away when the index is written. What a mark names and the index
does not was given to no one, and the next step removes it. Any other folder that the index does not name,
a release whose files are not those that the index recorded, and a release that is not there make a ledger
unusable: it may no longer hold everything that was given out, and :class:`LedgerError` is raised for it.

A release is entered when the index names it, whether or not the caller then receives it. A ledger can
therefore hold a release that no one has. It does not lack one that it gave out.

The ledgers of several cohorts lie in one folder, each in a subfolder that is named as its cohort.
:data:`COHORT_NAME` is the form of such a name, and :func:`published_size` gives the number of patients that
a name settles. The command line makes a ledger by these two, and the server holds the ledgers that it serves
to them.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import re
import shutil
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path
from typing import Any

from .. import releases, synthetic
from . import model, policies, release
from .audit import LIMIT, Program, Solver, highs
from .model import Truth
from .release import Audit, FormatError, Release

__all__ = [
    "COHORT_NAME",
    "FORMAT",
    "INDEX",
    "LOCK",
    "POLICIES",
    "RELEASES",
    "Answer",
    "Ledger",
    "LedgerError",
    "add",
    "admit",
    "digest",
    "files",
    "make",
    "published_size",
    "read",
]

FORMAT = "geniekit-ledger/1"
INDEX = "ledger.json"
LOCK = "ledger.lock"
RELEASES = "releases"
POLICIES = ("audited-suppression", "audited-rounding")

#: The name of a cohort as the name of its ledger folder: letters, digits and the characters ``_ . -``, with a
#: letter or a digit at both ends. Such a name is the name of one folder on every system.
COHORT_NAME = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?\Z")

_MARK = "writing-"
_MARKED = re.compile(r"writing-([0-9]{6})\Z")
_BESIDE = ".new"
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_FIELDS = ("format", "cohort", "unit", "k", "cohort_size", "releases")
_MOST = 999_999
# seconds between two tries for the lock, and for a file that the system says is in use; and how many tries
_PAUSE = 0.05
_TRIES = 40


class LedgerError(ValueError):
    """Raised for a folder that is not a ledger, and for a ledger that is not as its index records it."""


class _WaitError(Exception):
    """The lock of a ledger was not had before the time of the request had passed."""


# ----------------------------------------------------------------------------- what a ledger gives back
@dataclass(frozen=True)
class Ledger:
    """A ledger as it is read from its folder.

    ``k`` is the threshold of the ledger and ``cohort_size`` the published number of patients of the cohort.
    Both were fixed when the ledger was made. ``releases`` holds the releases in the order in which they were
    given out, and ``digests`` the SHA-256 of each, as the index records it.
    """

    cohort: str
    unit: str
    k: int
    cohort_size: int
    releases: tuple[Release, ...] = ()
    digests: tuple[str, ...] = ()

    def audit(self, *, within: float | None = None, **options: Any) -> Audit:
        """The audit of every release of the ledger, held together, at its threshold and with its cohort size.

        ``within`` is the time in seconds in which the audit has to be settled, and None sets no such time.
        Once it has passed, no further question is put to the solver, and the audit is left open. The other
        options are those of :func:`geniekit.aggregate.release.audit` other than ``k`` and ``cohort_size``.
        A ledger without a release has nothing to audit, and a ValueError is raised.
        """
        ends = _ends(within)
        if not self.releases:
            raise ValueError("the ledger holds no release, so there is nothing to audit")
        if ends is not None:
            options["solver"] = _bounded(options.get("solver"), ends)
        return release.audit(*self.releases, k=self.k, cohort_size=self.cohort_size, **options)


@dataclass(frozen=True)
class Answer:
    """What a ledger answers to a request.

    ``verdict`` is ``"pass"`` for a request that is answered, and ``"fail"`` or ``"unsettled"`` for one that
    is refused. An answered request has its ``release``, as it was entered in the ledger, and the ``number``
    under which the ledger holds it. A refused request has neither, and the ledger is as it was. ``audit`` is
    the audit of the release together with every release that stood in the ledger. It is None when the lock
    of the ledger was not had in time, so that nothing was audited.

    The audit names the counts that fail. Whoever passes an answer on to a reader of releases passes on the
    release of an answered request, or the verdict of a refused one, and nothing else.
    """

    verdict: str
    number: int | None = None
    release: Release | None = None
    audit: Audit | None = None

    @property
    def answered(self) -> bool:
        """Whether the request was answered with a release."""
        return self.release is not None


def digest(folder: str | os.PathLike[str] | Mapping[str, bytes]) -> str:
    """The SHA-256 of a release folder, as the index of a ledger records it.

    A text is made with one line for each file of the folder: the path of the file inside the folder, with
    ``/`` between its parts, a space, and the SHA-256 of the bytes of the file in hexadecimal digits. The
    lines are sorted, and each ends with a line feed. The SHA-256 of that text, in UTF-8, is returned.

    In place of the folder its files can be given, as :func:`files` gives them: the bytes of each file under
    its path inside the folder.
    """
    held = folder if isinstance(folder, Mapping) else _contents(Path(folder))
    lines = sorted(f"{name} {hashlib.sha256(data).hexdigest()}\n" for name, data in held.items())
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def _contents(root: Path) -> dict[str, bytes]:
    """The files below a folder: the path of each inside it, with ``/`` between its parts, and its bytes."""
    found = {path.relative_to(root).as_posix(): path for path in root.rglob("*") if path.is_file()}
    return {name: found[name].read_bytes() for name in sorted(found)}


# ----------------------------------------------------------------------------- the lock
if os.name == "nt":
    import msvcrt

    def _take(handle: Any) -> bool:
        """Lock the first byte of the lock file, or say that another has it."""
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EDEADLK):
                return False
            raise
        return True

    def _free(handle: Any) -> None:
        """Give the lock up."""
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _take(handle: Any) -> bool:
        """Lock the lock file, or say that another has it."""
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                return False
            raise
        return True

    def _free(handle: Any) -> None:
        """Give the lock up."""
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@contextlib.contextmanager
def _held(root: Path, ends: float | None) -> Iterator[None]:
    """Have the lock of a ledger from here to the end of the block, or raise when it is not had in time.

    Each call opens the lock file anew, so two steps exclude each other in one process as they do in two.
    """
    path = root / LOCK
    if not path.is_file():
        raise LedgerError(f"{root.name}: not a ledger, since it holds no file {LOCK}")
    with open(path, "r+b") as handle:
        while not _take(handle):
            if ends is not None and time.monotonic() >= ends:
                raise _WaitError
            time.sleep(_PAUSE)
        try:
            yield
        finally:
            _free(handle)


def _ends(within: float | None) -> float | None:
    """The moment at which the time of a request has passed, on the clock that never runs backward."""
    if within is None:
        return None
    if isinstance(within, bool) or not isinstance(within, Real) or not within > 0:
        raise ValueError("within must be a positive number of seconds, or None for no limit")
    return time.monotonic() + float(within)


def _bounded(solver: Solver | None, ends: float | None) -> Solver | None:
    """The solver of a request that has a time to be answered in.

    A question gets the time that is left, or the time limit of one question when that is shorter. Once the
    time of the request has passed, the solver answers that its limit is reached, so the audit is left open.
    """
    if ends is None:
        return solver
    inner = highs if solver is None else solver

    def answer(program: Program, time_limit: float | None) -> tuple[str, Sequence[float] | None]:
        left = ends - time.monotonic()
        if left <= 0:
            return LIMIT, None
        return inner(program, left if time_limit is None else min(time_limit, left))

    return answer


# ----------------------------------------------------------------------------- the files of a ledger
def _again(action: Callable[[], object]) -> None:
    """Do something to a file, and try again for a moment while the system says that the file is in use."""
    for attempt in range(_TRIES):
        try:
            action()
        except PermissionError:
            if attempt == _TRIES - 1:
                raise
            time.sleep(_PAUSE)
        else:
            return


def _gone(path: Path) -> None:
    """Remove a file, if it is there."""

    def remove() -> None:
        with contextlib.suppress(FileNotFoundError):
            os.remove(path)

    _again(remove)


def _put(path: Path, text: str) -> None:
    """Write a file beside its place and move it onto it, so that the file is the old one or the new one."""
    beside = path.with_name(path.name + _BESIDE)
    with open(beside, "w", encoding="utf-8", newline="\n") as out:
        out.write(text)
        out.flush()
        os.fsync(out.fileno())
    _again(lambda: os.replace(beside, path))


def _name(number: int) -> str:
    """The name of the folder of a release: its number in six digits."""
    return f"{number:06d}"


def _text(cohort: str, unit: str, k: int, cohort_size: int, digests: Sequence[str]) -> str:
    """The text of the index."""
    log = {
        "format": FORMAT,
        "cohort": cohort,
        "unit": unit,
        "k": k,
        "cohort_size": cohort_size,
        "releases": [{"number": number, "sha256": value} for number, value in enumerate(digests, 1)],
    }
    return json.dumps(log, indent=2, ensure_ascii=False) + "\n"


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, value in pairs:
        if name in out:
            raise LedgerError(f"{INDEX}: the field {name} appears twice")
        out[name] = value
    return out


def _index(root: Path) -> tuple[str, str, int, int, tuple[str, ...]]:
    """What the index states: the cohort, the unit, the threshold, the cohort size and the SHA-256 values."""
    path = root / INDEX
    if not path.is_file():
        raise LedgerError(f"{root.name}: not a ledger, since it holds no file {INDEX}")
    try:
        log = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_pairs)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LedgerError(f"{INDEX} cannot be read: {exc}") from exc
    if not isinstance(log, dict) or sorted(log) != sorted(_FIELDS):
        raise LedgerError(f"{INDEX}: the fields must be {', '.join(_FIELDS)}, no more and no fewer")
    if log["format"] != FORMAT:
        raise LedgerError(f"{INDEX}: the format must be {FORMAT}")
    cohort, unit, k, size, entries = (log[name] for name in _FIELDS[1:])
    if not (release._is_text(cohort) and release._is_text(unit)):
        raise LedgerError(f"{INDEX}: the cohort and the unit must be texts that are not empty")
    if not (release._is_count(k) and k >= 3 and release._is_count(size) and size >= 1):
        raise LedgerError(f"{INDEX}: k must be an integer of at least 3, and cohort_size one of at least 1")
    if not isinstance(entries, list):
        raise LedgerError(f"{INDEX}: the releases must be a list")
    digests: list[str] = []
    for number, entry in enumerate(entries, 1):
        if (
            not isinstance(entry, dict)
            or sorted(entry) != ["number", "sha256"]
            or not release._is_count(entry["number"])
            or entry["number"] != number
            or not isinstance(entry["sha256"], str)
            or _SHA256.match(entry["sha256"]) is None
        ):
            raise LedgerError(
                f"{INDEX}: the releases must be numbered from 1 in their order, each with its SHA-256"
            )
        digests.append(entry["sha256"])
    return cohort, unit, k, size, tuple(digests)


def _settle(root: Path, entered: int) -> None:
    """Remove what a stopped step left behind.

    A mark names the number of the release that a step was about to write. Where the index names that
    release, the step had written the index, and only the mark is left to remove. Where the mark names the
    next number, the release folder was given to no one, and it is removed with the mark. Any other mark
    does not fit the index, and the ledger is refused. A copy of the index that was not yet moved onto its
    place is removed as well.
    """
    for entry in sorted(root.iterdir()):
        marked = _MARKED.match(entry.name)
        if marked is None:
            continue
        number = int(marked.group(1))
        if not 1 <= number <= entered + 1:
            raise LedgerError(f"the mark {entry.name} names a release that is not the next one of the index")
        leftover = root / RELEASES / marked.group(1)
        if number == entered + 1 and leftover.is_dir():
            _again(lambda leftover=leftover: shutil.rmtree(leftover))
        _gone(entry)
    _gone(root / (INDEX + _BESIDE))


def _load(root: Path) -> Ledger:
    """A ledger as it stands, for whoever has its lock: settled, compared with its index, and read."""
    cohort, unit, k, size, digests = _index(root)
    _settle(root, len(digests))
    found = sorted(entry.name for entry in root.iterdir())
    if found != sorted((INDEX, LOCK, RELEASES)) or not (root / RELEASES).is_dir():
        raise LedgerError(
            f"a ledger folder holds the files {INDEX} and {LOCK}, the folder {RELEASES}, and nothing else, "
            f"not {found}"
        )
    names = [_name(number) for number in range(1, len(digests) + 1)]
    for entry in sorted((root / RELEASES).iterdir()):
        if entry.name not in names:
            raise LedgerError(f"{RELEASES}/{entry.name}: the index does not name it, and no step left it")
    releases: list[Release] = []
    for name, recorded in zip(names, digests, strict=True):
        folder = root / RELEASES / name
        if not folder.is_dir():
            raise LedgerError(f"release {name}: the index names it, and it is not there")
        if digest(folder) != recorded:
            raise LedgerError(f"release {name}: its files are not those that the index recorded")
        try:
            made = release.read(folder)
        except FormatError as exc:
            raise LedgerError(f"release {name} cannot be read: {exc}") from exc
        if (made.cohort, made.unit, made.k) != (cohort, unit, k):
            raise LedgerError(
                f"release {name} is not of the cohort, the unit and the threshold of the ledger"
            )
        releases.append(made)
    return Ledger(cohort, unit, k, size, tuple(releases), digests)


def _enter(root: Path, state: Ledger, made: Release) -> int:
    """Write a release into a ledger, between the mark of the step and the index, and give its number."""
    number = len(state.releases) + 1
    if number > _MOST:
        raise LedgerError(f"a ledger holds at most {_MOST} releases")
    name = _name(number)
    mark = root / (_MARK + name)
    with open(mark, "x", encoding="utf-8"):
        pass
    release.write(made, root / RELEASES / name)
    digests = (*state.digests, digest(root / RELEASES / name))
    _put(root / INDEX, _text(state.cohort, state.unit, state.k, state.cohort_size, digests))
    _gone(mark)
    return number


def _fits(state: Ledger, cohort: str, unit: str, k: int | None = None) -> None:
    """Raise a ValueError for what is of another cohort, another unit or another threshold than a ledger."""
    if (cohort, unit) != (state.cohort, state.unit):
        raise ValueError(
            f"the ledger is of the cohort {state.cohort!r} and counts the unit {state.unit!r}, and what it "
            "is given is of another cohort or unit"
        )
    if k is not None and k != state.k:
        raise ValueError(f"the ledger has the threshold k = {state.k}, and the release declares another")


# ----------------------------------------------------------------------------- the names of cohorts
def published_size(name: str) -> tuple[int, str] | None:
    """The number of patients that the name of a cohort settles, and what settles it; None for neither.

    A synthetic cohort states its number of patients in its name, and the registry of the package publishes
    the number of every public release, which is named as ``geniekit download`` names its folder,
    ``<COHORT>_<version>``. A cohort has one name: a name that is that of a public release in another case of
    its letters raises a ValueError, and so does a name that starts with ``synthetic_`` and is not the name of
    a synthetic cohort (:func:`geniekit.synthetic.parse_name`).
    """
    made = synthetic.parse_name(name)
    if made is not None:
        return made[1], "from the name of the synthetic cohort"
    for known in releases.list_releases():
        folder = f"{known.cohort}_{known.version}"
        if name == folder:
            return known.n_patients, "from the registry of the package"
        if name.lower() == folder.lower():
            raise ValueError(
                f"{name} differs from the public release {folder} only in the case of its letters; name "
                "the cohort as the registry does"
            )
    return None


# ----------------------------------------------------------------------------- making, reading, the step
def _integer(value: object, name: str, least: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer, not {type(value).__name__}")
    if value < least:
        raise ValueError(f"{name} must be at least {least}")
    return int(value)


def make(
    folder: str | os.PathLike[str], *, cohort: str, k: int, cohort_size: int, unit: str = "patient"
) -> None:
    """Make the ledger of a cohort in a folder that does not exist yet or is empty.

    ``cohort`` and ``unit`` are those that the releases of the cohort declare. ``k`` is the threshold at
    which everything in the ledger is audited, and ``cohort_size`` the published number of patients of the
    cohort, which every audit of the ledger is given. Both are fixed here.
    """
    for name, value in (("cohort", cohort), ("unit", unit)):
        if not release._is_text(value):
            raise ValueError(f"{name} must be a text that is not empty")
    k = _integer(k, "k", 3)
    cohort_size = _integer(cohort_size, "cohort_size", 1)
    root = Path(folder)
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise FileExistsError(f"{root.name}: a ledger is made in a new or empty folder")
    root.mkdir(parents=True, exist_ok=True)
    with open(root / LOCK, "xb"):
        pass
    try:
        # no one else can have the lock of a ledger that is only now made, so there is nothing to wait for
        with _held(root, time.monotonic()):
            (root / RELEASES).mkdir()
            _put(root / INDEX, _text(cohort, unit, k, cohort_size, ()))
    except _WaitError:
        raise LedgerError(f"{root.name}: the lock of the new ledger could not be taken") from None


def read(folder: str | os.PathLike[str], *, within: float | None = None) -> Ledger:
    """A ledger as it stands: what its index states, and its releases as they are on disk.

    The ledger is read under its lock, and what a stopped step left behind is removed first. ``within`` is
    the time in seconds to wait for the lock, and None waits as long as it takes; a TimeoutError is raised
    when the lock is not had in time. A folder that is not a ledger, and a ledger whose files are not what
    its index records, raise :class:`LedgerError`.
    """
    root, ends = Path(folder), _ends(within)
    try:
        with _held(root, ends):
            return _load(root)
    except _WaitError:
        raise TimeoutError(f"{root.name}: the lock of the ledger was not had within the time given") from None


def files(folder: str | os.PathLike[str], number: int, *, within: float | None = None) -> dict[str, bytes]:
    """The files of one release of a ledger, as the ledger holds them.

    ``number`` is the number under which the ledger holds the release. Each file is given by its path inside
    the release folder, with ``/`` between its parts, and by its bytes, in the order of the paths. The SHA-256
    that the index records for the release is taken over these paths and bytes, as :func:`digest` has it.

    The ledger is read under its lock as :func:`read` reads it, with ``within`` as there, so the files are
    those that the index records. A number under which the ledger holds no release raises an IndexError.
    """
    if isinstance(number, bool) or not isinstance(number, Integral):
        raise TypeError(f"number must be an integer, not {type(number).__name__}")
    root, ends = Path(folder), _ends(within)
    try:
        with _held(root, ends):
            state = _load(root)
            if not 1 <= number <= len(state.releases):
                raise IndexError(f"{root.name}: the ledger holds no release {number}")
            name = _name(int(number))
            held = _contents(root / RELEASES / name)
            if digest(held) != state.digests[number - 1]:
                raise LedgerError(f"release {name}: its files are not those that the index recorded")
            return held
    except _WaitError:
        raise TimeoutError(f"{root.name}: the lock of the ledger was not had within the time given") from None


def add(
    folder: str | os.PathLike[str],
    truth: Truth,
    policy: str,
    *,
    zeros: str = "shown",
    base: int | None = None,
    time_limit: float | None = 10.0,
    within: float | None = None,
    solver: Solver | None = None,
) -> Answer:
    """Answer a request: make the release of a truth so that it passes with the ledger, and enter it.

    ``policy`` is ``"audited-suppression"`` or ``"audited-rounding"``, and there is no default. ``zeros``,
    ``base``, ``time_limit`` and ``solver`` are the options of that policy in
    :mod:`geniekit.aggregate.policies`; the threshold and the cohort size are those of the ledger. The
    policy makes its release with every release of the ledger standing, so on an empty ledger the release is
    the one that the policy makes alone.

    The release is entered, and the request answered, only when the audit of everything held together
    passes. Otherwise the request is refused and the ledger is left as it was. ``within`` is the time in
    seconds in which the request has to be answered, the wait for the lock included, and None sets no such
    time. Once it has passed, no further question is put to the solver, the audit is left open, and the
    request is refused as unsettled.

    A truth of another cohort or unit than the ledger, and one that holds the number of all patients and
    states another number than the ledger, raise a ValueError before anything is audited.
    """
    if not isinstance(policy, str) or policy not in POLICIES:
        raise ValueError(f"the policy must be one of {POLICIES}, not {policy!r}")
    if policy != "audited-rounding" and base is not None:
        raise ValueError(f"{policy} rounds nothing, so it takes no base")
    root, ends = Path(folder), _ends(within)
    model.check(truth)
    try:
        with _held(root, ends):
            state = _load(root)
            _fits(state, truth.cohort, truth.unit)
            cohort = next(name for name, part in truth.populations.items() if part.subset_of is None)
            if truth.counts.get(cohort, state.cohort_size) != state.cohort_size:
                raise ValueError("the truth states another number of all patients than the ledger records")
            options: dict[str, Any] = {
                "cohort_size": state.cohort_size,
                "zeros": zeros,
                "standing": state.releases,
                "time_limit": time_limit,
                "solver": _bounded(solver, ends),
            }
            if policy == "audited-rounding":
                made, report = policies.audited_rounding(truth, state.k, base=base, **options)
            else:
                made, report = policies.audited_suppression(truth, state.k, **options)
            if report.passes is not True:
                return Answer(report.verdict, audit=report)
            return Answer(report.verdict, _enter(root, state, made), made, report)
    except _WaitError:
        return Answer("unsettled")


def admit(
    folder: str | os.PathLike[str],
    source: Release | str | os.PathLike[str],
    *,
    time_limit: float | None = 10.0,
    within: float | None = None,
    solver: Solver | None = None,
) -> Answer:
    """Take a release that was made beforehand into a ledger, as it is, or refuse it.

    ``source`` is a release or the folder of one. Under the lock it is audited together with the releases of
    the ledger, at the threshold of the ledger and with its cohort size, whatever policy made it. It is
    entered when that audit passes, and no count of it is changed. Otherwise the answer holds the verdict,
    and the ledger is left as it was. ``time_limit``, ``within`` and ``solver`` are as in :func:`add`.

    A release of another cohort or unit than the ledger, and one that declares another threshold, raise a
    ValueError before anything is audited.
    """
    root, ends = Path(folder), _ends(within)
    made = source if isinstance(source, Release) else release.read(source)
    release.check(made)
    try:
        with _held(root, ends):
            state = _load(root)
            _fits(state, made.cohort, made.unit, made.k)
            report = release.audit(
                *state.releases,
                made,
                k=state.k,
                cohort_size=state.cohort_size,
                time_limit=time_limit,
                solver=_bounded(solver, ends),
            )
            if report.passes is not True:
                return Answer(report.verdict, audit=report)
            return Answer(report.verdict, _enter(root, state, made), made, report)
    except _WaitError:
        return Answer("unsettled")

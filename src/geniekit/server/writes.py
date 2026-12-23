"""The files that a server writes, and the confirmation before each write.

A server writes files only where its operator set a folder for them, and only below that folder. Before a
tool writes, the server asks the user of the client, and it writes only after a yes. The question goes out
as the protocol has it since the revision 2026-07-28: the server sends no request of its own. It answers the
call with a result that asks for input, and the client calls again with the answer of its user. The SDK does
both for a parameter of a tool that is annotated ``Annotated[..., Resolve(...)]``: it runs the function that
the annotation names before the tool, and that function returns the question. To a client of an earlier
revision the SDK puts the same question in the way of that revision.

The function that asks is a function of this module, since the annotation of a tool is read in the module
and can name nothing of one server. It finds the settings of its server in the context of the call: they are
what the handlers of a server share while it serves (:func:`geniekit.server.app.build`). What is refused
whatever the user says is refused before the question: a call over HTTP whose token lacks the scope to write,
an argument that the tool does not declare, a cohort that the package does not know, and a folder that is
there already. A client that did not declare that its user can be asked gets the error of the protocol for
that, in the words of the SDK, and nothing is written.

The one tool so far writes a synthetic cohort. Its files hold one row for each record of the cohort, so they
are never returned: the answer names the folder and nothing in it. Which tables a generated cohort has
depends on its data, so the answer does not list the files either.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Annotated

from mcp.server import MCPServer
from mcp.server.mcpserver import AcceptedElicitation, Context, Elicit, ElicitationResult, Resolve
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from .. import io, releases, synthetic
from .cohorts import _PREFIX, Label
from .metadata import _declared_only, _described, _label, _unknown_cohort
from .settings import Settings
from .tokens import _scoped

__all__ = [
    "REFUSALS",
    "WRITES",
    "Confirmation",
    "Writes",
    "WrittenCohort",
    "confirm_synthetic_cohort",
    "register",
]

#: Why nothing was written although the user was asked: the user said no, or the user put the question aside
#: without an answer. The two words are those of the protocol for these answers.
REFUSALS = ("decline", "cancel")

#: What a tool that writes declares about itself: it writes files and removes none, a second call with the
#: same arguments adds nothing, since a folder that is there is never written into, and it reaches nothing
#: outside the folder of the written files.
WRITES = ToolAnnotations(
    read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False
)


# ----------------------------------------------------------------------------- what is asked and told
class Confirmation(BaseModel):
    """What the user of a client answers when the server asks before it writes."""

    confirm: bool = Field(description="Whether the server is to write these files.")


class WrittenCohort(BaseModel):
    """What a call for the files of a synthetic cohort is answered with: their folder, or why it has none."""

    name: str = Field(description="Name of the cohort, which is also the name of its folder.")
    cohort: str = Field(description="Label of the public cohort whose format it follows.")
    version: str = Field(description="Version of the public release whose format it follows.")
    n_patients: int = Field(description="Number of patients, as it was asked for.")
    seed: int = Field(description="Seed of the generator, as it was asked for.")
    written: bool = Field(description="Whether the files were written.")
    refusal: str | None = Field(
        description=(
            f"Why nothing was written: {REFUSALS[0]} where the user said no, and {REFUSALS[1]} where the "
            "user put the question aside without an answer. A cohort that was written has none."
        )
    )
    folder: str | None = Field(
        description=(
            "The folder that holds the files, on the machine of the server. A cohort that was not written "
            "has none."
        )
    )


# ----------------------------------------------------------------------------- helpers
def _terms(cohort: str, n_patients: int, seed: int) -> dict[str, object]:
    """The terms of a call for a synthetic cohort, as its answer repeats them.

    A cohort that the package does not know raises a ToolError in the words of the server.
    """
    label = _label(cohort)
    if label is None:
        raise ToolError(_unknown_cohort(cohort))
    return {
        "name": f"{_PREFIX}{label}_{n_patients}_{seed}",
        "cohort": label,
        "version": releases.get_release(label).version,
        "n_patients": n_patients,
        "seed": seed,
    }


def _question(name: str, folder: Path) -> str:
    """The question before a synthetic cohort is written: fixed words, the name of the cohort, the folder."""
    return (
        f"Write the synthetic cohort {name} to the folder {folder}? The name gives the public cohort whose "
        "format it follows, the number of its patients and the seed of the generator. The server generates "
        "the cohort and writes one CSV file for each of its tables, with one row for each record. No patient "
        "in it is real."
    )


def _there(folder: Path) -> str:
    """The words of the server for a folder that is there already."""
    return (
        f"The folder {folder} is there already. The server writes a cohort into a new folder and into no "
        "folder that is there."
    )


def _not_written(folder: Path) -> str:
    """The words of the server for files that could not be written, and for what is left of them."""
    there = os.path.lexists(folder)
    left = "What was written of it by then is still there." if there else "Nothing of it is left."
    return f"The cohort could not be written to the folder {folder}. {left}"


def _refusal(confirmed: object) -> str | None:
    """Why a write is not made, from the answer to its question; None where the user said yes.

    A yes is the question taken with the value true, and nothing else is one.
    """
    if isinstance(confirmed, AcceptedElicitation):
        said = confirmed.data
        return None if isinstance(said, Confirmation) and said.confirm is True else REFUSALS[0]
    return REFUSALS[1] if getattr(confirmed, "action", None) == REFUSALS[1] else REFUSALS[0]


def _put(data: io.CohortData, folder: Path) -> None:
    """Write the tables of a cohort into a new folder: all of them, or none.

    The folder is made here, so a folder that is there is not written into. Where a file cannot be written,
    the folder is removed with what it holds by then, all of which this call wrote. What cannot be written
    raises a ToolError in the words of the server.
    """
    try:
        folder.mkdir()
    except FileExistsError:
        raise ToolError(_there(folder)) from None
    except OSError:
        raise ToolError(_not_written(folder)) from None
    try:
        data.to_dir(folder)
    except OSError:
        shutil.rmtree(folder, ignore_errors=True)
        raise ToolError(_not_written(folder)) from None
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise


# ----------------------------------------------------------------------------- the writes of a server
class Writes:
    """What the tools of one server write: files below the folder that its operator set, and nowhere else.

    Nothing is kept between two calls.
    """

    def __init__(self, settings: Settings) -> None:
        if settings.out is None:
            raise ValueError("a server without a folder of written files writes no file")
        self.settings = settings
        #: The folder of the written files as an absolute path, which is how an answer names a folder in it.
        self.out = Path(os.path.abspath(settings.out))

    def folder(self, name: str) -> Path:
        """Where the files of the synthetic cohort ``name`` go: a folder of that name, right below ``out``."""
        return self.out / name

    def write_synthetic_cohort(
        self,
        cohort: Label,
        n_patients: Annotated[int, Field(ge=1, description="How many patients the cohort has.")] = 200,
        seed: Annotated[
            int, Field(ge=0, description="Seed of the generator. The same seed gives the same cohort.")
        ] = 0,
        *,
        confirmed: Annotated[ElicitationResult[Confirmation], Resolve(confirm_synthetic_cohort)],
    ) -> WrittenCohort:
        """Write a synthetic cohort to files on the machine of the server, after the user has said yes.

        The package generates a synthetic cohort in the format of a public release from a seed. No patient
        in it is real, and nothing about it is a finding. The cohort is named
        synthetic_<COHORT>_<patients>_<seed>, as summarize_synthetic_cohort names it. Its tables are written
        as CSV files into a new folder of that name, below the folder that the operator of the server set
        for written files. The package reads such a folder as it reads the folder of a release.

        Before anything is written, the server asks the user of the client to confirm, and its question
        names the cohort and the folder. It writes only after a yes. Where the user says no or puts the
        question aside, nothing is written, and the answer says which of the two it was. A client whose user
        cannot be asked gets an error of the protocol, and nothing is written.

        The answer names the folder and nothing in it. The files hold one row for each record, so they are
        not returned, and the answer tells no count and no list of the files: which tables a generated
        cohort has depends on its data. A folder that is there already is never written into. That, a cohort
        that the package does not know and an argument that this tool does not declare are errors in the
        words of the server, and the user is not asked for any of them.

        Over HTTP this tool needs a token with the scope geniekit:write, beside the scope to read. A call
        whose token lacks it is refused, and the user is not asked.
        """
        terms = _terms(cohort, n_patients, seed)
        refusal = _refusal(confirmed)
        if refusal is not None:
            return WrittenCohort(**terms, written=False, refusal=refusal, folder=None)
        folder = self.folder(str(terms["name"]))
        _put(synthetic.generate(str(terms["cohort"]), n_patients=n_patients, seed=seed), folder)
        return WrittenCohort(**terms, written=True, refusal=None, folder=str(folder))


def confirm_synthetic_cohort(cohort: str, n_patients: int, seed: int, ctx: Context) -> Elicit[Confirmation]:
    """Ask the user of a client whether the server is to write a synthetic cohort.

    The SDK runs this function before :meth:`Writes.write_synthetic_cohort`, with the arguments of the call
    and its context, and puts the question that it returns to the client. It runs again when the client
    calls with the answer of its user, so what it checks is checked both times, and an answer counts only
    for the question as it was put.

    Refused before the question, each with a ToolError in the words of the server: a call whose token lacks
    the scope of the tool, an argument that the tool does not declare, a cohort that the package does not
    know, and a folder that is there already.
    """
    held = Writes(ctx.request_context.lifespan_context)
    _scoped(held.write_synthetic_cohort)
    _declared_only(ctx, held.write_synthetic_cohort)
    name = str(_terms(cohort, n_patients, seed)["name"])
    folder = held.folder(name)
    if os.path.lexists(folder):
        raise ToolError(_there(folder))
    return Elicit(_question(name, folder), Confirmation)


# ----------------------------------------------------------------------------- registration
def register(server: MCPServer, settings: Settings) -> Writes | None:
    """Add the tool of this module to ``server`` where the folder of the written files was set.

    A server without that folder offers no tool that writes, and None is returned for it. Otherwise the
    :class:`Writes` of the server is returned. The question before a write finds the settings in the context
    of its call, so the server has to be one that :func:`geniekit.server.app.build` makes.
    """
    if settings.out is None:
        return None
    held = Writes(settings)
    server.add_tool(
        held.write_synthetic_cohort,
        title="Write a synthetic cohort to files",
        description=_described(held.write_synthetic_cohort),
        annotations=WRITES,
    )
    return held

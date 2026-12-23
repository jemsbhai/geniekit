"""The files that a server writes: its folder, the question before a write, and a synthetic cohort as files.

Everything is called through the client that the SDK connects to a server object in memory, and the user of
that client is a function of the test, which gives a fixed answer to every question and keeps the questions.
The subcommand is also started once as a process, and a scripted client gives the answer there as the lines
of the protocol have it. The server writes into a folder of the test. Every cohort is synthetic, and no
release of real patients is read.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from geniekit import cli, io, synthetic
from geniekit.io.cohort import CLINICAL_TABLES, GENOMIC_TABLES

from .test_server_cohorts import (
    COUNTED,
    MADE,
    answer,
    make,
    never,
    numbers,
    refusal,
    serving,
    strings,
    text_of,
)
from .test_server_core import META, SOURCE, WAIT

pytest.importorskip("mcp", reason="the server needs the SDK that the extra mcp brings")

from mcp import Client, MCPError
from mcp.server.mcpserver import AcceptedElicitation, DeclinedElicitation
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import INVALID_PARAMS, MISSING_REQUIRED_CLIENT_CAPABILITY, ElicitResult

from geniekit.server import Settings, app, build, writes

LIMIT = 2197  # cells, as the tests of a table on demand set it

TOOL = "write_synthetic_cohort"
ASKED = {"cohort": "crc", "n_patients": 60, "seed": 3}  # the synthetic cohort of the other server tests
OTHER = {"cohort": "NSCLC", "n_patients": 5, "seed": 1}

# what the user of a client answers: yes, and the three ways of not saying yes
YES = ElicitResult(action="accept", content={"confirm": True})
NO = ElicitResult(action="accept", content={"confirm": False})
DECLINED = ElicitResult(action="decline")
PUT_ASIDE = ElicitResult(action="cancel")


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@contextlib.asynccontextmanager
async def asking(reply: ElicitResult, mode: str = "auto", **settings: object):
    """A client of a server with these settings whose user answers every question alike, and the questions."""
    put = []

    async def user(context, params):
        put.append(params)
        return reply

    server = build(Settings(**settings))
    async with Client(server, raise_exceptions=True, mode=mode, elicitation_callback=user) as connected:
        yield connected, put


def question(folder: Path) -> str:
    """The question before a synthetic cohort is written to ``folder``, which has the name of the cohort."""
    return (
        f"Write the synthetic cohort {folder.name} to the folder {folder}? The name gives the public cohort "
        "whose format it follows, the number of its patients and the seed of the generator. The server "
        "generates the cohort and writes one CSV file for each of its tables, with one row for each record. "
        "No patient in it is real."
    )


def there(folder: Path) -> str:
    """The words of the server for a folder that is there already, as a client reads them."""
    return (
        f"Error executing tool {TOOL}: The folder {folder} is there already. The server writes a cohort into "
        "a new folder and into no folder that is there."
    )


def files_of(folder: Path) -> dict[str, bytes]:
    """The files of a folder, each under its name."""
    return {path.name: path.read_bytes() for path in sorted(folder.iterdir())}


def by_hand(folder: Path, cohort: str = "CRC", n_patients: int = 60, seed: int = 3) -> dict[str, bytes]:
    """The files of a synthetic cohort as the package writes them without a server."""
    return files_of(synthetic.generate(cohort, n_patients=n_patients, seed=seed).to_dir(folder))


def written(name: str, folder: Path | None, refusal: str | None = None, **terms: object) -> dict:
    """What a call for the files of the synthetic CRC cohort is answered with."""
    asked = {"cohort": "CRC", "version": "v2.0-public", "n_patients": 60, "seed": 3, **terms}
    return {
        "name": name,
        **asked,
        "written": folder is not None,
        "refusal": refusal,
        "folder": None if folder is None else str(folder),
    }


# ----------------------------------------------------------------------------- the folder
def test_the_settings_hold_the_folder_of_the_written_files(tmp_path):
    out, ledgers, held = (tmp_path / name for name in ("out", "ledgers", "releases"))
    for folder in (out, ledgers, held, ledgers / "inside", held / "inside"):
        folder.mkdir()
    (tmp_path / "file").write_text("", encoding="utf-8")
    assert Settings().out is None and Settings(ledgers=ledgers, releases=held, limit=LIMIT).out is None
    given = Settings(out=out)
    assert given.out == out and isinstance(given.out, Path)
    assert given == Settings(out=str(out)) and given != Settings()
    # a synthetic cohort is written without a ledger, so the folder stands alone or beside the others
    assert Settings(out=out, ledgers=ledgers, releases=held, limit=LIMIT).out == out
    # it is the path of a folder that exists
    for wrong in (tmp_path / "missing", tmp_path / "file"):
        with pytest.raises(ValueError, match=r"the folder of the written files, .* does not exist or is no"):
            Settings(out=wrong)
    with pytest.raises(TypeError, match="out must be the path of a folder"):
        Settings(out=7)
    # a ledger and a release are no place for written files: the folder is, holds and lies in neither
    for wrong in (ledgers, ledgers / "inside", tmp_path, out / ".." / "ledgers"):
        with pytest.raises(ValueError, match="is, holds or lies in the folder of the ledgers"):
            Settings(out=wrong, ledgers=ledgers)
    for wrong in (held, held / "inside"):
        with pytest.raises(ValueError, match="is, holds or lies in the folder of the releases"):
            Settings(out=wrong, ledgers=ledgers, releases=held)
    with pytest.raises(dataclasses.FrozenInstanceError):
        given.out = ledgers


def test_the_subcommand_takes_the_folder_of_the_written_files(tmp_path, monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(app, "run", lambda settings: seen.append(settings) or 0)
    assert cli.main(["mcp"]) == 0
    assert cli.main(["mcp", "--out", str(tmp_path)]) == 0
    assert seen == [Settings(), Settings(out=tmp_path)]
    assert capsys.readouterr() == ("", "")
    # left out, there is no folder: the argument has no default
    assert cli.build_parser().parse_args(["mcp"]).out is None
    # a folder that cannot stand ends the command before a server runs, and standard output stays empty
    for words, named in (
        (["--out", str(tmp_path / "missing")], "does not exist or is no folder"),
        (
            ["--out", str(tmp_path), "--ledgers", str(tmp_path)],
            "is, holds or lies in the folder of the ledgers",
        ),
    ):
        assert cli.main(["mcp", *words]) == 2
        captured = capsys.readouterr()
        assert captured.out == "" and captured.err.startswith("error: ") and named in captured.err
    assert len(seen) == 2
    # the argument is told with the command
    with pytest.raises(SystemExit) as stopped:
        cli.main(["mcp", "--help"])
    assert stopped.value.code == 0 and "--out" in capsys.readouterr().out


# ----------------------------------------------------------------------------- what a server offers
@pytest.mark.anyio
async def test_a_server_without_the_folder_offers_no_tool_that_writes(tmp_path):
    make(tmp_path, MADE)
    async with serving() as plain, serving(ledgers=tmp_path, limit=LIMIT) as client:
        for server in (plain, client):
            assert TOOL not in [tool.name for tool in (await server.list_tools()).tools]
            assert TOOL not in server.instructions and app.WITH_OUT not in server.instructions
            result = await server.call_tool(TOOL, ASKED)
            assert result.is_error is True and text_of(result) == f"Unknown tool: {TOOL}"
    assert writes.register(build(), Settings()) is None
    with pytest.raises(ValueError, match="writes no file"):
        writes.Writes(Settings())


@pytest.mark.anyio
async def test_a_server_with_the_folder_offers_the_tool_after_all_others(tmp_path):
    out, ledgers = tmp_path / "out", tmp_path / "ledgers"
    out.mkdir()
    make(ledgers, MADE)
    async with serving(out=out) as alone, serving(out=out, ledgers=ledgers, limit=LIMIT) as client:
        few, tools = (await alone.list_tools()).tools, (await client.list_tools()).tools
        # by hand: five tools need no setting, and eleven are there with the ledgers and the limit
        assert [tool.name for tool in few][5:6] == [TOOL] and [tool.name for tool in tools][11:12] == [TOOL]
        assert len(few) == 6 and len(tools) == 12
        assert few[5] == tools[11]
        tool = tools[11]
        assert tool.title and tool.title != tool.name
        assert all(part and "\n" not in part for part in tool.description.split("\n\n"))
        assert COUNTED.search(tool.description) is None
        # it writes files and removes none, and a second call adds nothing
        told = tool.annotations
        assert (told.read_only_hint, told.destructive_hint) == (False, False)
        assert (told.idempotent_hint, told.open_world_hint) == (True, False)
        # it takes what summarize_synthetic_cohort takes, and the answer to its question is no argument
        said = {each.name: each for each in tools}["summarize_synthetic_cohort"].input_schema
        assert list(tool.input_schema["properties"]) == ["cohort", "n_patients", "seed"]
        assert tool.input_schema["properties"] == said["properties"]
        assert tool.input_schema["required"] == said["required"] == ["cohort"]
        assert list(tool.output_schema["properties"]) == [
            "name",
            "cohort",
            "version",
            "n_patients",
            "seed",
            "written",
            "refusal",
            "folder",
        ]
        # the instructions name what the folder adds, after everything else
        assert alone.instructions == f"{app.INSTRUCTIONS} {app.WITH_OUT}"
        assert alone.instructions == app.instructions(Settings(out=out))
        assert client.instructions == (
            f"{app.INSTRUCTIONS} {app.WITH_LEDGERS} {app.WITH_LIMIT} {app.WITH_OUT}"
        )
        assert client.instructions == app.instructions(Settings(out=out, ledgers=ledgers, limit=LIMIT))
        assert TOOL in app.WITH_OUT and COUNTED.search(app.WITH_OUT) is None
        assert "asks the user to confirm" in app.WITH_OUT and "only after a yes" in app.WITH_OUT


# ----------------------------------------------------------------------------- the question and the write
@pytest.mark.anyio
async def test_a_cohort_is_written_after_a_yes_as_the_generator_makes_it(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    folder = out / MADE
    async with asking(YES, out=out) as (client, put):
        assert client.protocol_version == "2026-07-28"
        told = await answer(client, TOOL, **ASKED)
        assert told == written(MADE, folder)
        # the user was asked once, in fixed words that name the cohort and the folder
        (asked,) = put
        assert asked.message == question(folder) and COUNTED.search(asked.message) is None
        form = asked.requested_schema
        assert list(form["properties"]) == form["required"] == ["confirm"]
        assert form["properties"]["confirm"]["type"] == "boolean"
        assert form["properties"]["confirm"]["description"] == "Whether the server is to write these files."
        # the files are those that the package writes for the same cohort, and they are read as a release is
        assert files_of(folder) == by_hand(tmp_path / "by hand")
        assert [path.name for path in out.iterdir()] == [MADE]
        back = io.load_release(folder)
        assert (back.cohort, back.version) == ("CRC", "v2.0-public")
        # the answer names the folder and nothing in it: no file, no table, and no number but those asked for
        assert sorted(numbers(told)) == [3, 60]
        assert not {*strings(told)} & {*CLINICAL_TABLES, *GENOMIC_TABLES}
        assert not [text for text in strings(told) if "csv" in text or COUNTED.search(text)]
        # the defaults are those of the generator, and another cohort goes to a folder of its own
        told = await answer(client, TOOL, cohort="BLADDER")
        name = "synthetic_BLADDER_200_0"
        assert told == written(
            name, out / name, cohort="BLADDER", version="v1.0-public", n_patients=200, seed=0
        )
        assert files_of(out / name) == by_hand(tmp_path / "second", "BLADDER", 200, 0)
        assert [each.message for each in put] == [question(folder), question(out / name)]


@pytest.mark.anyio
async def test_nothing_is_written_without_a_yes(tmp_path, monkeypatch):
    monkeypatch.setattr(synthetic, "generate", never)
    for reply, refused in ((NO, "decline"), (DECLINED, "decline"), (PUT_ASIDE, "cancel")):
        async with asking(reply, out=tmp_path) as (client, put):
            assert await answer(client, TOOL, **ASKED) == written(MADE, None, refused)
            assert [each.message for each in put] == [question(tmp_path / MADE)]
        assert list(tmp_path.iterdir()) == []
    assert writes.REFUSALS == ("decline", "cancel")


@pytest.mark.anyio
async def test_a_client_whose_user_cannot_be_asked_gets_nothing_written(tmp_path, monkeypatch):
    monkeypatch.setattr(synthetic, "generate", never)
    async with serving(out=tmp_path) as client:
        with pytest.raises(MCPError) as refused:
            await client.call_tool(TOOL, ASKED)
        assert refused.value.error.code == MISSING_REQUIRED_CLIENT_CAPABILITY == -32021
        assert refused.value.error.data == {"requiredCapabilities": {"elicitation": {"form": {}}}}
    assert list(tmp_path.iterdir()) == []


@pytest.mark.anyio
async def test_a_client_of_the_earlier_revision_is_asked_as_well(tmp_path):
    async with asking(YES, mode="legacy", out=tmp_path) as (client, put):
        assert client.protocol_version < "2026-07-28"
        assert await answer(client, TOOL, **ASKED) == written(MADE, tmp_path / MADE)
        assert [each.message for each in put] == [question(tmp_path / MADE)]
    assert files_of(tmp_path / MADE) == by_hand(tmp_path / "by hand")
    async with asking(DECLINED, mode="legacy", out=tmp_path) as (client, put):
        assert await answer(client, TOOL, **OTHER) == written(
            "synthetic_NSCLC_5_1", None, "decline", cohort="NSCLC", n_patients=5, seed=1
        )
    assert sorted(path.name for path in tmp_path.iterdir()) == ["by hand", MADE]


@pytest.mark.anyio
async def test_what_is_refused_whatever_the_user_says_is_refused_before_the_question(tmp_path, monkeypatch):
    monkeypatch.setattr(synthetic, "generate", never)
    (tmp_path / "synthetic_NSCLC_5_1").write_text("a file of that name", encoding="utf-8")
    async with asking(YES, out=tmp_path) as (client, put):
        (tool,) = [tool for tool in (await client.list_tools()).tools if tool.name == TOOL]
        declared = list(tool.input_schema["properties"])
        # an argument that the tool does not declare, also under the name of what the SDK fills in
        for more in ("more", "ctx", "confirmed", "Cohort"):
            assert await refusal(client, TOOL, **ASKED, **{more: True}) == (
                f"Error executing tool {TOOL}: The tool {TOOL} takes no argument {more!r}. Its arguments are "
                f"{', '.join(declared)}."
            )
        # a cohort that the package does not know, in the words of summarize_synthetic_cohort
        words = await refusal(client, TOOL, cohort="colon")
        assert words == (await refusal(client, "summarize_synthetic_cohort", cohort="colon")).replace(
            "summarize_synthetic_cohort", TOOL
        )
        assert words.startswith(f"Error executing tool {TOOL}: Unknown cohort 'colon'. The cohorts are ")
        # a folder or a file that is there already
        assert await refusal(client, TOOL, **OTHER) == there(tmp_path / "synthetic_NSCLC_5_1")
        # what the tool declares is checked first, in the words of the SDK
        result = await client.call_tool(TOOL, {**ASKED, "n_patients": 0})
        assert result.is_error is True and f"{TOOL}Arguments" in text_of(result)
        assert put == []
    assert [path.name for path in tmp_path.iterdir()] == ["synthetic_NSCLC_5_1"]


@pytest.mark.anyio
async def test_a_folder_that_is_there_is_never_written_into(tmp_path, monkeypatch):
    folder = tmp_path / MADE
    async with asking(YES, out=tmp_path) as (client, put):
        assert await answer(client, TOOL, **ASKED) == written(MADE, folder)
        kept = files_of(folder)
        # a second call is refused, and the user is not asked again
        assert await refusal(client, TOOL, **ASKED) == there(folder)
        assert len(put) == 1 and files_of(folder) == kept == by_hand(tmp_path / "by hand")

    # a folder that comes while the user is asked: the call with the answer is refused
    async def slow(context, params):
        (tmp_path / "synthetic_NSCLC_5_1").mkdir()
        (tmp_path / "synthetic_NSCLC_5_1" / "notes.txt").write_text("not of the server", encoding="utf-8")
        return YES

    async with Client(
        build(Settings(out=tmp_path)), raise_exceptions=True, elicitation_callback=slow
    ) as client:
        assert await refusal(client, TOOL, **OTHER) == there(tmp_path / "synthetic_NSCLC_5_1")
    assert files_of(tmp_path / "synthetic_NSCLC_5_1") == {"notes.txt": b"not of the server"}

    # a folder that comes while the cohort is generated: the write itself finds it and leaves it as it is
    generate = synthetic.generate

    def generating(*given, **options):
        (tmp_path / "synthetic_NSCLC_6_1").mkdir()
        return generate(*given, **options)

    monkeypatch.setattr(synthetic, "generate", generating)
    async with asking(YES, out=tmp_path) as (client, put):
        assert await refusal(client, TOOL, **{**OTHER, "n_patients": 6}) == there(
            tmp_path / "synthetic_NSCLC_6_1"
        )
        assert len(put) == 1
    assert files_of(tmp_path / "synthetic_NSCLC_6_1") == {}


@pytest.mark.anyio
async def test_a_write_that_fails_leaves_nothing_of_its_files(tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    raised = []

    def failing(self, path, compress=False):
        (Path(path) / "patient.csv").write_text("half a file", encoding="utf-8")
        raise raised[-1]

    monkeypatch.setattr(io.CohortData, "to_dir", failing)
    async with asking(YES, out=out) as (client, put):
        # a file that cannot be written is told in the words of the server, without those of the system
        raised.append(OSError("No space left on device"))
        assert await refusal(client, TOOL, **ASKED) == (
            f"Error executing tool {TOOL}: The cohort could not be written to the folder {out / MADE}. "
            "Nothing of it is left."
        )
        assert list(out.iterdir()) == []
        # anything else that the package raises reaches a caller without its text
        raised.append(ValueError("a table of 60 patients"))
        assert await refusal(client, TOOL, **ASKED) == f"Error executing tool {TOOL}"
        assert list(out.iterdir()) == []
        # the folder of the written files is gone while the server runs
        out.rmdir()
        assert await refusal(client, TOOL, **ASKED) == (
            f"Error executing tool {TOOL}: The cohort could not be written to the folder {out / MADE}. "
            "Nothing of it is left."
        )
        assert len(put) == 3 and not out.exists()


def test_a_call_from_python_brings_the_answer_of_its_user(tmp_path, monkeypatch):
    held = writes.Writes(Settings(out=tmp_path))
    assert held.out == tmp_path and held.folder(MADE) == tmp_path / MADE
    # the answer has to be given, and nothing but a yes to the question is one
    with pytest.raises(TypeError):
        held.write_synthetic_cohort("crc", 60, 3)
    for no in (
        True,
        None,
        "accept",
        AcceptedElicitation(data=writes.Confirmation(confirm=False)),
        AcceptedElicitation(data={"confirm": True}),
        DeclinedElicitation(),
    ):
        told = held.write_synthetic_cohort("crc", 60, 3, confirmed=no)
        assert told.model_dump() == written(MADE, None, "decline")
    told = held.write_synthetic_cohort("crc", 60, 3, confirmed=SimpleNamespace(action="cancel"))
    assert told.model_dump() == written(MADE, None, "cancel")
    assert list(tmp_path.iterdir()) == []
    yes = AcceptedElicitation(data=writes.Confirmation(confirm=True))
    assert held.write_synthetic_cohort("crc", 60, 3, confirmed=yes).model_dump() == written(
        MADE, tmp_path / MADE
    )
    assert files_of(tmp_path / MADE) == by_hand(tmp_path / "by hand")
    with pytest.raises(ToolError, match="is there already"):
        held.write_synthetic_cohort("crc", 60, 3, confirmed=yes)
    with pytest.raises(ToolError, match="Unknown cohort 'colon'"):
        held.write_synthetic_cohort("colon", confirmed=yes)
    # a relative folder is told as an absolute path
    monkeypatch.chdir(tmp_path)
    told = writes.Writes(Settings(out=".")).folder(MADE)
    assert told.is_absolute() and told == Path.cwd() / MADE


# ----------------------------------------------------------------------------- a scripted client
def test_a_scripted_client_gives_the_answer_over_standard_input_and_output(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    lines: queue.Queue[bytes | None] = queue.Queue()
    yes = {"action": "accept", "content": {"confirm": True}}

    def read(stream) -> None:
        for line in stream:
            lines.put(line)
        lines.put(None)  # the process closed its output

    def line_within(seconds: float) -> bytes | None:
        with contextlib.suppress(queue.Empty):
            return lines.get(timeout=seconds)
        return b""

    def call(number: int, can: bool = True, **params: object) -> dict:
        """One call of the tool as it goes over the line, by a client whose user can be asked or cannot."""
        able = {"elicitation": {"form": {}}} if can else {}
        meta = {**META, "io.modelcontextprotocol/clientCapabilities": able}
        message = {"jsonrpc": "2.0", "id": number, "method": "tools/call"}
        message["params"] = {"name": TOOL, **params, "_meta": meta}
        process.stdin.write((json.dumps(message) + "\n").encode("utf-8"))
        process.stdin.flush()
        line = line_within(WAIT)
        assert line, f"no answer to the call {number}"
        told = json.loads(line)
        assert told["jsonrpc"] == "2.0" and told["id"] == number
        return told

    # what the process logs goes to a file of the test, whatever pytest does with standard error
    with (tmp_path / "stderr.txt").open("wb") as errors:
        process = subprocess.Popen(
            [sys.executable, "-m", "geniekit.cli", "mcp", "--out", str(out)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errors,
            env={**os.environ, "PYTHONPATH": SOURCE},
        )
        threading.Thread(target=read, args=(process.stdout,), daemon=True).start()
        try:
            # the call is answered with the question, and nothing is written for it
            first = call(1, arguments=ASKED)["result"]
            empty = list(out.iterdir())
            ((key, put),) = first["inputRequests"].items()
            # an answer without the state that came with the question does not count: the server asks again
            again = call(2, arguments=ASKED, inputResponses={key: yes})["result"]
            # a no, with the state of the first question
            no = call(
                3,
                arguments=ASKED,
                inputResponses={key: {"action": "decline"}},
                requestState=first["requestState"],
            )
            # a yes to this question is no yes to another call
            other = call(4, arguments=OTHER, inputResponses={key: yes}, requestState=again["requestState"])
            # a client whose user cannot be asked
            unable = call(5, can=False, arguments=ASKED)
            still_empty = list(out.iterdir())
            # the yes, with the state of the second question
            done = call(6, arguments=ASKED, inputResponses={key: yes}, requestState=again["requestState"])
            process.stdin.close()
            code = process.wait(timeout=WAIT)
            rest = line_within(WAIT)
        finally:
            with contextlib.suppress(OSError):
                process.stdin.close()
            if process.poll() is None:
                process.kill()
            process.wait(timeout=WAIT)
    logged = (tmp_path / "stderr.txt").read_text(encoding="utf-8", errors="replace")
    assert code == 0, logged[-400:]
    # standard output carried the six answers and nothing else
    assert rest is None
    process.stdout.close()
    for asked in (first, again):
        assert asked["resultType"] == "input_required" and "content" not in asked
        assert list(asked["inputRequests"]) == [key]
        assert isinstance(asked["requestState"], str) and asked["requestState"]
    assert put["method"] == "elicitation/create" and put["params"].get("mode", "form") == "form"
    assert put["params"]["message"] == question(out / MADE)
    assert put["params"]["requestedSchema"]["properties"]["confirm"]["type"] == "boolean"
    assert again["inputRequests"] == first["inputRequests"]
    assert empty == still_empty == []
    assert no["result"]["resultType"] == "complete" and no["result"].get("isError", False) is False
    assert no["result"]["structuredContent"] == written(MADE, None, "decline")
    assert other["error"]["code"] == INVALID_PARAMS and "result" not in other
    assert unable["error"]["code"] == MISSING_REQUIRED_CLIENT_CAPABILITY and "result" not in unable
    assert done["result"]["resultType"] == "complete" and done["result"].get("isError", False) is False
    assert done["result"]["structuredContent"] == written(MADE, out / MADE)
    assert json.loads(done["result"]["content"][0]["text"]) == done["result"]["structuredContent"]
    assert files_of(out / MADE) == by_hand(tmp_path / "by hand")
    assert [path.name for path in out.iterdir()] == [MADE]

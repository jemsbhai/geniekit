"""Tasks: a long call that a server answers with a handle, which its caller polls.

A server makes a task only where its operator allows tasks and only for a client that supports the Tasks
extension of the protocol. The client that the SDK connects to a server object in memory supports it here
through a small part of its own, which takes a handle and asks for the state of the task until it has ended;
the requests of the extension are sent through that client as well. Once a server is driven over HTTP as an
ASGI app inside the test, with tokens that are signed here, and once the command is started as a process and
spoken to on standard input and output.

Where a test needs a call that takes a while, a step of the work is held back until the test lets it go, as
in the tests of progress, and the time that a call has before it becomes a task is set to nothing or to very
long. So no test waits for a time to pass, and each wait for another thread has an end. The ledgers are made
in a folder of the test, under the names of synthetic cohorts. No release of real patients is read.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import queue
import re
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import pytest

from geniekit import cli
from geniekit.aggregate import audit, ledger

from .test_audit_ledger import files
from .test_server_cohorts import COUNTED, MADE, answer, make, numbers, refusal, serving, strings
from .test_server_core import META, SOURCE, WAIT
from .test_server_progress import ASKED, AUDITED, PLAIN, SHORT, gives_up, held_back, kept, listening, until
from .test_server_requests import LIMIT, NOTHING, terms, texts
from .test_server_tables import SERVED, by_hand, first, holding

pytest.importorskip("mcp", reason="the server needs the SDK that the extra mcp brings")
pytest.importorskip("scipy.optimize", reason="the audit solves integer programs with SciPy")

import anyio
import mcp.types as types
from cryptography.hazmat.primitives.asymmetric import ec
from mcp import Client, MCPError
from mcp.client import ClaimContext, ClientExtension, ResultClaim, advertise
from mcp.server.apps import EXTENSION_ID
from mcp.types import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    MISSING_REQUIRED_CLIENT_CAPABILITY,
)

from geniekit.server import Settings, app, build, tables, tasks, tokens

from .test_server_http import message, over_http, post
from .test_server_http import serving as driven
from .test_server_tokens import signed
from .test_server_views import FAILING

TICK = 0.02  # seconds between two questions for the state of a task

# a time as a task writes it, and a handle as a server makes it
STAMP = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z")
NAME = re.compile(r"[A-Za-z0-9_-]{43}")

# what a client is told that did not say that it supports the extension
MISSING = {"requiredCapabilities": {"extensions": {"io.modelcontextprotocol/tasks": {}}}}

# what a client says with a request over HTTP when it supports the extension
ABLE = {
    **META,
    "io.modelcontextprotocol/clientCapabilities": {"extensions": {"io.modelcontextprotocol/tasks": {}}},
}

# the words of the server for a request about a task of request_table whose token lacks its scope
NO_TABLES = (
    "A task of the tool request_table needs the scope geniekit:tables, and the token of this request does "
    "not have it."
)

# the command as a process whose calls become tasks at once: nothing else of it is changed
AT_ONCE = (
    "import sys\n"
    "from geniekit import cli\n"
    "from geniekit.server import tasks\n"
    "tasks.FIRST = 0\n"
    "sys.exit(cli.main(sys.argv[1:]))\n"
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(scope="module")
def made() -> dict:
    """The private key of the issuer under its key id, made once for the file."""
    return {"e1": ec.generate_private_key(ec.SECP256R1())}


# ----------------------------------------------------------------------------- the extension, as a client
class Named(types.RequestParams):
    """What a request about a task names: the task."""

    task_id: str


class Answering(types.RequestParams):
    """What a request sends that answers what a task asked."""

    task_id: str
    input_responses: dict[str, Any]


class Get(types.Request[Named, Literal["tasks/get"]]):
    method: Literal["tasks/get"] = "tasks/get"
    params: Named
    name_param = "taskId"


class Update(types.Request[Answering, Literal["tasks/update"]]):
    method: Literal["tasks/update"] = "tasks/update"
    params: Answering
    name_param = "taskId"


class Cancel(types.Request[Named, Literal["tasks/cancel"]]):
    method: Literal["tasks/cancel"] = "tasks/cancel"
    params: Named
    name_param = "taskId"


class Handle(types.Result):
    """What a server answers the call of a tool with where the call became a task."""

    result_type: Literal["task"] = "task"
    task_id: str
    status: str
    status_message: str
    created_at: str
    last_updated_at: str
    ttl_ms: int | None
    poll_interval_ms: int


class Told(types.Result):
    """What a server tells of a task: the same as its handle and, at its end, what the task holds."""

    task_id: str
    status: str
    status_message: str
    created_at: str
    last_updated_at: str
    ttl_ms: int | None
    poll_interval_ms: int
    result: dict[str, Any] | None = None
    error: dict[str, Any] | None = None


class Following(ClientExtension):
    """The part of a client that supports the extension: it follows a task to its end, with the handles."""

    identifier = "io.modelcontextprotocol/tasks"

    def __init__(self) -> None:
        self.handles: list[Handle] = []

    def claims(self) -> Sequence[ResultClaim[Any]]:
        return [ResultClaim(result_type="task", model=Handle, resolve=self._follow)]

    async def _follow(self, claimed: Handle, ctx: ClaimContext) -> types.CallToolResult:
        self.handles.append(claimed)
        ends = time.monotonic() + WAIT
        while True:
            told = await ctx.session.send_request(Get(params=Named(task_id=claimed.task_id)), Told)
            if told.status != "working":
                assert told.status == "completed", told.status
                return types.CallToolResult.model_validate(told.result)
            assert time.monotonic() < ends, "the task did not end in time"
            await anyio.sleep(TICK)


@contextlib.asynccontextmanager
async def following(**settings: object):
    """A client that supports the extension, of a server with these settings, and the handles that it got."""
    follows = Following()
    async with Client(build(Settings(**settings)), raise_exceptions=True, extensions=[follows]) as client:
        yield client, follows.handles


async def start(client, tool: str, arguments: dict, hear=None):
    """Call a tool and give what the server answers at once: the answer of the tool, or a handle."""
    return await client.session.call_tool(tool, arguments, progress_callback=hear, allow_claimed=True)


async def ask(client, request, model=Told):
    """Send one request of the extension, and give what it is answered."""
    return await client.session.send_request(request, model)


async def state(client, name: str) -> Told:
    """What the server tells of a task now."""
    return await ask(client, Get(params=Named(task_id=name)))


async def ended(client, name: str) -> Told:
    """Ask for the state of a task until it has ended, and give what it tells then."""
    ends = time.monotonic() + WAIT
    while True:
        told = await state(client, name)
        if told.status != "working":
            return told
        assert time.monotonic() < ends, "the task did not end in time"
        await anyio.sleep(TICK)


async def eventually(found) -> None:
    """Wait for what the work of a call does after its caller is gone, without holding the server."""
    ends = time.monotonic() + WAIT
    while not found():
        assert time.monotonic() < ends, "what the test waits for did not happen in time"
        await anyio.sleep(TICK)


def beside_the_lock(folder: Path) -> dict[str, bytes | None]:
    """Everything in a ledger folder but its lock file: the bytes of each file, and None for a folder.

    For a look at a ledger while a call works on it. That call holds the lock of the ledger, and on Windows
    no one else reads the lock file while it is held.
    """
    return {
        path.relative_to(folder).as_posix(): path.read_bytes() if path.is_file() else None
        for path in sorted(folder.rglob("*"))
        if path != folder / ledger.LOCK
    }


def about(name: str) -> tuple:
    """The three requests of the extension about one task."""
    return (
        Get(params=Named(task_id=name)),
        Update(params=Answering(task_id=name, input_responses={})),
        Cancel(params=Named(task_id=name)),
    )


def bare(told) -> dict:
    """What an answer holds beside the name of the server that the SDK stamps on it."""
    return told.model_dump(by_alias=True, exclude_none=True, exclude={"meta"})


async def lists(client) -> list:
    """Everything that a server lists: its tools, its resources, its address templates and its prompts."""
    tools = (await client.list_tools()).tools
    resources = (await client.list_resources()).resources
    templates = (await client.list_resource_templates()).resource_templates
    prompts = (await client.list_prompts()).prompts
    return [each.model_dump(mode="json") for each in [*tools, *resources, *templates, *prompts]]


# ----------------------------------------------------------------------------- the setting
def test_the_most_tasks_is_a_setting_that_needs_the_ledgers(tmp_path, monkeypatch, capsys):
    assert Settings().tasks is None and Settings(ledgers=tmp_path, limit=LIMIT).tasks is None
    held = Settings(ledgers=tmp_path, tasks=3)
    assert held.tasks == 3 and type(held.tasks) is int
    for wrong in (True, 2.0, "2"):
        with pytest.raises(TypeError, match="tasks must be a whole number of tasks, not"):
            Settings(ledgers=tmp_path, tasks=wrong)
    for wrong in (0, -1):
        with pytest.raises(ValueError, match=f"{wrong}, is not a whole number of tasks from 1 on"):
            Settings(ledgers=tmp_path, tasks=wrong)
    # only a call that reads a ledger can become a task
    with pytest.raises(ValueError, match="is given without the folder of the ledgers"):
        Settings(tasks=2)
    # the command takes it as --tasks, with no default
    seen = []
    monkeypatch.setattr(app, "run", lambda given: seen.append(given) or 0)
    assert cli.main(["mcp", "--ledgers", str(tmp_path), "--tasks", "3"]) == 0
    assert cli.main(["mcp", "--ledgers", str(tmp_path)]) == 0
    assert [given.tasks for given in seen] == [3, None]
    # a number that cannot stand ends the command before anything is served
    capsys.readouterr()
    assert cli.main(["mcp", "--tasks", "2"]) == 2
    assert cli.main(["mcp", "--ledgers", str(tmp_path), "--tasks", "0"]) == 2
    assert capsys.readouterr().err.count("error: the most tasks that the server holds at one time") == 2
    assert len(seen) == 2
    # the help of the command says what the argument is, and that this part is experimental
    with pytest.raises(SystemExit):
        cli.main(["mcp", "--help"])
    told = " ".join(capsys.readouterr().out.split())
    assert "--tasks NUMBER" in told and "this part is experimental, it has no default" in told


# ----------------------------------------------------------------------------- what a server offers
@pytest.mark.anyio
async def test_a_server_offers_tasks_only_where_its_operator_allows_them(tmp_path, monkeypatch):
    assert tasks.IDENTIFIER == "io.modelcontextprotocol/tasks" and set(tasks.REVISIONS) == {"2026-07-28"}
    assert tasks.TOOLS == ("audit_cohort", "request_table")
    assert tasks.METHODS == ("tasks/get", "tasks/update", "tasks/cancel")
    assert tasks.STATES == ("working", "input_required", "completed", "cancelled", "failed")
    assert (tasks.FIRST, tasks.POLL, tasks.KEPT) == (1.0, 1.0, 600.0)
    # a task of this server never waits for an answer of its caller, so it has words for the four other states
    assert set(tasks.SAID) == set(tasks.STATES) - {"input_required"}
    holding(tmp_path, first(), by_hand())
    plain = Settings(ledgers=tmp_path, limit=LIMIT)
    given = Settings(ledgers=tmp_path, limit=LIMIT, tasks=2)
    # what is not set is not offered: no part of the extension, nothing declared, nothing said
    assert tasks.extensions(Settings()) == [] == tasks.extensions(plain)
    with pytest.raises(ValueError, match="a server whose operator allows no task makes none"):
        tasks.Tasks(plain)
    assert app.WITH_TASKS not in app.instructions(plain)
    monkeypatch.setattr(tasks, "FIRST", 0)
    listed = []
    async with following(ledgers=tmp_path, limit=LIMIT) as (client, handles):
        assert client.server_capabilities.extensions == {EXTENSION_ID: {}}
        assert client.instructions == app.instructions(plain)
        # a client that supports the extension is answered inside its request, and the methods are not there
        assert await answer(client, "audit_cohort", cohort=SERVED) == AUDITED and handles == []
        for request in about("anything"):
            with pytest.raises(MCPError) as refused:
                await ask(client, request)
            assert refused.value.error.code == METHOD_NOT_FOUND
        listed.append(await lists(client))
    # with the setting, a server holds its tasks in a part that the SDK takes when the server object is made
    (held,) = tasks.extensions(given)
    assert isinstance(held, tasks.Tasks) and held.identifier == tasks.IDENTIFIER
    assert (held.most, held.ttl) == (2, 660.0) and held.settings() == {}
    # that part holds no tool and no resource, so it moves no place in the lists of a server
    assert list(held.tools()) == [] and list(held.resources()) == []
    assert [each.method for each in held.methods()] == list(tasks.METHODS)
    assert all(each.protocol_versions == tasks.REVISIONS for each in held.methods())
    assert tasks.extensions(given)[0] is not held
    async with following(ledgers=tmp_path, limit=LIMIT, tasks=2) as (client, _):
        assert client.server_capabilities.extensions == {EXTENSION_ID: {}, tasks.IDENTIFIER: {}}
        # the server says what a task is, that this part is experimental, and which tools it is for
        assert client.instructions == app.instructions(given) == f"{app.instructions(plain)} {app.WITH_TASKS}"
        listed.append(await lists(client))
    assert "experimental" in app.WITH_TASKS and "Tasks extension" in app.WITH_TASKS
    assert all(tool in app.WITH_TASKS for tool in tasks.TOOLS)
    assert listed[0] == listed[1] and len(listed[0]) > 20


# ----------------------------------------------------------------------------- a call that becomes a task
@pytest.mark.anyio
async def test_a_call_that_is_still_in_work_after_a_moment_is_answered_with_a_task(tmp_path, monkeypatch):
    # the same request inside its request, in a ledger that the test keeps
    make(tmp_path / "plain", MADE)
    async with serving(ledgers=tmp_path / "plain", limit=LIMIT) as client:
        plain = await client.call_tool("request_table", ASKED)
    folder = make(tmp_path / "ledgers", MADE)
    empty = beside_the_lock(folder)
    monkeypatch.setattr(tasks, "FIRST", SHORT)
    monkeypatch.setattr(tables, "INTERVAL", SHORT)
    go = threading.Event()
    put, reached, in_time = held_back(monkeypatch, go)
    reports, _, hear = listening()
    async with following(ledgers=tmp_path / "ledgers", limit=LIMIT, tasks=2) as (client, _):
        handle = await start(client, "request_table", ASKED, hear)
        # the call is answered while it is in work: with a handle, and with no answer of the tool
        assert isinstance(handle, Handle) and not go.is_set()
        assert (handle.status, handle.status_message) == ("working", "The server is working on this call.")
        assert handle.status_message == tasks.SAID["working"]
        # the handle cannot be guessed, and the times are those of the clock in UTC
        assert NAME.fullmatch(handle.task_id)
        assert STAMP.fullmatch(handle.created_at) and handle.last_updated_at == handle.created_at
        # the task lives for the time in which an audit has to be settled and ten minutes, and it is to be
        # asked for once a second
        assert (handle.ttl_ms, handle.poll_interval_ms) == (660_000, 1000)
        # the work goes on after the request that brought it has ended: its first question reaches the
        # solver, and the task says that it is in work and no more
        await until(reached)
        working = await state(client, handle.task_id)
        assert {**bare(working), "resultType": "task"} == bare(handle)
        # nothing is entered yet. The work holds the lock of the ledger here, so this look leaves the lock
        # file out
        assert beside_the_lock(folder) == empty
        go.set()
        done = await ended(client, handle.task_id)
        assert in_time == [True] and len(put) > 1
        assert (done.status, done.status_message) == ("completed", tasks.SAID["completed"])
        assert done.created_at == handle.created_at and STAMP.fullmatch(done.last_updated_at)
        assert done.last_updated_at > handle.created_at and done.error is None
        assert (done.task_id, done.ttl_ms, done.poll_interval_ms) == (handle.task_id, 660_000, 1000)
        # at its end the task holds what the tool answers inside a request, and the release is in the ledger
        result = types.CallToolResult.model_validate(done.result)
        assert result.is_error is False and result.structured_content == plain.structured_content
        assert result.content == plain.content
        assert texts(folder, 1) == plain.structured_content["files"]
        # asked again, the task tells the same
        assert bare(await state(client, handle.task_id)) == bare(done)
        # a call that may become a task reports no progress, although its caller asked for it
        await anyio.sleep(3 * SHORT)
        assert reports == []


@pytest.mark.anyio
async def test_a_call_that_is_answered_sooner_is_answered_inside_its_request(tmp_path, monkeypatch):
    make(tmp_path, MADE)
    holding(tmp_path, first(), by_hand())
    monkeypatch.setattr(tasks, "FIRST", WAIT)
    monkeypatch.setattr(tables, "INTERVAL", SHORT)
    go = threading.Event()
    put, reached, in_time = held_back(monkeypatch, go)
    reports, _, hear = listening()
    told = {}
    async with following(ledgers=tmp_path, limit=LIMIT, tasks=2) as (client, handles):

        async def call() -> None:
            told["table"] = await start(client, "request_table", ASKED, hear)

        async with anyio.create_task_group() as group:
            group.start_soon(call)
            await until(reached)
            # the call waits inside its request while its first question is with the solver, and it is told
            # nothing meanwhile: a call that may become a task reports no progress
            await anyio.sleep(3 * SHORT)
            assert told == {} and reports == []
            go.set()
        assert in_time == [True] and len(put) > 1
        assert isinstance(told["table"], types.CallToolResult)
        assert (told["table"].structured_content["verdict"], told["table"].structured_content["number"]) == (
            "pass",
            1,
        )
        assert await answer(client, "audit_cohort", cohort=SERVED) == AUDITED
        # a mistake in the arguments is told at once, in the words of the tool
        wrong = await refusal(client, "request_table", **{**ASKED, "rows": "nothing"})
        assert wrong.startswith(f"Error executing tool request_table: The cohort {MADE} has no row variable")
        assert await refusal(client, "audit_cohort", cohort=SERVED, nothing=1) == (
            "Error executing tool audit_cohort: The tool audit_cohort takes no argument 'nothing'. Its "
            "arguments are cohort."
        )
        # no call became a task
        assert handles == []


@pytest.mark.anyio
async def test_the_audit_of_a_cohort_becomes_a_task_and_the_client_of_the_sdk_follows_it(
    tmp_path, monkeypatch
):
    folder = holding(tmp_path, first(), by_hand())
    before = files(folder)
    monkeypatch.setattr(tasks, "FIRST", 0)
    async with following(ledgers=tmp_path, tasks=2, within=30) as (client, handles):
        # the client follows the task to its end, and what the call gives is the answer of the tool
        assert await answer(client, "audit_cohort", cohort=SERVED) == AUDITED
        (handle,) = handles
        # the time to live follows the time in which an audit of this server has to be settled
        assert (handle.status, handle.ttl_ms) == ("working", 630_000)
        done = await state(client, handle.task_id)
        assert done.status == "completed" and done.result["structuredContent"] == AUDITED
        assert json.loads(done.result["content"][0]["text"]) == AUDITED and done.result["isError"] is False
        # a tool whose work does not take long is answered inside its request, whatever the client supports
        assert (await answer(client, "list_cohorts"))["cohorts"] and len(handles) == 1
    # nothing is written
    assert files(folder) == before


@pytest.mark.anyio
async def test_a_refusal_and_an_error_of_a_tool_are_the_answer_of_a_completed_task(tmp_path, monkeypatch):
    folder = make(tmp_path, MADE)
    empty = files(folder)
    monkeypatch.setattr(tasks, "FIRST", 0)
    async with following(ledgers=tmp_path, limit=LIMIT, tasks=3) as (client, _):
        refused = await start(client, "request_table", FAILING)
        wrong = await start(client, "request_table", {**ASKED, "rows": "nothing"})
        assert all(isinstance(each, Handle) and each.status == "working" for each in (refused, wrong))
        assert refused.task_id != wrong.task_id
        # a refused request is an answer of the tool: the task has ended, and it did not fail
        told = await ended(client, refused.task_id)
        assert (told.status, told.error, told.result["isError"]) == ("completed", None, False)
        assert told.result["structuredContent"] == {
            **terms("sex", "audited-rounding", "stage_dx", institution=["DFCI"]),
            "verdict": "fail",
            "refusal": "fail",
            **NOTHING,
        }
        # so is what a tool refuses in its own words: a task fails only for an error of the protocol
        told = await ended(client, wrong.task_id)
        assert (told.status, told.error, told.result["isError"]) == ("completed", None, True)
        assert "structuredContent" not in told.result
        assert told.result["content"][0]["text"].startswith(
            f"Error executing tool request_table: The cohort {MADE} has no row variable 'nothing'."
        )
        # a call that the tool refuses before any work has ended before the server looks: it is answered
        # inside its request, also where a call has no moment before it becomes a task
        at_once = await start(client, "audit_cohort", {"cohort": MADE, "nothing": 1})
        assert isinstance(at_once, types.CallToolResult) and at_once.is_error is True
        assert at_once.content[0].text == (
            "Error executing tool audit_cohort: The tool audit_cohort takes no argument 'nothing'. Its "
            "arguments are cohort."
        )
    assert files(folder) == empty


# ----------------------------------------------------------------------------- a task that is stopped
@pytest.mark.anyio
async def test_a_task_that_is_stopped_puts_no_further_question_and_enters_nothing(tmp_path, monkeypatch):
    folder = make(tmp_path, MADE)
    empty = files(folder)
    monkeypatch.setattr(tasks, "FIRST", 0)
    go = threading.Event()
    put, reached, in_time = held_back(monkeypatch, go)
    given_back = kept(monkeypatch, "_request")
    async with following(ledgers=tmp_path, limit=LIMIT, tasks=2) as (client, _):
        handle = await start(client, "request_table", ASKED)
        await until(reached)
        # the caller asks the server to stop the work while the first question of the audit is with the solver
        stop = Cancel(params=Named(task_id=handle.task_id))
        assert bare(await ask(client, stop, types.Result)) == {}
        # the work goes on once the clock of the server has passed the time at which the task was made, so
        # that the time of its end is a later one whatever the step of that clock is
        await eventually(lambda: tasks._now() > handle.created_at)
        go.set()
        told = await ended(client, handle.task_id)
        # that question was answered, and no further one reached the solver of the package
        assert in_time == [True] and len(put) == 1
        assert (told.status, told.status_message) == ("cancelled", tasks.SAID["cancelled"])
        assert told.result is None and told.error is None and told.last_updated_at > handle.created_at
        # the request was left open, which the task does not tell, and the ledger is as it was
        (left,) = given_back
        assert (left.verdict, left.refusal, left.number) == ("unsettled", "unsettled", None)
        assert files(folder) == empty
        # a task that has ended is stopped no more, and the request to do so is acknowledged all the same
        assert bare(await ask(client, stop, types.Result)) == {}
        assert bare(await state(client, handle.task_id)) == bare(told)
        # the server answers the next call: the same request is answered, and its audit puts its questions
        again = await answer(client, "request_table", **ASKED)
        assert (again["verdict"], again["number"]) == ("pass", 1) and len(put) > 2


@pytest.mark.anyio
async def test_a_request_that_is_stopped_late_enters_its_release_and_its_task_says_where_to_look(
    tmp_path, monkeypatch
):
    folder = make(tmp_path, MADE)
    inside, go = threading.Event(), threading.Event()
    add = ledger.add

    def late(*given, **options):
        inside.set()
        assert go.wait(WAIT)
        return add(*given, **options)

    monkeypatch.setattr(ledger, "add", late)
    monkeypatch.setattr(tasks, "FIRST", 0)
    async with following(ledgers=tmp_path, limit=LIMIT, tasks=2) as (client, _):
        # the audit of this request puts no question, so nothing stops it once the ledger has it
        handle = await start(client, "request_table", PLAIN)
        await until(inside)
        await ask(client, Cancel(params=Named(task_id=handle.task_id)), types.Result)
        go.set()
        told = await ended(client, handle.task_id)
        # the task ended as a stopped one, with no answer, and its release is in the ledger all the same
        assert (told.status, told.result, told.error) == ("cancelled", None, None)
        assert "look in list_audited_releases before asking again" in told.status_message
        listed = await answer(client, "list_audited_releases", cohort=MADE)
        assert [each["number"] for each in listed["releases"]] == [1]
    assert len(ledger.read(folder).releases) == 1


@pytest.mark.anyio
async def test_a_caller_that_gives_up_before_it_is_told_of_a_task_stops_the_work(tmp_path, monkeypatch):
    folder = make(tmp_path, MADE)
    empty = files(folder)
    monkeypatch.setattr(tasks, "FIRST", WAIT)
    go = threading.Event()
    put, reached, in_time = held_back(monkeypatch, go)
    given_back = kept(monkeypatch, "_request")
    async with following(ledgers=tmp_path, limit=LIMIT, tasks=1) as (client, handles):
        # the caller gives up while its call is still inside its request, as a caller without the extension
        assert await gives_up(client, "request_table", ASKED, reached, go) is True
        await eventually(lambda: given_back)
        (left,) = given_back
        assert (left.verdict, left.refusal, left.number) == ("unsettled", "unsettled", None)
        assert in_time == [True] and len(put) == 1
        assert handles == [] and files(folder) == empty
        # that call holds no place among the tasks: this server holds one at most, and the next call is it
        monkeypatch.setattr(tasks, "FIRST", 0)
        told = await answer(client, "request_table", **ASKED)
        assert (told["verdict"], told["number"]) == ("pass", 1) and len(handles) == 1


# ----------------------------------------------------------------------------- how many, and for how long
@pytest.mark.anyio
async def test_a_server_holds_no_more_tasks_than_its_operator_allows_and_forgets_an_ended_one(
    tmp_path, monkeypatch
):
    make(tmp_path, MADE)
    holding(tmp_path, first(), by_hand())
    monkeypatch.setattr(tasks, "FIRST", 0)
    monkeypatch.setattr(tables, "INTERVAL", SHORT)
    go, second = threading.Event(), threading.Event()
    reports, enough, hear = listening()
    put: list[float | None] = []
    reached = threading.Event()
    highs = audit.highs

    def solver(program, time_limit):
        put.append(time_limit)
        if len(put) == 1:  # the first question of the call that becomes the task
            reached.set()
            assert go.wait(WAIT)
        elif len(put) == 2:  # the first question of the call that is answered inside its request
            second.set()
            assert enough.wait(WAIT)
        return highs(program, time_limit)

    monkeypatch.setattr(ledger, "highs", solver)
    async with following(ledgers=tmp_path, limit=LIMIT, tasks=1) as (client, _):
        held = await start(client, "request_table", ASKED)
        assert isinstance(held, Handle)
        await until(reached)
        # the server holds its one task, so the next long call is answered inside its request, as before: its
        # caller hears the time that has passed
        inside = await start(client, "audit_cohort", {"cohort": SERVED}, hear)
        assert isinstance(inside, types.CallToolResult) and inside.structured_content == AUDITED
        assert second.is_set() and len(reports) >= 3
        assert {message for _, _, message, _ in reports} == {tables.WORKING}
        go.set()
        assert (await ended(client, held.task_id)).status == "completed"
        # a task that has ended holds its place until it is forgotten
        assert isinstance(await start(client, "audit_cohort", {"cohort": SERVED}), types.CallToolResult)
        assert (await state(client, held.task_id)).status == "completed"
    # with a time to live of nothing, a task is forgotten as soon as it has ended, and not before
    monkeypatch.setattr(tasks, "KEPT", -60.0)
    monkeypatch.setattr(ledger, "highs", highs)
    again = threading.Event()
    _, asked, _ = held_back(monkeypatch, again)
    async with following(ledgers=tmp_path, limit=LIMIT, tasks=1) as (client, _):
        one = await start(client, "audit_cohort", {"cohort": SERVED})
        assert isinstance(one, Handle) and one.ttl_ms == 0
        await until(asked)
        # a task in work is never forgotten: it is told, and it holds the one place
        assert (await state(client, one.task_id)).status == "working"
        assert isinstance(await start(client, "audit_cohort", {"cohort": SERVED}), types.CallToolResult)
        assert (await state(client, one.task_id)).status == "working"
        again.set()
        # once it has ended, the next call takes its place, although no one asked for the task again
        with anyio.fail_after(WAIT):
            while not isinstance(two := await start(client, "audit_cohort", {"cohort": SERVED}), Handle):
                await anyio.sleep(TICK)
        assert two.task_id != one.task_id
        # a task that the server no longer holds is told as one that it never held
        for request in about(one.task_id) + about("no such task"):
            with pytest.raises(MCPError) as refused:
                await ask(client, request, types.Result)
            assert (refused.value.error.code, refused.value.error.message) == (INVALID_PARAMS, tasks.UNKNOWN)
            assert refused.value.error.data is None
        # and a caller that asks for a task finds it until it has ended and its time has passed
        with pytest.raises(MCPError) as lost:
            with anyio.fail_after(WAIT):
                while True:
                    assert (await state(client, two.task_id)).status == "working"
                    await anyio.sleep(TICK)
        assert (lost.value.error.code, lost.value.error.message) == (INVALID_PARAMS, tasks.UNKNOWN)


@pytest.mark.anyio
async def test_a_task_asks_nothing_so_an_answer_to_it_is_acknowledged_and_passed_over(tmp_path, monkeypatch):
    holding(tmp_path, first(), by_hand())
    monkeypatch.setattr(tasks, "FIRST", 0)
    go = threading.Event()
    _, reached, in_time = held_back(monkeypatch, go)
    async with following(ledgers=tmp_path, tasks=2) as (client, _):
        handle = await start(client, "audit_cohort", {"cohort": SERVED})
        await until(reached)
        answers = {"anything": {"action": "accept", "content": {"confirm": True}}}
        sent = Update(params=Answering(task_id=handle.task_id, input_responses=answers))
        assert bare(await ask(client, sent, types.Result)) == {}
        # the task goes on as it was, and it never waits for its caller
        assert (await state(client, handle.task_id)).status == "working"
        go.set()
        done = await ended(client, handle.task_id)
        assert in_time == [True] and done.status == "completed"
        assert done.result["structuredContent"] == AUDITED
        assert bare(await ask(client, sent, types.Result)) == {}


@pytest.mark.anyio
async def test_the_tasks_of_a_server_end_when_it_stops_serving(tmp_path, monkeypatch):
    folder = make(tmp_path, MADE)
    empty = files(folder)
    monkeypatch.setattr(tasks, "FIRST", 0)
    inside = threading.Event()
    add, highs = ledger.add, audit.highs
    gone = anyio.get_cancelled_exc_class()
    put = []

    def until_given_up(*given, **options):
        # the step of the ledger waits in the worker thread of the call until the work is told to stop
        inside.set()
        ends = time.monotonic() + WAIT
        with contextlib.suppress(gone):
            while time.monotonic() < ends:
                anyio.from_thread.check_cancelled()
                time.sleep(TICK)
        return add(*given, **options)

    def counted(program, time_limit):
        put.append(time_limit)
        return highs(program, time_limit)

    monkeypatch.setattr(ledger, "add", until_given_up)
    monkeypatch.setattr(ledger, "highs", counted)
    given_back = kept(monkeypatch, "_request")
    server = build(Settings(ledgers=tmp_path, limit=LIMIT, tasks=1))
    async with Client(server, raise_exceptions=True, extensions=[Following()]) as client:
        handle = await start(client, "request_table", ASKED)
        await until(inside)
        # a second client of the same server object, while the first is served, finds the same tasks, and they
        # stay when it leaves
        async with Client(server, raise_exceptions=True, extensions=[Following()]) as other:
            assert (await state(other, handle.task_id)).status == "working"
        assert (await state(client, handle.task_id)).status == "working"
    # the server stopped serving while the task was in work: the work was stopped as by a caller that gives up
    (left,) = given_back
    assert (left.verdict, left.refusal, left.number) == ("unsettled", "unsettled", None)
    assert put == [] and files(folder) == empty
    # served again, the server holds nothing of before: the handle is gone, and its place is free
    monkeypatch.setattr(ledger, "add", add)
    async with Client(server, raise_exceptions=True, extensions=[Following()]) as client:
        with pytest.raises(MCPError) as lost:
            await state(client, handle.task_id)
        assert (lost.value.error.code, lost.value.error.message) == (INVALID_PARAMS, tasks.UNKNOWN)
        again = await start(client, "request_table", ASKED)
        assert isinstance(again, Handle) and again.task_id != handle.task_id
        done = await ended(client, again.task_id)
        assert done.result["structuredContent"]["number"] == 1 and len(put) > 1


# ----------------------------------------------------------------------------- what is never passed on
@pytest.mark.anyio
async def test_what_a_task_tells_holds_no_count_outside_the_answer_of_its_tool(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    make(tmp_path, MADE)
    monkeypatch.setattr(tasks, "FIRST", 0)
    go = threading.Event()
    _, reached, _ = held_back(monkeypatch, go)
    async with following(ledgers=tmp_path, limit=LIMIT, tasks=2) as (client, _):
        handle = await start(client, "request_table", ASKED)
        await until(reached)
        working = await state(client, handle.task_id)
        stopped = await ask(
            client, Update(params=Answering(task_id=handle.task_id, input_responses={})), types.Result
        )
        go.set()
        done = await ended(client, handle.task_id)
    # everything that the server said of the task beside the answer of the tool, and its fixed words
    said = [each.model_dump(mode="json", by_alias=True) for each in (handle, working, stopped)]
    said.append({**done.model_dump(mode="json", by_alias=True), "result": None})
    spoken = [*strings(said), *tasks.SAID.values(), tasks.UNKNOWN, NO_TABLES, app.WITH_TASKS]
    assert not [text for text in spoken if COUNTED.search(text)]
    # the only numbers are the time to live and the interval for asking
    assert set(numbers(said)) == {660_000, 1000}
    # the counts are in the files of the answer, and no line of such a file is in what the task said or in the
    # log of the server
    released = done.result["structuredContent"]["files"]
    lines = {
        line for path, text in released.items() if path.endswith(".csv") for line in text.splitlines()[1:]
    }
    assert len(lines) > 2
    assert not any(line in text for line in lines for text in [*spoken, caplog.text])


# ----------------------------------------------------------------------------- who may
@pytest.mark.anyio
async def test_a_client_that_did_not_declare_the_extension_gets_no_task_and_an_error_for_its_methods(
    tmp_path, monkeypatch
):
    holding(tmp_path, first(), by_hand())
    monkeypatch.setattr(tasks, "FIRST", 0)
    async with serving(ledgers=tmp_path, tasks=2) as client:
        # the server says that it supports the extension, and this client did not say so
        assert tasks.IDENTIFIER in client.server_capabilities.extensions
        # its call is answered inside its request, also where it would take the handle
        assert await answer(client, "audit_cohort", cohort=SERVED) == AUDITED
        assert isinstance(await start(client, "audit_cohort", {"cohort": SERVED}), types.CallToolResult)
        # and each method of the extension tells it which capability is missing
        for request in about("anything"):
            with pytest.raises(MCPError) as refused:
                await ask(client, request, types.Result)
            assert refused.value.error.code == MISSING_REQUIRED_CLIENT_CAPABILITY == -32021
            assert refused.value.error.data == MISSING


@pytest.mark.anyio
async def test_a_client_of_an_earlier_revision_gets_no_task_and_no_method(tmp_path, monkeypatch):
    holding(tmp_path, first(), by_hand())
    monkeypatch.setattr(tasks, "FIRST", 0)
    server = build(Settings(ledgers=tmp_path, tasks=2))
    declared = [advertise(tasks.IDENTIFIER)]
    async with Client(server, raise_exceptions=True, mode="legacy", extensions=declared) as client:
        assert client.protocol_version < "2026-07-28"
        # the extension is one of the revision 2026-07-28: before it, a call is answered inside its request
        assert await answer(client, "audit_cohort", cohort=SERVED) == AUDITED
        for request in about("anything"):
            with pytest.raises(MCPError) as refused:
                await ask(client, request, types.Result)
            assert refused.value.error.code == METHOD_NOT_FOUND


@pytest.mark.anyio
async def test_a_request_to_be_told_of_tasks_needs_the_extension(tmp_path, made):
    ledgers = tmp_path / "ledgers"
    holding(ledgers, first(), by_hand())
    named = {"taskIds": ["anything"], "toolsListChanged": True}
    listen = types.SubscriptionsListenRequest(
        params=types.SubscriptionsListenRequestParams(
            notifications=types.SubscriptionFilter.model_validate(named)
        )
    )
    # a client that did not declare the extension and asks to be told of tasks is refused, as the text of the
    # extension requires: in memory, and over HTTP. A request that is not refused stays open, so each wait
    # for the refusal has an end
    async with serving(ledgers=ledgers, tasks=2) as client:
        with pytest.raises(MCPError) as refused:
            with anyio.fail_after(WAIT):
                await ask(client, listen, types.Result)
        assert (refused.value.error.code, refused.value.error.data) == (-32021, MISSING)
    may_read = signed(made, scope=tokens.READ)
    async with driven(over_http(tmp_path, made, ledgers=ledgers, tasks=2)) as client:
        with anyio.fail_after(WAIT):
            told = await post(client, message(1, "subscriptions/listen", notifications=named), may_read)
        assert told.status_code == 400
        assert (told.json()["error"]["code"], told.json()["error"]["data"]) == (-32021, MISSING)


# ----------------------------------------------------------------------------- over HTTP
@pytest.mark.anyio
async def test_over_http_a_task_is_reached_by_whoever_started_it_with_the_scope_of_its_tool(
    tmp_path, made, monkeypatch, caplog
):
    caplog.set_level(logging.WARNING, logger="httpx2")  # the client of the test logs each of its requests
    ledgers = tmp_path / "ledgers"
    folder = make(ledgers, MADE)
    given = over_http(tmp_path, made, ledgers=ledgers, limit=LIMIT, tasks=2)
    monkeypatch.setattr(tasks, "FIRST", 0)
    go = threading.Event()
    put, reached, in_time = held_back(monkeypatch, go)
    owner = signed(made, sub="one", scope=f"{tokens.READ} {tokens.TABLES}")
    narrower = signed(made, sub="one", scope=tokens.READ)
    other = signed(made, sub="two", scope=f"{tokens.READ} {tokens.TABLES}")
    elsewhere = signed(made, sub="one", client_id="another", scope=f"{tokens.READ} {tokens.TABLES}")
    call = message(1, "tools/call", name="request_table", arguments=ASKED, _meta=ABLE)

    async with driven(given) as client:
        found = (await post(client, message(0, "server/discover"), owner)).json()["result"]
        assert found["capabilities"]["extensions"] == {EXTENSION_ID: {}, tasks.IDENTIFIER: {}}
        # a call without the scope of its tool is refused in front of the endpoint, also where it could
        # become a task
        assert (await post(client, call, narrower)).status_code == 403
        answered = await post(client, call, owner)
        handle = answered.json()["result"]
        assert answered.status_code == 200 and answered.headers["content-type"] == "application/json"
        assert (handle["resultType"], handle["status"]) == ("task", "working")
        assert set(handle) == {
            "resultType",
            "taskId",
            "status",
            "statusMessage",
            "createdAt",
            "lastUpdatedAt",
            "ttlMs",
            "pollIntervalMs",
            "_meta",
        }
        name = handle["taskId"]
        assert NAME.fullmatch(name) and STAMP.fullmatch(handle["createdAt"])
        assert (handle["ttlMs"], handle["pollIntervalMs"]) == (660_000, 1000)
        await until(reached)

        def sent(number: int, method: str, **more: object) -> dict:
            return message(number, f"tasks/{method}", taskId=name, _meta=ABLE, **more)

        every = (sent(2, "get"), sent(3, "update", inputResponses={}), sent(4, "cancel"))
        # a client names the task in a header as well, and the server takes it from the body of the request
        told = await post(client, every[0], owner, **{"Mcp-Name": name})
        assert told.status_code == 200 and told.json()["result"] == {**handle, "resultType": "complete"}
        assert (await post(client, every[0], owner)).json()["result"]["taskId"] == name
        # whoever did not start the task is told that there is none: another subject, and another client
        for token in (other, elsewhere):
            for each in every:
                refused = await post(client, each, token, **{"Mcp-Name": name})
                assert refused.status_code == 400
                assert refused.json()["error"] == {"code": INVALID_PARAMS, "message": tasks.UNKNOWN}
        # and whoever started it needs the scope of its tool again, for each request about it
        for each in every:
            refused = await post(client, each, narrower, **{"Mcp-Name": name})
            assert refused.status_code == 400
            assert refused.json()["error"] == {"code": INVALID_REQUEST, "message": NO_TABLES}
        # a request that says nothing of the extension is told which capability is missing
        silent = await post(client, message(5, "tasks/get", taskId=name), owner, **{"Mcp-Name": name})
        assert silent.status_code == 400
        assert (silent.json()["error"]["code"], silent.json()["error"]["data"]) == (-32021, MISSING)
        # and a request without a token is answered by the SDK, as any other such request
        assert (await post(client, every[0], **{"Mcp-Name": name})).status_code == 401
        # none of these stopped the work or told anything of the task
        assert (await post(client, every[0], owner)).json()["result"]["status"] == "working" and len(put) == 1
        # the two other methods acknowledge, and say nothing else
        acknowledged = await post(client, every[1], owner, **{"Mcp-Name": name})
        assert acknowledged.status_code == 200
        assert {key: value for key, value in acknowledged.json()["result"].items() if key != "_meta"} == {
            "resultType": "complete"
        }
        go.set()
        with anyio.fail_after(WAIT):
            while (done := (await post(client, every[0], owner)).json()["result"])["status"] == "working":
                await anyio.sleep(TICK)
        assert in_time == [True] and (done["status"], done["resultType"]) == ("completed", "complete")
        assert set(done) == set(handle) | {"result"}
        entered = done["result"]["structuredContent"]
        assert (entered["verdict"], entered["number"]) == ("pass", 1)
        assert entered["files"] == texts(folder, 1) and done["result"]["isError"] is False
        stopped = await post(client, every[2], owner, **{"Mcp-Name": name})
        assert stopped.status_code == 200 and stopped.json()["result"]["resultType"] == "complete"
        # the task of a tool that only reads is reached with the scope to read
        audit_call = message(6, "tools/call", name="audit_cohort", arguments={"cohort": MADE}, _meta=ABLE)
        second = (await post(client, audit_call, narrower)).json()["result"]
        assert second["resultType"] == "task" and second["taskId"] != name
        get = message(7, "tasks/get", taskId=second["taskId"], _meta=ABLE)
        with anyio.fail_after(WAIT):
            while (audited := (await post(client, get, narrower)).json()["result"])["status"] == "working":
                await anyio.sleep(TICK)
        assert (audited["status"], audited["result"]["structuredContent"]["verdict"]) == ("completed", "pass")
    assert len(ledger.read(folder).releases) == 1
    assert all(token not in caplog.text for token in (owner, narrower, other, elsewhere))


# ----------------------------------------------------------------------------- over standard input and output
def test_the_command_serves_tasks_over_standard_input_and_output(tmp_path):
    folder = make(tmp_path, MADE)
    lines: queue.Queue[bytes | None] = queue.Queue()

    def read(stream) -> None:
        for line in stream:
            lines.put(line)
        lines.put(None)  # the process closed its output

    def ask_process(number: int, method: str, meta: dict = ABLE, **params: object) -> dict:
        sent = {"jsonrpc": "2.0", "id": number, "method": method, "params": {"_meta": meta, **params}}
        process.stdin.write((json.dumps(sent) + "\n").encode("utf-8"))
        process.stdin.flush()
        with contextlib.suppress(queue.Empty):
            line = lines.get(timeout=WAIT)
            assert line, f"the process ended before it answered {method}"
            return json.loads(line)
        raise AssertionError(f"no answer to {method}")

    words = ["mcp", "--ledgers", str(tmp_path), "--limit", str(LIMIT), "--tasks", "2"]
    # what the process logs goes to a file of the test, whatever pytest does with standard error
    with (tmp_path / "stderr.txt").open("wb") as errors:
        process = subprocess.Popen(
            [sys.executable, "-c", AT_ONCE, *words],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errors,
            env={**os.environ, "PYTHONPATH": SOURCE},
        )
        threading.Thread(target=read, args=(process.stdout,), daemon=True).start()
        try:
            found = ask_process(1, "server/discover")["result"]
            handle = ask_process(2, "tools/call", name="request_table", arguments=ASKED)["result"]
            ends = time.monotonic() + WAIT
            number = 3
            while (told := ask_process(number, "tasks/get", taskId=handle["taskId"])["result"])[
                "status"
            ] == "working":
                assert time.monotonic() < ends, "the task did not end in time"
                number += 1
                time.sleep(TICK)
            # a client that did not declare the extension and asks to be told of tasks is refused
            asked = {"taskIds": [handle["taskId"]], "toolsListChanged": True}
            refused = ask_process(900, "subscriptions/listen", META, notifications=asked)
            # one that declared it is told what the server agreed to: of the tools, and of no task
            agreed = ask_process(901, "subscriptions/listen", notifications=asked)
            # the client ends the server by closing its input
            process.stdin.close()
            code = process.wait(timeout=WAIT)
        finally:
            with contextlib.suppress(OSError):
                process.kill()
            process.wait(timeout=WAIT)
    assert found["capabilities"]["extensions"] == {EXTENSION_ID: {}, tasks.IDENTIFIER: {}}
    assert (handle["resultType"], handle["status"]) == ("task", "working")
    assert (told["status"], told["resultType"]) == ("completed", "complete")
    entered = told["result"]["structuredContent"]
    assert (entered["verdict"], entered["number"]) == ("pass", 1) and entered["files"] == texts(folder, 1)
    assert (refused["id"], refused["error"]["code"], refused["error"]["data"]) == (900, -32021, MISSING)
    assert agreed["method"] == "notifications/subscriptions/acknowledged"
    assert agreed["params"]["notifications"] == {"toolsListChanged": True}
    assert code == 0
    assert "Traceback" not in (tmp_path / "stderr.txt").read_text(encoding="utf-8", errors="replace")


# ----------------------------------------------------------------------------- an error of the protocol
@pytest.mark.anyio
async def test_a_task_ends_as_failed_for_an_error_of_the_protocol_alone(tmp_path, caplog):
    held = tasks.Tasks(Settings(ledgers=tmp_path, tasks=1))
    refused = MCPError(code=INVALID_PARAMS, message="what the protocol refuses", data={"why": "this"})
    broken = ValueError("what the server did wrong")

    async def refusing(ctx):
        raise refused

    async def breaking(ctx):
        raise broken

    def new(name: str) -> tasks._Task:
        return tasks._Task(
            name=name,
            tool="audit_cohort",
            owner=None,
            made="then",
            born=0.0,
            scope=anyio.CancelScope(),
            ended=anyio.Event(),
        )

    one, two = new("one"), new("two")
    with caplog.at_level(logging.ERROR):
        async with anyio.create_task_group() as group:
            group.start_soon(held._run, one, refusing, None)
        assert caplog.records == []
        async with anyio.create_task_group() as group:
            group.start_soon(held._run, two, breaking, None)
    # the mark of a call that may become a task is on the work of that call alone
    assert tasks.detached() is False
    # an error of the protocol ends the task as failed, and the task holds it as the protocol writes it
    assert (one.status, one.raised, one.ended.is_set()) == ("failed", refused, True)
    assert one.error == {
        "code": INVALID_PARAMS,
        "message": "what the protocol refuses",
        "data": {"why": "this"},
    }
    told = held._tell(one)
    assert (told["status"], told["statusMessage"], told["error"]) == (
        "failed",
        tasks.SAID["failed"],
        one.error,
    )
    assert "result" not in told
    # a fault of the server itself ends that call alone, is logged, and is told without its words
    assert (two.status, two.raised, two.ended.is_set()) == ("failed", broken, True)
    assert two.error == {"code": INTERNAL_ERROR, "message": "Internal error"}
    (record,) = caplog.records
    assert record.exc_info[1] is broken and "audit_cohort" in record.getMessage()
    # what such a call raises before it became a task is raised for its caller, as inside any request
    declared = types.ClientCapabilities(extensions={tasks.IDENTIFIER: {}})
    ctx = SimpleNamespace(
        protocol_version="2026-07-28", session=SimpleNamespace(client_capabilities=declared)
    )
    params = types.CallToolRequestParams(name="audit_cohort", arguments={})

    async def answering(ctx):
        return {"answered": True}

    async with held.running():
        for failing, raised in ((refusing, refused), (breaking, broken)):
            with pytest.raises(type(raised)) as error:
                await held.intercept_tool_call(params, ctx, failing)
            assert error.value is raised
        assert await held.intercept_tool_call(params, ctx, answering) == {"answered": True}
        # none of these calls holds a place among the tasks
        assert held._held == {}
        # a call that is still inside its request is no task yet: no one reaches it under the name that it has
        inside, go = anyio.Event(), anyio.Event()

        async def waiting(ctx):
            inside.set()
            await go.wait()

        async with anyio.create_task_group() as group:
            group.start_soon(held.intercept_tool_call, params, ctx, waiting)
            await inside.wait()
            (name,) = held._held
            with pytest.raises(MCPError) as unknown:
                held._named(ctx, name)
            assert (unknown.value.error.code, unknown.value.error.message) == (INVALID_PARAMS, tasks.UNKNOWN)
            go.set()
        assert held._held == {}

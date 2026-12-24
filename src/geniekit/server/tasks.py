"""The tasks of a server: a long call that is answered with a handle, which its caller polls.

This module is the package's own implementation of MCP Tasks, an extension of the protocol
(``io.modelcontextprotocol/tasks``), written from the text of the extension for the revision 2026-07-28. It
is experimental: the extension is younger than the protocol, the SDK on which the server is built does not
implement it, and what this module does may change with either. A server has it only where its operator
allows tasks, and nothing else of the server depends on it.

Without a task, the call of a tool is answered inside its request: the caller waits, is told the time that
has passed where it asked for that, and stops the work by giving up. With a task, the server answers a call
that takes long with a handle instead, and goes on with the work. The caller asks for the state of the task
under that handle (``tasks/get``) until the task has ended, and finds the answer of the tool there. It can
ask the server to stop the work (``tasks/cancel``).

Which call becomes a task is decided by the server, call by call. It makes one only for a client that said
with its call that it supports the extension, only for the tools of :data:`TOOLS`, and only for a call that
is still in work after :data:`FIRST` seconds. Every other call is answered inside its request, as it always
was: the call of a client that did not declare the extension, a call that is answered sooner, and a call
that comes while the server holds as many tasks as its operator allows.

A task tells its state, in the words of :data:`SAID`, and the times at which it was made and last changed.
While the work runs it tells nothing else, and no progress is reported for a call that may become a task.
When the work has ended, the task holds what the call of the tool would have answered, and nothing more: a
refusal of a tool is such an answer, and a task ends as failed only for an error of the protocol. So a task
carries no number about the patients and no key of a count outside the release of an answered request.

The tasks of a server live in its process and end with it. A task that has ended is kept for its time to
live and is then forgotten. Over HTTP a task belongs to whoever started it: a request about it is taken only
with a token of the same client and subject, and any other caller is told that there is no such task. Such a
request also needs the scope that the call of the tool needed, so a token that may no longer ask for a table
does not reach the task of a request for one.
"""

from __future__ import annotations

import contextlib
import logging
import secrets
from collections.abc import AsyncIterator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import anyio
from anyio.abc import TaskGroup
from mcp import MCPError
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import principal_components
from mcp.server.context import CallNext, HandlerResult, ServerRequestContext
from mcp.server.extension import Extension, MethodBinding
from mcp.server.mcpserver import require_client_extension
from mcp.types import INTERNAL_ERROR, INVALID_PARAMS, INVALID_REQUEST, CallToolRequestParams, RequestParams
from pydantic import BaseModel

from . import tokens
from .settings import Settings

__all__ = [
    "FIRST",
    "IDENTIFIER",
    "KEPT",
    "METHODS",
    "POLL",
    "REVISIONS",
    "SAID",
    "STATES",
    "TOOLS",
    "UNKNOWN",
    "Tasks",
    "detached",
    "extensions",
    "listening",
]

logger = logging.getLogger(__name__)

#: The identifier of the extension, under which a server and a client say that they support it.
IDENTIFIER = "io.modelcontextprotocol/tasks"

#: The revisions of the protocol at which a server makes a task and answers the methods of the extension.
REVISIONS = frozenset({"2026-07-28"})

#: The tools whose call can become a task: the two whose work can take a while.
TOOLS = ("audit_cohort", "request_table")

#: The methods of the extension: to ask for the state of a task, to answer what a task asks, and to stop one.
METHODS = ("tasks/get", "tasks/update", "tasks/cancel")

#: The states of a task, as the extension names them. A task of this server is in work, has ended with the
#: answer of its tool, was stopped, or failed. It never waits for an answer of its caller, since the tools
#: of :data:`TOOLS` ask nothing.
STATES = ("working", "input_required", "completed", "cancelled", "failed")

#: What a task says of its state, in fixed words that hold nothing of the work.
SAID = {
    "working": "The server is working on this call.",
    "completed": "The call has ended. Its answer is the result of this task.",
    "cancelled": (
        "The call was stopped and has no answer. A request for a table that was stopped late can have "
        "entered its release all the same: look in list_audited_releases before asking again."
    ),
    "failed": "The call failed with an error of the protocol, which this task holds.",
}

#: What a caller is told who names a task that the server does not hold for it.
UNKNOWN = "The server holds no such task for this caller. A task that has ended is forgotten after a while."

#: Seconds that a call has before it becomes a task. A call that is answered sooner is answered inside its
#: request.
FIRST = 1.0

#: Seconds that a caller is asked to leave between two questions for the state of a task.
POLL = 1.0

#: Seconds that are added to the time in which an audit has to be settled, to give the time to live of a
#: task. A task that has ended is forgotten once that time has passed since it was made.
KEPT = 600.0

# what the log of a server says where the call of a tool failed outside the tool, with the name of the tool
_FAULT = "The call of the tool %s failed in the server, outside the tool."

# the method by which a client asks to be told of changes, and the member under which it names tasks
_LISTEN = "subscriptions/listen"
_IDS = "taskIds"

# whether the call in hand is run by the server itself, as a call that may become a task
_DETACHED: ContextVar[bool] = ContextVar("geniekit_server_task", default=False)


def detached() -> bool:
    """Whether the call in hand may be answered with a task, so that no progress is reported for it."""
    return _DETACHED.get()


class _Named(RequestParams):
    """What a request about a task names: the task."""

    task_id: str


class _Answered(RequestParams):
    """What a caller sends to answer what a task asked: the task, and the answers."""

    task_id: str
    input_responses: dict[str, Any]


@dataclass(eq=False)
class _Task:
    """One call that the server runs itself, and what it tells of it once the call is a task."""

    name: str
    tool: str
    owner: tuple[str, str | None, str | None] | None
    made: str
    born: float
    scope: anyio.CancelScope
    ended: anyio.Event
    status: str = STATES[0]
    changed: str = ""
    told: bool = False
    answer: HandlerResult = None
    result: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    raised: Exception | None = None


def _now() -> str:
    """The time of the clock in UTC, as the extension writes a time."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _owner() -> tuple[str, str | None, str | None] | None:
    """Whose request the request in hand is: the principal of its token, and None where it has no token."""
    token = get_access_token()
    return None if token is None else principal_components(token)


def _declared(ctx: ServerRequestContext[Any, Any]) -> bool:
    """Whether the client of a request said with it that it supports the extension."""
    try:
        require_client_extension(ctx, IDENTIFIER)
    except MCPError:
        return False
    return True


def _written(answer: HandlerResult) -> dict[str, Any]:
    """The answer of a call as it goes over the line, which a task holds as its result."""
    if isinstance(answer, BaseModel):
        return answer.model_dump(by_alias=True, mode="json", exclude_none=True)
    return dict(answer or {})


def _no_scope(tool: str, scope: str) -> str:
    """The words of the server for a request about a task whose token lacks the scope of its tool."""
    return (
        f"A task of the tool {tool} needs the scope {scope}, and the token of this request does not have it."
    )


async def listening(ctx: ServerRequestContext[Any, Any], call_next: CallNext) -> HandlerResult:
    """Refuse a request to be told of tasks where its client did not declare the extension.

    A client asks to be told of changes with one long request, and the extension lets it name tasks there.
    This server tells of no task in that way, and the SDK, which answers such a request, says so in its
    answer. The extension asks for more where the client did not declare it: that request is an error. So
    this function stands in front of every message of a server with tasks, looks at such a request alone,
    and passes everything else on.
    """
    if ctx.method == _LISTEN:
        asked = (ctx.params or {}).get("notifications")
        if isinstance(asked, Mapping) and _IDS in asked:
            require_client_extension(ctx, IDENTIFIER)
    return await call_next(ctx)


class Tasks(Extension):
    """The tasks of one server, and the part of the extension that the server serves.

    The SDK takes it when the server object is made. It holds no tool and no resource, so it moves no place
    in the lists of a server: it adds the three methods of the extension, wraps the call of a tool, and makes
    the server say that it supports the extension.
    """

    identifier = IDENTIFIER

    def __init__(self, settings: Settings) -> None:
        if settings.tasks is None:
            raise ValueError("a server whose operator allows no task makes none")
        #: The most tasks that the server holds at one time.
        self.most = settings.tasks
        #: The time to live of a task in seconds, counted from when it was made.
        self.ttl = settings.within + KEPT
        self._held: dict[str, _Task] = {}
        self._group: TaskGroup | None = None

    def methods(self) -> Sequence[MethodBinding]:
        return [
            MethodBinding(METHODS[0], _Named, self._get, protocol_versions=REVISIONS),
            MethodBinding(METHODS[1], _Answered, self._update, protocol_versions=REVISIONS),
            MethodBinding(METHODS[2], _Named, self._cancel, protocol_versions=REVISIONS),
        ]

    @contextlib.asynccontextmanager
    async def running(self) -> AsyncIterator[None]:
        """Hold the work of the tasks for as long as the server serves.

        When the server stops serving, every task that is still in work is stopped as by a caller that gives
        up, and the tasks are gone. Where one server object is served a second time while it serves, the
        tasks stay with the first.
        """
        if self._group is not None:
            yield
            return
        async with anyio.create_task_group() as group:
            self._group = group
            try:
                yield
            finally:
                self._group = None
                self._held.clear()
                group.cancel_scope.cancel()

    # -- the call of a tool ------------------------------------------------------
    async def intercept_tool_call(
        self,
        params: CallToolRequestParams,
        ctx: ServerRequestContext[Any, Any],
        call_next: CallNext,
    ) -> HandlerResult:
        """Answer the call of a tool inside its request, or with a task where it is still in work later."""
        group = self._group
        able = params.name in TOOLS and ctx.protocol_version in REVISIONS and group is not None
        if not able or not _declared(ctx):
            return await call_next(ctx)
        self._forget()
        if len(self._held) >= self.most:
            return await call_next(ctx)
        made = _now()
        task = _Task(
            name=secrets.token_urlsafe(32),
            tool=params.name,
            owner=_owner(),
            made=made,
            born=anyio.current_time(),
            scope=anyio.CancelScope(),
            ended=anyio.Event(),
            changed=made,
        )
        self._held[task.name] = task
        group.start_soon(self._run, task, call_next, ctx)
        try:
            with anyio.move_on_after(FIRST):
                await task.ended.wait()
        except anyio.get_cancelled_exc_class():
            # the caller gave up before it was told of a task, so the work is stopped as for any other call
            task.scope.cancel()
            self._held.pop(task.name, None)
            raise
        if task.ended.is_set():
            # answered in time: this call is answered inside its request, and there was no task
            self._held.pop(task.name, None)
            if task.raised is not None:
                raise task.raised
            return task.answer
        task.told = True
        return {"resultType": "task", **self._tell(task)}

    async def _run(self, task: _Task, call_next: CallNext, ctx: ServerRequestContext[Any, Any]) -> None:
        """Do the call of a tool outside the request that brought it, and keep what it gives."""
        _DETACHED.set(True)
        with task.scope:
            try:
                answer = await call_next(ctx)
                result = _written(answer)
            except MCPError as error:
                task.raised = error
                task.error = error.error.model_dump(by_alias=True, mode="json", exclude_none=True)
                task.status = STATES[4]
            except Exception as error:
                # the SDK answers what a tool raises, so this is a fault of the server itself. It ends this
                # call alone: raised here, it would end the work of every other task with it
                logger.exception(_FAULT, task.tool)
                task.raised = error
                task.error = {"code": INTERNAL_ERROR, "message": "Internal error"}
                task.status = STATES[4]
            else:
                task.answer, task.result, task.status = answer, result, STATES[2]
        if task.scope.cancelled_caught:
            task.status = STATES[3]
        task.changed = _now()
        task.ended.set()

    # -- what a task tells -------------------------------------------------------
    def _tell(self, task: _Task) -> dict[str, Any]:
        """A task as the extension writes it, with what it holds once it has ended.

        A handle is made for a call that is in work, so it holds neither an answer nor an error.
        """
        told: dict[str, Any] = {
            "taskId": task.name,
            "status": task.status,
            "statusMessage": SAID[task.status],
            "createdAt": task.made,
            "lastUpdatedAt": task.changed,
            "ttlMs": round(self.ttl * 1000),
            "pollIntervalMs": round(POLL * 1000),
        }
        if task.status == STATES[2]:
            told["result"] = task.result
        if task.status == STATES[4]:
            told["error"] = task.error
        return told

    def _forget(self) -> None:
        """Forget the tasks that have ended and whose time to live has passed."""
        now = anyio.current_time()
        for name, task in list(self._held.items()):
            if task.ended.is_set() and now - task.born >= self.ttl:
                del self._held[name]

    def _named(self, ctx: ServerRequestContext[Any, Any], name: str) -> _Task:
        """The task that a request names, for a caller that may reach it; an error of the protocol else.

        The client of the request has to have declared the extension. The task has to be one that the server
        holds for whoever sent the request, and any other name is refused in the same words, so that a caller
        learns nothing of the task of another. Over HTTP the token of the request also needs the scope that
        the call of the tool of the task needed.
        """
        require_client_extension(ctx, IDENTIFIER)
        self._forget()
        task = self._held.get(name)
        if task is None or not task.told or task.owner != _owner():
            raise MCPError(code=INVALID_PARAMS, message=UNKNOWN)
        token, scope = get_access_token(), tokens.TOOLS.get(task.tool)
        if token is not None and scope is not None and scope not in token.scopes:
            raise MCPError(code=INVALID_REQUEST, message=_no_scope(task.tool, scope))
        return task

    # -- the methods of the extension ----------------------------------------------
    async def _get(self, ctx: ServerRequestContext[Any, Any], params: _Named) -> dict[str, Any]:
        return self._tell(self._named(ctx, params.task_id))

    async def _update(self, ctx: ServerRequestContext[Any, Any], params: _Answered) -> dict[str, Any]:
        # a task of this server asks nothing, so no answer is outstanding and every answer is passed over
        self._named(ctx, params.task_id)
        return {}

    async def _cancel(self, ctx: ServerRequestContext[Any, Any], params: _Named) -> dict[str, Any]:
        # the work of a task that has ended has left its scope, which then takes no cancel: such a task stays
        # as it is
        self._named(ctx, params.task_id).scope.cancel()
        return {}


def extensions(settings: Settings) -> list[Tasks]:
    """The tasks of a server with these settings: one :class:`Tasks` where its operator allows tasks."""
    return [Tasks(settings)] if settings.tasks is not None else []

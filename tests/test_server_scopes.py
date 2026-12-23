"""The scopes of the tools: what a token needs beside the scope to read for a tool that changes something.

A server over HTTP is driven as an ASGI app inside the test, as in the tests of the server over HTTP: no
socket is opened, and the tokens are signed here with a key that is made here. A call whose token lacks the
scope of its tool is refused in front of the endpoint, with the answer of the protocol for that, and by the
tool itself where the call did not name its tool in a header. Where a call comes with no token, in memory or
over standard input and output, no scope is asked. Everything is answered from a synthetic cohort: no
release of real patients is read.
"""

from __future__ import annotations

import base64
import contextlib
import dataclasses
import logging

import pytest

from geniekit import cli, synthetic
from geniekit.aggregate import ledger, model

from .test_server_cohorts import MADE, answer, make, never, refusal
from .test_server_core import META, WAIT

pytest.importorskip("mcp", reason="the server needs the SDK that the extra mcp brings")

import anyio
import httpx2
import uvicorn
from cryptography.hazmat.primitives.asymmetric import ec
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

from geniekit.server import Settings, app, build, tokens

from .test_server_http import KNOWN, message, over_http, post, serving, words
from .test_server_tokens import RESOURCE, signed
from .test_server_writes import ASKED, LIMIT, TOOL, YES, asking, written

TABLE = {"cohort": MADE, "rows": "sex", "policy": "audited-suppression"}  # a request that its audit passes

# a client that says that its user can be asked, and the yes of that user
ABLE = {**META, "io.modelcontextprotocol/clientCapabilities": {"elicitation": {"form": {}}}}
SAID_YES = {"action": "accept", "content": {"confirm": True}}

# the words of the two tools for a call whose token lacks their scope, as a client reads them
NO_TABLES = (
    "Error executing tool request_table: The tool request_table needs the scope geniekit:tables, and the "
    "token of this call does not have it."
)
NO_WRITE = (
    f"Error executing tool {TOOL}: The tool {TOOL} needs the scope geniekit:write, and the token of this "
    "call does not have it."
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(scope="module")
def made() -> dict:
    """The private key of the issuer under its key id, made once for the file."""
    return {"e1": ec.generate_private_key(ec.SECP256R1())}


def lacking(scope: str, first: str | None = None) -> str:
    """What a call is told whose token lacks a scope: the first that it lacks, and all that the call needs."""
    return (
        f'Bearer error="insufficient_scope", error_description="Required scope: {first or scope}", '
        f'scope="geniekit:read {scope}", resource_metadata="http://127.0.0.1:8000{KNOWN}"'
    )


def with_everything(folder, made: dict) -> Settings:
    """The settings of a server over HTTP with the ledger of one cohort, a limit and a folder to write to."""
    for name in ("ledgers", "out"):
        (folder / name).mkdir()
    make(folder / "ledgers", MADE)
    return over_http(folder, made, ledgers=folder / "ledgers", limit=LIMIT, out=folder / "out")


@contextlib.asynccontextmanager
async def earlier(given: Settings, token: str, put: list):
    """A client of an earlier revision of the protocol over HTTP, with the HTTP client that carries its token.

    Its user says yes to every question, and the questions that were put are kept in ``put``.
    """

    async def user(context, params):
        put.append(params)
        return YES

    web = app.asgi(given)
    async with (
        web.router.lifespan_context(web),
        httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=web), headers={"Authorization": f"Bearer {token}"}
        ) as http,
        Client(
            streamable_http_client(RESOURCE, http_client=http), mode="legacy", elicitation_callback=user
        ) as client,
    ):
        yield client, http


# ----------------------------------------------------------------------------- which tool asks for which
@pytest.mark.anyio
async def test_every_tool_that_changes_something_asks_for_a_scope_of_its_own(tmp_path):
    assert tokens.TOOLS == {"request_table": "geniekit:tables", "write_synthetic_cohort": "geniekit:write"}
    assert tokens.TOOLS == {"request_table": tokens.TABLES, TOOL: tokens.WRITE}
    # a call needs the scope to read and, for these two tools, the scope of the tool beside it
    assert tokens.needed("request_table") == ("geniekit:read", "geniekit:tables")
    assert tokens.needed(TOOL) == ("geniekit:read", "geniekit:write")
    assert tokens.needed("list_cohorts") == tokens.needed("no tool") == ("geniekit:read",)
    for name in ("ledgers", "out"):
        (tmp_path / name).mkdir()
    given = Settings(ledgers=tmp_path / "ledgers", limit=LIMIT, out=tmp_path / "out")
    async with Client(build(given), raise_exceptions=True) as client:
        listed = {tool.name: tool for tool in (await client.list_tools()).tools}
    # these two are the tools of a server that are not read-only, so a tool that changes something has a scope
    changing = [name for name, tool in listed.items() if tool.annotations.read_only_hint is not True]
    assert changing == list(tokens.TOOLS) and len(listed) > len(changing)
    # each of them says in its description which scope a token needs for it, and no other tool names a scope
    for name, tool in listed.items():
        told = f"Over HTTP this tool needs a token with the scope {tokens.TOOLS.get(name)}, beside the scope"
        assert (told in tool.description) is (name in tokens.TOOLS), name
        assert ("geniekit:" in tool.description) is (name in tokens.TOOLS), name

    # the check of a tool is for a tool that has a scope: it lets no other tool pass
    def list_cohorts() -> None:
        raise AssertionError("the check calls no tool")

    with pytest.raises(KeyError):
        tokens._scoped(list_cohorts)


# ----------------------------------------------------------------------------- in front of the endpoint
@pytest.mark.anyio
async def test_a_call_without_the_scope_of_its_tool_is_refused_in_front_of_the_endpoint(
    tmp_path, made, monkeypatch, caplog
):
    caplog.set_level(logging.WARNING, logger="httpx2")  # the client of the test logs each of its requests
    given = with_everything(tmp_path, made)
    # whatever such a call would start is replaced by a stand-in that fails
    for module, name in ((model, "request"), (ledger, "add"), (synthetic, "generate")):
        monkeypatch.setattr(module, name, never)
    read = signed(made, scope=tokens.READ)
    tables = signed(made, scope=f"{tokens.READ} {tokens.TABLES}")
    write = signed(made, scope=f"{tokens.WRITE} {tokens.READ}")
    unread = signed(made, scope=f"{tokens.TABLES} {tokens.WRITE}")
    bare = signed(made)
    table = message(1, "tools/call", name="request_table", arguments=TABLE)
    files = message(2, "tools/call", name=TOOL, arguments=ASKED, _meta=ABLE)
    # a call that asks for progress, and one that writes the name of its tool in the other way of its header
    slow = message(3, "tools/call", name="request_table", arguments=TABLE, _meta={**META, "progressToken": 7})
    other = {"Mcp-Name": "=?base64?" + base64.b64encode(b"request_table").decode("ascii") + "?="}
    refused = [
        (table, read, {}, tokens.TABLES, tokens.TABLES),
        (table, write, {}, tokens.TABLES, tokens.TABLES),
        (files, read, {}, tokens.WRITE, tokens.WRITE),
        (files, tables, {}, tokens.WRITE, tokens.WRITE),
        (slow, read, {}, tokens.TABLES, tokens.TABLES),
        (table, read, other, tokens.TABLES, tokens.TABLES),
        # a token without the scope to read is told at once every scope that its call needs
        (table, unread, {}, tokens.TABLES, tokens.READ),
        (files, unread, {}, tokens.WRITE, tokens.READ),
        # and a token without any scope is told the first that it lacks, beside all of them
        (table, bare, {}, tokens.TABLES, tokens.READ),
    ]
    async with serving(given) as client:
        for sent, token, headers, scope, first in refused:
            told = await post(client, sent, token, **headers)
            assert told.status_code == 403
            # the answer names the scopes and where the server tells who issues its tokens, and nothing else
            assert sorted(told.headers) == ["content-length", "content-type", "www-authenticate"]
            assert told.headers["www-authenticate"] == lacking(scope, first)
            assert told.headers["content-type"] == "application/json"
            assert told.json() == {
                "error": "insufficient_scope",
                "error_description": f"Required scope: {first}",
            }
            assert token not in told.text and token not in told.headers["www-authenticate"]
        # a request without a token that the server takes is answered by the SDK, as any other such request
        assert (await post(client, table)).status_code == 401
        assert (
            await post(client, table, signed(made, exp=1, scope=" ".join(tokens.SCOPES)))
        ).status_code == 401
        # with the scope to read a caller sees every tool, and calls the tools that ask for no further scope
        listed = await post(client, message(4, "tools/list"), read)
        names = [tool["name"] for tool in listed.json()["result"]["tools"]]
        assert listed.status_code == 200 and {"request_table", TOOL} <= set(names)
        cohorts = await post(client, message(5, "tools/call", name="list_cohorts", arguments={}), read)
        (cohort,) = cohorts.json()["result"]["structuredContent"]["cohorts"]
        assert cohorts.status_code == 200 and (cohort["cohort"], cohort["releases"]) == (MADE, 0)
    # nothing was entered and nothing was written, and nothing of a token is in the log
    assert len(ledger.read(tmp_path / "ledgers" / MADE).releases) == 0
    assert list((tmp_path / "out").iterdir()) == []
    assert all(token not in caplog.text for token in (read, tables, write, unread, bare))


@pytest.mark.anyio
async def test_a_token_with_the_scope_of_a_tool_calls_that_tool(tmp_path, made):
    given = with_everything(tmp_path, made)
    folder = tmp_path / "ledgers" / MADE
    tables = signed(made, scope=f"{tokens.READ} {tokens.TABLES}")
    write = signed(made, scope=f"{tokens.WRITE} {tokens.READ}")
    every = signed(made, scope=" ".join(tokens.SCOPES))
    table = message(1, "tools/call", name="request_table", arguments=TABLE)
    files = message(2, "tools/call", name=TOOL, arguments=ASKED, _meta=ABLE)
    async with serving(given) as client:
        for number, token in ((1, tables), (2, every)):
            answered = await post(client, table, token)
            told = answered.json()["result"]
            assert answered.status_code == 200 and "www-authenticate" not in answered.headers
            assert told.get("isError", False) is False
            assert (told["structuredContent"]["verdict"], told["structuredContent"]["number"]) == (
                "pass",
                number,
            )
            assert len(ledger.read(folder).releases) == number
        # the tool that writes puts its question to a caller that may write
        for token in (write, every):
            asked = await post(client, files, token)
            assert asked.status_code == 200 and asked.json()["result"]["resultType"] == "input_required"
    assert list((tmp_path / "out").iterdir()) == []


@pytest.mark.anyio
async def test_the_answer_to_a_question_needs_the_scope_as_the_call_did(tmp_path, made):
    out = tmp_path / "out"
    out.mkdir()
    may = signed(made, sub="one", scope=f"{tokens.READ} {tokens.WRITE}")
    no_more = signed(made, sub="one", scope=tokens.READ)
    async with serving(over_http(tmp_path, made, out=out)) as client:
        first = await post(client, message(1, "tools/call", name=TOOL, arguments=ASKED, _meta=ABLE), may)
        asked = first.json()["result"]
        assert first.status_code == 200 and asked["resultType"] == "input_required"
        (key,) = asked["inputRequests"]
        said = {"inputResponses": {key: SAID_YES}, "requestState": asked["requestState"]}
        sent = message(2, "tools/call", name=TOOL, arguments=ASKED, _meta=ABLE, **said)
        # the yes of the same caller with a token that may no longer write
        late = await post(client, sent, no_more)
        assert late.status_code == 403 and late.headers["www-authenticate"] == lacking(tokens.WRITE)
        assert list(out.iterdir()) == []
        done = await post(client, sent, may)
        assert done.status_code == 200
        assert done.json()["result"]["structuredContent"] == written(MADE, out / MADE)
    assert [path.name for path in out.iterdir()] == [MADE]


def test_the_command_serves_the_app_with_the_check_in_front_of_its_endpoint(
    tmp_path, made, monkeypatch, capsys
):
    served = []

    async def serve(self, sockets=None):
        served.append(self.config.app)

    # the web server that the SDK starts for the command is not started here: what it would serve is kept
    monkeypatch.setattr(uvicorn.Server, "serve", serve)
    given = over_http(tmp_path, made)
    assert cli.main(["mcp", "--transport", "http", *words(given)]) == 0
    (web,) = served
    # the check is the last of its list, so it runs behind the two of the SDK that take the token of a request
    assert len(web.user_middleware) == 3 and web.user_middleware[-1].cls is tokens.Scoped
    assert web.user_middleware[-1].kwargs == {"metadata": f"http://127.0.0.1:8000{KNOWN}"}
    # the app that a test drives is made in the same way
    driven = app.asgi(given)
    assert [each.cls for each in driven.user_middleware] == [each.cls for each in web.user_middleware]
    assert [route.path for route in driven.routes] == [route.path for route in web.routes]
    assert capsys.readouterr().out == ""


# ----------------------------------------------------------------------------- the tool itself
@pytest.mark.anyio
async def test_a_client_of_an_earlier_revision_is_refused_by_the_tool_itself(tmp_path, made):
    given = with_everything(tmp_path, made)
    folder = tmp_path / "ledgers" / MADE
    read = signed(made, scope=tokens.READ)
    tables = signed(made, scope=f"{tokens.READ} {tokens.TABLES}")
    put = []
    with anyio.fail_after(WAIT):
        async with earlier(given, read, put) as (client, http):
            assert client.protocol_version < "2026-07-28"
            # such a client names its tool in the body of a request alone, where the check in front looks at
            # nothing
            assert await refusal(client, "request_table", **TABLE) == NO_TABLES
            assert len(ledger.read(folder).releases) == 0
            # the tool that writes refuses before its question
            assert await refusal(client, TOOL, **ASKED) == NO_WRITE
            assert put == []
            # the scope comes first: nothing else of such a call is looked at, and no other mistake is told
            assert await refusal(client, "request_table", **TABLE, nothing=1) == NO_TABLES
            assert await refusal(client, TOOL, **ASKED, confirmed=True) == NO_WRITE
            # a tool looks at the token of each request, not at the one with which its client came
            http.headers["Authorization"] = f"Bearer {tables}"
            assert (await answer(client, "request_table", **TABLE))["number"] == 1
            assert await refusal(client, TOOL, **ASKED) == NO_WRITE
            http.headers["Authorization"] = f"Bearer {read}"
            assert await refusal(client, "request_table", **TABLE) == NO_TABLES
    assert put == [] and list((tmp_path / "out").iterdir()) == []
    assert len(ledger.read(folder).releases) == 1


@pytest.mark.anyio
async def test_a_call_that_comes_with_no_token_is_asked_for_no_scope(tmp_path, made):
    given = with_everything(tmp_path, made)
    # the client that the SDK connects in memory reaches the server object and not its app over HTTP, so its
    # calls carry no token. A server over standard input and output is reached in the same way, as the test
    # of the tool that writes shows with a server that is started as a process.
    async with asking(YES, **dataclasses.asdict(given)) as (client, put):
        told = await answer(client, "request_table", **TABLE)
        assert (told["verdict"], told["number"]) == ("pass", 1)
        assert await answer(client, TOOL, **ASKED) == written(MADE, tmp_path / "out" / MADE)
        assert len(put) == 1

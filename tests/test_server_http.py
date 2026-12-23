"""A server over Streamable HTTP: how it is served, the token on every request, and what a client reaches.

The server is driven as an ASGI app inside the test: every request here is an HTTP request with its headers,
its status and its body, and no socket is opened and no port is taken for it. The tokens are signed here with
a key that is made here, as in the tests of the token check, and no authorization server takes part. Where
the command line is to serve, the call that would listen is replaced by a stand-in. Everything is answered
from the metadata that the package ships or from a synthetic cohort: no release of real patients is read.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import time
from pathlib import Path

import pytest

from geniekit import cli

from .test_server_cohorts import MADE
from .test_server_core import META

pytest.importorskip("mcp", reason="the server needs the SDK that the extra mcp brings")

import httpx2
from cryptography.hazmat.primitives.asymmetric import ec
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.server import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import INVALID_PARAMS

from geniekit.server import Settings, app, build, metadata, settings, tokens

from .test_server_tokens import ISSUER, RESOURCE, public, signed
from .test_server_writes import ASKED, LIMIT, TOOL, by_hand, files_of, question, written

ENDPOINT = "/mcp"  # the path of RESOURCE, where the server takes its requests
KNOWN = "/.well-known/oauth-protected-resource/mcp"  # where it tells who issues its tokens

# what a request without a token that the check takes is answered with, and one whose token lacks the scope
NO_TOKEN = (
    'Bearer error="invalid_token", error_description="Authentication required", '
    'resource_metadata="http://127.0.0.1:8000/.well-known/oauth-protected-resource/mcp"'
)
NO_SCOPE = (
    'Bearer error="insufficient_scope", error_description="Required scope: geniekit:read", '
    'resource_metadata="http://127.0.0.1:8000/.well-known/oauth-protected-resource/mcp"'
)

# the hosts and the origins that a server at RESOURCE takes where it listens on 127.0.0.1
HOSTS = ["127.0.0.1:8000", "127.0.0.1:*", "localhost:*", "[::1]:*"]
ORIGINS = ["http://127.0.0.1:8000", "http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*"]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(scope="module")
def made() -> dict:
    """The private key of the issuer under its key id, made once for the file."""
    return {"e1": ec.generate_private_key(ec.SECP256R1())}


def over_http(folder: Path, made: dict, **more: object) -> Settings:
    """The settings of a server over HTTP that takes the tokens of the issuer of the test."""
    file = folder / "keys.json"
    file.write_text(json.dumps(public(made)), encoding="utf-8")
    return Settings(**{"transport": "http", "issuer": ISSUER, "resource": RESOURCE, "keys": file, **more})


def words(given: Settings) -> list[str]:
    """The arguments of the command line for the three settings of the token check."""
    return ["--issuer", given.issuer, "--resource", given.resource, "--keys", str(given.keys)]


@contextlib.asynccontextmanager
async def serving(given: Settings, base: str = "http://127.0.0.1:8000"):
    """An HTTP client of the server with these settings, which is served inside the test."""
    web = app.asgi(given)
    async with (
        web.router.lifespan_context(web),
        httpx2.AsyncClient(transport=httpx2.ASGITransport(app=web), base_url=base) as client,
    ):
        yield client


def message(number: int, method: str, **params: object) -> dict:
    """One request of the protocol as a client of the revision 2026-07-28 sends it."""
    return {"jsonrpc": "2.0", "id": number, "method": method, "params": {"_meta": META, **params}}


async def post(client: httpx2.AsyncClient, sent: dict, token: str | None = None, **headers: str):
    """Send one message as an HTTP request of its own, with the token of its sender where it has one."""
    told = {
        "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": META["io.modelcontextprotocol/protocolVersion"],
        "Mcp-Method": sent["method"],
    }
    if "name" in sent["params"]:
        told["Mcp-Name"] = sent["params"]["name"]
    if token is not None:
        told["Authorization"] = f"Bearer {token}"
    return await client.post(ENDPOINT, json=sent, headers={**told, **headers})


# ----------------------------------------------------------------------------- the settings
def test_the_settings_hold_how_a_server_is_served(tmp_path, made):
    plain = Settings()
    assert (plain.transport, plain.host, plain.port) == ("stdio", "127.0.0.1", 8000)
    assert (plain.allowed_hosts, plain.allowed_origins) == ((), ())
    assert settings.TRANSPORTS == ("stdio", "http")
    given = over_http(
        tmp_path,
        made,
        host="0.0.0.0",
        port=8123,
        allowed_hosts=["genie.example.org", "10.0.0.5:*"],
        allowed_origins=["https://app.example.org"],
    )
    assert (given.transport, given.host, given.port) == ("http", "0.0.0.0", 8123)
    # the further hosts and origins are held as tuples, letter for letter
    assert given.allowed_hosts == ("genie.example.org", "10.0.0.5:*")
    assert given.allowed_origins == ("https://app.example.org",)
    assert given != over_http(tmp_path, made) and over_http(tmp_path, made) == over_http(tmp_path, made)
    # over standard input and output the host, the port and the two lists are taken and do nothing
    assert Settings(host="0.0.0.0", port=8123, allowed_hosts=("genie.example.org",)).transport == "stdio"
    # over HTTP no request is taken without a token, so the three settings of the token check are needed
    with pytest.raises(ValueError, match=r"a server over HTTP takes no request without a token .* none of "):
        Settings(transport="http")
    with pytest.raises(ValueError, match=r"the token check needs .* together, and .* is not given"):
        Settings(transport="http", issuer=ISSUER)
    with pytest.raises(ValueError, match="the transport of the server, sse, is neither stdio nor http"):
        Settings(transport="sse")
    for wrong in ("", "127.0.0.1 ", "http://127.0.0.1"):
        with pytest.raises(ValueError, match=r"the address on which the server listens, .* is no address"):
            Settings(host=wrong)
    for wrong in (0, -1, 65536):
        with pytest.raises(ValueError, match=f"listens, {wrong}, is no whole number from 1 to 65535"):
            Settings(port=wrong)
    assert Settings(port=1).port == 1 and Settings(port=65535).port == 65535
    for wrong in ("", "genie.example.org/mcp", "http://genie.example.org", "genie example"):
        with pytest.raises(ValueError, match=r"a further host that a request may name, .* is not written"):
            Settings(allowed_hosts=[wrong])
    for wrong in ("app.example.org", "https://app.example.org/", "ftp://app.example.org", "https://"):
        with pytest.raises(ValueError, match=r"a further origin from which a request may come, .* is not "):
            Settings(allowed_origins=[wrong])
    assert Settings(allowed_origins=["http://localhost:*"]).allowed_origins == ("http://localhost:*",)
    # each setting has its type
    for name, wrong in (
        ("transport", 1),
        ("host", None),
        ("port", "8000"),
        ("port", 8000.0),
        ("port", True),
        ("allowed_hosts", "genie.example.org"),
        ("allowed_hosts", [7]),
        ("allowed_origins", None),
    ):
        with pytest.raises(TypeError, match=f"{name} must "):
            Settings(**{name: wrong})
    with pytest.raises(dataclasses.FrozenInstanceError):
        given.transport = "stdio"


def test_the_subcommand_takes_how_the_server_is_served(tmp_path, made, monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(app, "run", lambda settings: seen.append(settings) or 0)
    given = over_http(tmp_path, made)
    assert cli.main(["mcp", "--transport", "http", *words(given)]) == 0
    further = ["--allowed-host", "genie.example.org", "--allowed-host", "10.0.0.5:*"]
    further += ["--allowed-origin", "https://app.example.org"]
    served = ["--transport", "http", "--host", "0.0.0.0", "--port", "8123"]
    assert cli.main(["mcp", *served, *words(given), *further]) == 0
    assert cli.main(["mcp", "--transport", "stdio"]) == 0
    assert seen == [
        given,
        over_http(
            tmp_path,
            made,
            host="0.0.0.0",
            port=8123,
            allowed_hosts=("genie.example.org", "10.0.0.5:*"),
            allowed_origins=("https://app.example.org",),
        ),
        Settings(),
    ]
    assert capsys.readouterr() == ("", "")
    # left out, the server speaks on standard input and output, and the host and the port have their values
    args = cli.build_parser().parse_args(["mcp"])
    assert (args.transport, args.host, args.port) == ("stdio", "127.0.0.1", 8000)
    assert (args.allowed_hosts, args.allowed_origins) == (None, None)
    # what cannot stand ends the command before a server runs, and standard output stays empty
    for wrong, named in (
        (["--transport", "http"], "none of them is given"),
        (["--port", "0"], "is no whole number from 1 to 65535"),
        (["--host", ""], "is no address of a machine"),
        (["--allowed-host", "http://genie.example.org"], "a further host that a request may name"),
        (["--allowed-origin", "app.example.org"], "a further origin from which a request may come"),
    ):
        assert cli.main(["mcp", *wrong]) == 2
        captured = capsys.readouterr()
        assert captured.out == "" and captured.err.startswith("error: ") and named in captured.err
    assert len(seen) == 3
    # the command line knows the transports of the settings and no other
    with pytest.raises(SystemExit) as stopped:
        cli.main(["mcp", "--transport", "sse"])
    assert stopped.value.code == 2
    capsys.readouterr()
    with pytest.raises(SystemExit) as stopped:
        cli.main(["mcp", "--help"])
    told = capsys.readouterr().out
    assert stopped.value.code == 0 and "{" + ",".join(settings.TRANSPORTS) + "}" in told
    assert all(name in told for name in ("--host", "--port", "--allowed-host", "--allowed-origin"))


# ----------------------------------------------------------------------------- the command serves
def test_the_subcommand_serves_over_http_at_the_host_and_the_port(tmp_path, made, monkeypatch, capsys):
    served = []

    def run(self, transport="stdio", **options):
        served.append((transport, options))

    def stopped(self, transport="stdio", **options):
        raise KeyboardInterrupt

    monkeypatch.setattr(MCPServer, "run", run)
    given = over_http(tmp_path, made)
    assert cli.main(["mcp", "--transport", "http", *words(given), "--port", "8123"]) == 0
    further = ["--allowed-host", "10.0.0.5:*", "--allowed-origin", "https://app.example.org"]
    assert cli.main(["mcp", "--transport", "http", "--host", "0.0.0.0", *words(given), *further]) == 0
    # without the transport the same settings serve on standard input and output, where no token is checked
    assert cli.main(["mcp", *words(given)]) == 0
    assert served == [
        (
            "streamable-http",
            {
                "host": "127.0.0.1",
                "port": 8123,
                "streamable_http_path": ENDPOINT,
                "transport_security": TransportSecuritySettings(
                    enable_dns_rebinding_protection=True, allowed_hosts=HOSTS, allowed_origins=ORIGINS
                ),
            },
        ),
        (
            "streamable-http",
            {
                "host": "0.0.0.0",
                "port": 8000,
                "streamable_http_path": ENDPOINT,
                # on an address that other machines reach, the names of the machine itself are not taken
                "transport_security": TransportSecuritySettings(
                    enable_dns_rebinding_protection=True,
                    allowed_hosts=[HOSTS[0], "10.0.0.5:*"],
                    allowed_origins=[ORIGINS[0], "https://app.example.org"],
                ),
            },
        ),
        ("stdio", {}),
    ]
    # an operator stops the server with an interrupt from the keyboard, which is no error
    monkeypatch.setattr(MCPServer, "run", stopped)
    assert cli.main(["mcp", "--transport", "http", *words(given)]) == 0
    assert capsys.readouterr() == ("", "")


def test_what_cannot_be_served_ends_the_command_with_one_error_line(tmp_path, made, monkeypatch, capsys):
    served = []
    monkeypatch.setattr(MCPServer, "run", lambda self, transport="stdio", **options: served.append(transport))
    given = over_http(tmp_path, made)
    empty = tmp_path / "empty.json"
    empty.write_text("{}", encoding="utf-8")
    kept = ["--issuer", ISSUER, "--keys", str(given.keys)]
    for wrong, named in (
        # a key set that cannot stand is found when the server is made
        (["--issuer", ISSUER, "--resource", RESOURCE, "--keys", str(empty)], "is no JSON Web Key Set"),
        # an address that the SDK does not take as one
        ([*kept, "--resource", "http://127.0.0.1:port/mcp"], "cannot be read as an http or https address"),
        # an address whose path no client would send as it stands
        ([*kept, "--resource", "http://127.0.0.1:8000/{name}"], "has a path that the server cannot serve"),
        ([*kept, "--resource", "http://127.0.0.1:8000/a/../mcp"], "has a path that the server cannot serve"),
        ([*kept, "--resource", "http://127.0.0.1:8000//mcp"], "has a path that the server cannot serve"),
    ):
        assert cli.main(["mcp", "--transport", "http", *wrong]) == 2
        captured = capsys.readouterr()
        assert captured.out == "" and captured.err.startswith("error: ") and named in captured.err
        assert captured.err.count("\n") == 1
    assert served == []
    # over standard input and output no token is checked, so the key set is not read
    assert cli.main(["mcp", "--issuer", ISSUER, "--resource", RESOURCE, "--keys", str(empty)]) == 0
    assert served == ["stdio"]


# ----------------------------------------------------------------------------- the app
@pytest.mark.anyio
async def test_a_server_over_http_has_its_endpoint_and_tells_who_issues_its_tokens(tmp_path, made):
    given = over_http(tmp_path, made)
    assert [route.path for route in app.asgi(given).routes] == [ENDPOINT, KNOWN]
    # the SDK is told to hold a token to the scope to read and to the address of the server
    held = build(given).settings.auth
    assert held.required_scopes == [tokens.READ] and held.validate_token_resource is True
    assert build(dataclasses.replace(given, transport="stdio")).settings.auth is None
    async with serving(given) as client:
        # what a client needs to get a token is told to everyone, also under another name of the machine
        for headers in ({}, {"Host": "genie.example.org"}):
            told = await client.get(KNOWN, headers=headers)
            assert told.status_code == 200 and told.headers["content-type"] == "application/json"
            known = told.json()
            assert sorted(known) == [
                "authorization_servers",
                "bearer_methods_supported",
                "resource",
                "scopes_supported",
            ]
            assert known["resource"] == RESOURCE and known["bearer_methods_supported"] == ["header"]
            assert [issuer.rstrip("/") for issuer in known["authorization_servers"]] == [ISSUER]
            assert known["scopes_supported"] == [tokens.READ] == ["geniekit:read"]
    # the endpoint is at the path of the address of the server, and at / for an address without a path
    for address, paths in (
        ("https://genie.example.org/tools/geniekit", ["/tools/geniekit", KNOWN[:-4] + "/tools/geniekit"]),
        ("https://genie.example.org/mcp/", ["/mcp/", KNOWN + "/"]),
        ("https://genie.example.org", ["/", KNOWN[:-4]]),
    ):
        assert [route.path for route in app.asgi(over_http(tmp_path, made, resource=address)).routes] == paths
    # only a server over HTTP has such an app
    stdio = dataclasses.replace(given, transport="stdio")
    with pytest.raises(ValueError, match="a server has an ASGI app only where its transport is http"):
        app.asgi(stdio)
    # and a server over standard input and output is made without a token check, so its key set is not read
    given.keys.write_text("{}", encoding="utf-8")
    assert isinstance(build(stdio), MCPServer)
    with pytest.raises(ValueError, match="is no JSON Web Key Set"):
        build(given)


@pytest.mark.anyio
async def test_a_request_without_a_token_that_the_check_takes_is_refused_and_no_tool_runs(
    tmp_path, made, monkeypatch, caplog
):
    ran = []
    declared = metadata._declared_only
    monkeypatch.setattr(metadata, "_declared_only", lambda ctx, tool: ran.append(tool) or declared(ctx, tool))
    caplog.set_level(logging.WARNING, logger="httpx2")  # the client of the test logs each of its requests
    other = {"e1": ec.generate_private_key(ec.SECP256R1())}
    good = signed(made, scope=tokens.READ)
    refused = [
        None,
        "not a token",
        signed(made, exp=1, scope=tokens.READ),
        signed(made, aud="https://other.example/mcp", scope=tokens.READ),
        signed(made, aud=RESOURCE + "/", scope=tokens.READ),
        signed(made, iss="https://other.example", scope=tokens.READ),
        signed(other, scope=tokens.READ),
    ]
    sent = message(1, "tools/call", name="list_public_releases", arguments={"cohort": "crc"})
    async with serving(over_http(tmp_path, made)) as client:
        for token in refused:
            answer = await post(client, sent, token)
            assert answer.status_code == 401
            # the answer points at what the server tells about its tokens, and holds nothing else
            assert sorted(answer.headers) == ["content-length", "content-type", "www-authenticate"]
            assert answer.headers["www-authenticate"] == NO_TOKEN
            assert answer.json() == {"error": "invalid_token", "error_description": "Authentication required"}
        # a token is taken from its header alone: not as another kind of credential, not from the address
        basic = await post(client, sent, Authorization=f"Basic {good}")
        named = await client.post(f"{ENDPOINT}?access_token={good}", json=sent)
        assert (basic.status_code, named.status_code) == (401, 401)
        # any other request to the endpoint is refused as well
        assert (await client.get(ENDPOINT)).status_code == 401
        assert ran == []
        answer = await post(client, sent, good)
        assert answer.status_code == 200 and "www-authenticate" not in answer.headers
        (release,) = answer.json()["result"]["structuredContent"]["releases"]
        assert release["label"] == "CRC v2.0-public" and len(ran) == 1
    # nothing of a token is logged, whether it was taken or not
    assert all(token not in caplog.text for token in [*refused[1:], good])


@pytest.mark.anyio
async def test_a_token_needs_the_scope_to_read_to_reach_the_server(tmp_path, made, monkeypatch):
    ran = []
    declared = metadata._declared_only
    monkeypatch.setattr(metadata, "_declared_only", lambda ctx, tool: ran.append(tool) or declared(ctx, tool))
    sent = message(1, "tools/call", name="list_public_releases", arguments={"cohort": "crc"})
    async with serving(over_http(tmp_path, made)) as client:
        for scope in (None, "", "geniekit:tables geniekit:write", "geniekit:reads", "read"):
            answer = await post(client, sent, signed(made, scope=scope))
            assert answer.status_code == 403
            assert sorted(answer.headers) == ["content-length", "content-type", "www-authenticate"]
            assert answer.headers["www-authenticate"] == NO_SCOPE
            assert answer.json() == {
                "error": "insufficient_scope",
                "error_description": "Required scope: geniekit:read",
            }
        assert ran == []
        # the scope among others, in any place
        for scope in ("geniekit:read", "geniekit:write geniekit:read", " ".join(tokens.SCOPES)):
            assert (await post(client, sent, signed(made, scope=scope))).status_code == 200
        assert len(ran) == 3


@pytest.mark.anyio
async def test_a_client_with_a_token_reaches_everything_that_the_server_has(tmp_path, made):
    for name in ("ledgers", "out"):
        (tmp_path / name).mkdir()
    given = over_http(tmp_path, made, ledgers=tmp_path / "ledgers", limit=LIMIT, out=tmp_path / "out")
    web = app.asgi(given)
    token = signed(made, scope=tokens.READ)
    async with contextlib.AsyncExitStack() as stack:
        await stack.enter_async_context(web.router.lifespan_context(web))
        http = await stack.enter_async_context(
            httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=web), headers={"Authorization": f"Bearer {token}"}
            )
        )
        # the client of the SDK over HTTP, beside the one that the SDK connects to a server in memory
        over = await stack.enter_async_context(
            Client(streamable_http_client(RESOURCE, http_client=http), raise_exceptions=True)
        )
        inside = await stack.enter_async_context(Client(build(given), raise_exceptions=True))
        assert over.protocol_version == inside.protocol_version == "2026-07-28"
        assert over.instructions == inside.instructions == app.instructions(given)
        tools = (await over.list_tools()).tools
        assert tools == (await inside.list_tools()).tools
        assert len(tools) >= 12 and tools[-1].name == TOOL
        assert (await over.list_resources()).resources == (await inside.list_resources()).resources
        templates = (await over.list_resource_templates()).resource_templates
        assert templates == (await inside.list_resource_templates()).resource_templates
        assert (await over.list_prompts()).prompts == (await inside.list_prompts()).prompts
        # a tool, a resource and a prompt answer over HTTP as they do in memory
        asked = {"cohort": "crc"}
        called = await over.call_tool("list_public_releases", asked)
        assert called.is_error is False
        assert (
            called.structured_content
            == (await inside.call_tool("list_public_releases", asked)).structured_content
        )
        listed = await over.call_tool("list_cohorts", {})
        assert listed.structured_content == {"limit": LIMIT, "cohorts": []}
        read = await over.read_resource("geniekit://registry")
        assert read.contents == (await inside.read_resource("geniekit://registry")).contents
        variable = {"variable": "record_id"}
        prompted = await over.get_prompt("compare_variable", variable)
        assert prompted.messages == (await inside.get_prompt("compare_variable", variable)).messages


@pytest.mark.anyio
async def test_the_question_before_a_write_and_its_answer_are_two_requests_of_one_caller(tmp_path, made):
    out = tmp_path / "out"
    out.mkdir()
    able = {**META, "io.modelcontextprotocol/clientCapabilities": {"elicitation": {"form": {}}}}
    yes = {"action": "accept", "content": {"confirm": True}}
    one = signed(made, sub="one", scope=f"{tokens.READ} {tokens.WRITE}")
    later = signed(made, sub="one", scope=f"{tokens.READ} {tokens.WRITE}", exp=int(time.time()) + 120)
    two = signed(made, sub="two", scope=f"{tokens.READ} {tokens.WRITE}")
    assert one != later
    async with serving(over_http(tmp_path, made, out=out)) as client:
        first = await post(client, message(1, "tools/call", name=TOOL, arguments=ASKED, _meta=able), one)
        asked = first.json()["result"]
        assert first.status_code == 200 and asked["resultType"] == "input_required"
        ((key, put),) = asked["inputRequests"].items()
        assert put["params"]["message"] == question(out / MADE) and list(out.iterdir()) == []
        answer = {"inputResponses": {key: yes}, "requestState": asked["requestState"]}
        # the yes of another caller to this question does not count
        sent = message(2, "tools/call", name=TOOL, arguments=ASKED, _meta=able, **answer)
        other = await post(client, sent, two)
        assert other.status_code == 400 and "result" not in other.json()
        assert other.json()["error"]["code"] == INVALID_PARAMS and list(out.iterdir()) == []
        # the caller who was asked says yes in a second request, here with a later token
        sent = message(3, "tools/call", name=TOOL, arguments=ASKED, _meta=able, **answer)
        done = await post(client, sent, later)
        told = done.json()["result"]
        assert done.status_code == 200 and told["resultType"] == "complete"
        assert told.get("isError", False) is False and told["structuredContent"] == written(MADE, out / MADE)
    assert files_of(out / MADE) == by_hand(tmp_path / "by hand")
    assert [path.name for path in out.iterdir()] == [MADE]


@pytest.mark.anyio
async def test_a_request_is_taken_under_the_name_of_the_server_and_from_its_own_pages(tmp_path, made):
    sent = message(1, "tools/list")
    good = signed(made, scope=tokens.READ)
    async with serving(over_http(tmp_path, made)) as client:
        # a server that only its own machine reaches takes the names of that machine, with any port
        for host in ("127.0.0.1:8000", "localhost:8000", "[::1]:8123"):
            assert (await post(client, sent, good, Host=host)).status_code == 200
        for host in ("genie.example.org", "127.0.0.1", "127.0.0.1.example.org:8000"):
            answer = await post(client, sent, good, Host=host)
            assert (answer.status_code, answer.text) == (421, "Invalid Host header")
        # a page in a browser names its origin, and a client outside a browser names none
        for origin in ("http://127.0.0.1:8000", "http://localhost:3000"):
            assert (await post(client, sent, good, Origin=origin)).status_code == 200
        for origin in ("https://127.0.0.1:8000", "http://genie.example.org", "null"):
            answer = await post(client, sent, good, Origin=origin)
            assert (answer.status_code, answer.text) == (403, "Invalid Origin header")
        # the token is looked at first
        assert (await post(client, sent, Host="genie.example.org")).status_code == 401
    # a server for a group, behind a proxy that speaks https under the name of the address
    address = "https://genie.example.org/mcp"
    group = over_http(
        tmp_path,
        made,
        resource=address,
        host="0.0.0.0",
        allowed_hosts=["10.0.0.5:*"],
        allowed_origins=["https://app.example.org"],
    )
    good = signed(made, aud=address, scope=tokens.READ)
    async with serving(group, base="https://genie.example.org") as client:
        for host in ("genie.example.org", "genie.example.org:443", "10.0.0.5:8000"):
            assert (await post(client, sent, good, Host=host)).status_code == 200
        # the names of the machine itself are not taken where other machines reach the server
        for host in ("genie.example.org:8443", "127.0.0.1:8000", "localhost:8000", "10.0.0.6:8000"):
            assert (await post(client, sent, good, Host=host)).status_code == 421
        for origin in (
            "https://genie.example.org",
            "https://genie.example.org:443",
            "https://app.example.org",
        ):
            assert (await post(client, sent, good, Origin=origin)).status_code == 200
        for origin in ("http://genie.example.org", "http://localhost:3000", "https://app.example.org:8443"):
            assert (await post(client, sent, good, Origin=origin)).status_code == 403
        # a token for the address of the other server is not one for this server
        assert (await post(client, sent, signed(made, scope=tokens.READ))).status_code == 401

"""The table view of a server: the HTML document in which a host that shows MCP Apps shows a release.

What the server gives is called through the client that the SDK connects to a server object in memory, and
once over HTTP, where the server is driven as an ASGI app inside the test and no socket is opened. The
document itself is read as a text: the suite has no browser, so no test here runs its script. The tests pin
that the document loads nothing, in which words it speaks with its host, and that it is the same for every
server, so that what a view shows can only be the answer of a tool. The ledgers are those of the table tests,
under the name of a synthetic cohort. No release of real patients is read.
"""

from __future__ import annotations

import json
import logging
import re
from html.parser import HTMLParser

import pytest

import geniekit
from geniekit.aggregate import ledger

from .test_server_cohorts import COUNTED, MADE, answer, make, serving, strings
from .test_server_core import META
from .test_server_tables import BY_SEX_AND_STAGE, SERVED, by_hand, first, holding, with_age

pytest.importorskip("mcp", reason="the server needs the SDK that the extra mcp brings")
pytest.importorskip("scipy.optimize", reason="the audit solves integer programs with SciPy")

from cryptography.hazmat.primitives.asymmetric import ec
from mcp import Client, MCPError
from mcp.client import advertise
from mcp.server.apps import APP_MIME_TYPE, EXTENSION_ID, Apps
from mcp.types import INVALID_PARAMS

from geniekit.server import Settings, build, tokens, views

from .test_server_http import message, over_http, post
from .test_server_http import serving as driven
from .test_server_tokens import signed
from .test_server_writes import LIMIT

# what a tool that names the view says of it in its description
SAID = "A host that shows MCP Apps shows"

# what the host is asked for: a border around the view, no origin to load from and no permission
ASKED_OF_THE_HOST = {"ui": {"prefersBorder": True}}

# the words in which the view speaks with its host: what it sends, and what it takes
SENT = {"ui/initialize", "ui/notifications/initialized", "ui/notifications/size-changed"}
TAKEN = {
    "ui/notifications/tool-input",
    "ui/notifications/tool-result",
    "ui/notifications/tool-cancelled",
    "ui/notifications/host-context-changed",
    "ui/resource-teardown",
    "ping",
}

# a method of the protocol or of MCP Apps, where a script names one as a text
METHOD = re.compile(r'"((?:ui|notifications|tools|resources|prompts|completion|server)/[a-z/_-]+|ping)"')

# what a script would need in order to load something, to reach an address, to keep something or to run a text
REACHING = (
    "http:",
    "https:",
    "//",
    "url(",
    "@import",
    "@font-face",
    "fetch(",
    "XMLHttpRequest",
    "WebSocket",
    "EventSource",
    "sendBeacon",
    "import(",
    "Worker(",
    "Storage",
    "indexedDB",
    "cookie",
    "innerHTML",
    "outerHTML",
    "insertAdjacentHTML",
    "document.write",
    "eval(",
    "Function(",
    "window.open",
    "location",
)

# a request for a table of the cohort that is counted here whose audit fails, so that it enters nothing
FAILING = {
    "cohort": MADE,
    "rows": "sex",
    "columns": "stage_dx",
    "filters": {"institution": ["DFCI"]},
    "policy": "audited-rounding",
}
PASSING = {"cohort": MADE, "rows": "sex", "policy": "audited-suppression"}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(scope="module")
def made() -> dict:
    """The private key of the issuer under its key id, made once for the file."""
    return {"e1": ec.generate_private_key(ec.SECP256R1())}


class Elements(HTMLParser):
    """The elements of an HTML document in their order, with what is left open or closed out of turn."""

    EMPTY = ("meta",)

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.declared: list[str] = []
        self.seen: list[str] = []
        self.attributes: set[str] = set()
        self.open: list[str] = []
        self.wrong: list[str] = []

    def handle_decl(self, decl: str) -> None:
        self.declared.append(decl)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.seen.append(tag)
        self.attributes.update(name for name, _ in attrs)
        if tag not in self.EMPTY:
            self.open.append(tag)

    def handle_endtag(self, tag: str) -> None:
        if self.open and self.open[-1] == tag:
            self.open.pop()
        else:
            self.wrong.append(tag)


def heard(result) -> tuple[bool, list[dict], object]:
    """A tool result as a client holds it: whether it failed, its content, and its structured content."""
    content = [block.model_dump(mode="json") for block in result.content]
    return result.is_error, content, result.structured_content


async def shown(client) -> object:
    """The one content of the view, as a client reads it."""
    (content,) = (await client.read_resource(views.TABLE)).contents
    return content


# ----------------------------------------------------------------------------- what a server offers
@pytest.mark.anyio
async def test_a_server_with_ledgers_has_the_table_view(tmp_path):
    assert views.TABLE == "ui://geniekit/table.html" and views.PROTOCOL == "2026-01-26"
    assert views.SHOWN == {"ui": {"resourceUri": "ui://geniekit/table.html"}}
    assert (EXTENSION_ID, APP_MIME_TYPE) == ("io.modelcontextprotocol/ui", "text/html;profile=mcp-app")
    make(tmp_path, MADE)
    for limit, naming in ((None, ["get_audited_release"]), (LIMIT, ["get_audited_release", "request_table"])):
        async with serving(ledgers=tmp_path, limit=limit) as client:
            # the server says that it supports MCP Apps, and nothing else beyond the protocol
            assert client.server_capabilities.extensions == {EXTENSION_ID: {}}
            tools = (await client.list_tools()).tools
            # the tools that answer with the files of a release name the view, and no other tool names one
            assert {tool.name: tool.meta for tool in tools if tool.meta is not None} == dict.fromkeys(
                naming, views.SHOWN
            )
            # each of them says so in a paragraph of its description, and no other tool does
            for tool in tools:
                assert [SAID in part for part in tool.description.split("\n\n")].count(True) == (
                    tool.name in naming
                ), tool.name
            # the view follows the resource of the cohorts, and it is no template
            listed = (await client.list_resources()).resources
            assert [resource.uri for resource in listed][4:5] == ["ui://geniekit/table.html"] == [views.TABLE]
            view = listed[4]
            assert (view.name, view.mime_type) == ("table_view", "text/html;profile=mcp-app")
            assert view.title and view.title != view.name and view.description
            assert "\n" not in view.description and view.meta == ASKED_OF_THE_HOST
            templates = (await client.list_resource_templates()).resource_templates
            assert not any(each.uri_template.startswith("ui:") for each in templates)
            # a tool names no view that its server does not list and give
            for tool in tools:
                if tool.meta is not None:
                    address = tool.meta["ui"]["resourceUri"]
                    assert [resource.uri for resource in listed].count(address) == 1
                    (content,) = (await client.read_resource(address)).contents
                    assert content.text == views.DOCUMENT
    # what the two tools declare is one value of the module, and no server changed it
    assert views.SHOWN == {"ui": {"resourceUri": views.TABLE}}


@pytest.mark.anyio
async def test_a_server_without_ledgers_has_no_view(tmp_path):
    # without a ledger there is no release to show, and what is not set is not offered
    assert views.extensions(Settings()) == [] == views.extensions(Settings(out=tmp_path))
    for settings in ({}, {"out": tmp_path}):
        async with serving(**settings) as client:
            assert client.server_capabilities.extensions is None
            assert all(tool.meta is None for tool in (await client.list_tools()).tools)
            assert not any(SAID in tool.description for tool in (await client.list_tools()).tools)
            listed = (await client.list_resources()).resources
            assert not any(resource.uri.startswith("ui:") for resource in listed)
            with pytest.raises(MCPError) as refused:
                await client.read_resource(views.TABLE)
            assert refused.value.error.code == INVALID_PARAMS


def test_what_the_server_declares_adds_nothing_in_front_of_its_own_lists(tmp_path):
    (told,) = views.extensions(Settings(ledgers=tmp_path))
    assert isinstance(told, Apps) and told.identifier == EXTENSION_ID == "io.modelcontextprotocol/ui"
    # the SDK adds what an extension holds when the server object is made, in front of everything that the
    # package registers. This one holds nothing, so the places in the lists of a server are those of 6.3
    assert list(told.tools()) == [] and list(told.resources()) == [] and told.settings() == {}
    # every server gets one of its own
    assert views.extensions(Settings(ledgers=tmp_path))[0] is not told


# ----------------------------------------------------------------------------- the document
@pytest.mark.anyio
async def test_the_view_is_one_html_document_that_loads_nothing(tmp_path):
    make(tmp_path, MADE)
    async with serving(ledgers=tmp_path) as client:
        content = await shown(client)
    assert (content.uri, content.mime_type) == (views.TABLE, APP_MIME_TYPE)
    # the host reads what it is asked for where it reads the document
    assert content.meta == ASKED_OF_THE_HOST
    document = content.text
    assert document == views.DOCUMENT and document.isascii()
    assert document.startswith('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n')
    assert document.endswith("</script>\n</body>\n</html>\n")
    # read as HTML: one document, whose every element is closed where it was opened
    read = Elements()
    read.feed(document)
    read.close()
    assert read.declared == ["doctype html"] and read.open == [] and read.wrong == []
    assert read.seen == ["html", "head", "meta", "meta", "title", "style", "body", "main", "p", "script"]
    # no element takes an address, and no attribute holds one or a piece of script
    assert read.attributes == {"lang", "charset", "name", "content", "id", "class"}
    # its styles and its script name no address, and nothing by which a script loads, reaches, keeps or runs
    # anything
    for word in REACHING:
        assert word not in document, word
    # a cell reaches the page as text and never as HTML
    assert "textContent" in document and "createElement" in document
    # it tells its host which revision of MCP Apps it speaks and which version of the package it is
    assert f'protocolVersion: "{views.PROTOCOL}"' in document and views.PROTOCOL == "2026-01-26"
    assert f'version: "{geniekit.__version__}"' in document and "__" not in document


def test_the_view_speaks_with_its_host_alone_and_in_few_words():
    named = set(METHOD.findall(views.DOCUMENT))
    # it starts the exchange, says when it is ready and tells its size. It takes the arguments and the answer
    # of the call of a tool, the news that a call was stopped or that the look of the host changed, and the
    # two requests of a host that it answers
    assert named == SENT | TAKEN and not SENT & TAKEN
    # so it calls no tool, reads no resource, and puts nothing into the conversation or before the model
    for word in ("tools/call", "resources/read", "ui/message", "ui/update-model-context", "ui/open-link"):
        assert METHOD.fullmatch(f'"{word}"') and word not in views.DOCUMENT
    # it shows in the text of the conversation alone, and asks for no other way
    assert 'availableDisplayModes: ["inline"]' in views.DOCUMENT
    # what it says of a refused request are the three kinds of the server
    for kind in ("fail", "unsettled", "too_large"):
        assert re.search(rf'^    {kind}: "[A-Z][^"]+\.",?$', views.DOCUMENT, re.MULTILINE), kind


@pytest.mark.anyio
async def test_the_document_is_the_same_for_every_server_and_holds_nothing_of_a_ledger(tmp_path):
    folder = holding(tmp_path / "ledgers", first(), by_hand(), with_age())
    other = tmp_path / "other"
    make(other, MADE)
    read = []
    for ledgers, limit in ((tmp_path / "ledgers", None), (other, LIMIT)):
        async with serving(ledgers=ledgers, limit=limit) as client:
            read.append((await shown(client)).text)
    # one text, made when the package is imported: nothing of a server and nothing of a call is put into it
    assert read == [views.DOCUMENT, views.DOCUMENT]
    # so it holds no cohort, no key of a count and no number of patients
    state = ledger.read(folder)
    keys = {
        count
        for each in state.releases
        for table in each.tables.values()
        for count in table.counts
        if "|" in count
    }
    assert len(keys) == 18 and not any(key in views.DOCUMENT for key in keys)
    assert SERVED not in views.DOCUMENT and MADE not in views.DOCUMENT
    assert not COUNTED.search(views.DOCUMENT)


# ----------------------------------------------------------------------------- what the view is handed
@pytest.mark.anyio
async def test_every_client_gets_the_same_answer_whether_it_shows_views_or_not(tmp_path):
    ledgers = tmp_path / "ledgers"
    holding(ledgers, first(), by_hand(), with_age())
    make(ledgers, MADE)
    showing = advertise(EXTENSION_ID, {"mimeTypes": [APP_MIME_TYPE]})
    asked = [("get_audited_release", {"cohort": SERVED, "number": number}) for number in (1, 2, 3)]
    # a request that is refused, which enters nothing, and a release that the ledger does not hold
    asked += [("request_table", FAILING), ("get_audited_release", {"cohort": SERVED, "number": 9})]
    told, listed, entered = [], [], []
    for extensions in (None, [showing]):
        server = build(Settings(ledgers=ledgers, limit=LIMIT))
        async with Client(server, raise_exceptions=True, extensions=extensions) as client:
            results = [await client.call_tool(tool, arguments) for tool, arguments in asked]
            told.append([heard(result) for result in results])
            tools = (await client.list_tools()).tools
            resources = (await client.list_resources()).resources
            listed.append([each.model_dump(mode="json") for each in [*tools, *resources]])
            entered.append(await answer(client, "request_table", **PASSING))
    # the server does not look at what a client declared: one answer, one list of tools, one list of resources
    assert told[0] == told[1] and listed[0] == listed[1]
    # the answer is the release as its files, as a text and as structured content, also where a view shows it
    failed, content, structured = told[0][0]
    assert failed is False and [block["type"] for block in content] == ["text"]
    assert json.loads(content[0]["text"]) == structured
    assert structured["files"]["tables/sex_by_stage.csv"] == BY_SEX_AND_STAGE
    # a refusal and an error are answers in words as well
    assert told[0][3][0] is False and (told[0][3][2]["refusal"], told[0][3][2]["files"]) == ("fail", None)
    assert told[0][4][0] is True and told[0][4][2] is None
    assert told[0][4][1][0]["text"].endswith("has no release 9. Its releases have the numbers 1 to 3.")
    # an answered request enters a release for either client, and the two answers differ in its number alone
    assert [each["number"] for each in entered] == [1, 2]
    assert {**entered[0], "number": 2} == entered[1] and entered[0]["verdict"] == "pass"


@pytest.mark.anyio
async def test_a_client_of_an_earlier_revision_is_told_the_view_as_well(tmp_path):
    holding(tmp_path, first())
    server = build(Settings(ledgers=tmp_path))
    async with Client(server, raise_exceptions=True, mode="legacy") as client:
        assert client.protocol_version < "2026-07-28"
        named = {tool.name: tool.meta for tool in (await client.list_tools()).tools if tool.meta is not None}
        assert named == {"get_audited_release": views.SHOWN}
        content = await shown(client)
        assert (content.mime_type, content.text) == (APP_MIME_TYPE, views.DOCUMENT)
        told = await answer(client, "get_audited_release", cohort=SERVED, number=1)
        assert told["files"]["tables/sex_by_stage.csv"] == BY_SEX_AND_STAGE


# ----------------------------------------------------------------------------- over HTTP
@pytest.mark.anyio
async def test_the_view_is_reached_over_http_with_the_scope_to_read(tmp_path, made):
    ledgers = tmp_path / "ledgers"
    holding(ledgers, first())
    given = over_http(tmp_path, made, ledgers=ledgers)
    may_read, bare = signed(made, scope=tokens.READ), signed(made)
    asked = message(1, "resources/read", uri=views.TABLE)
    # a request that reads a resource names its address in a header as well
    named = {"Mcp-Name": views.TABLE}
    async with driven(given) as client:
        told = await post(client, asked, may_read, **named)
        assert told.status_code == 200
        (content,) = told.json()["result"]["contents"]
        assert content == {
            "uri": views.TABLE,
            "mimeType": "text/html;profile=mcp-app",
            "text": views.DOCUMENT,
            "_meta": ASKED_OF_THE_HOST,
        }
        # without a token, and with one that lacks the scope to read, the view is not given
        assert (await post(client, asked, **named)).status_code == 401
        refused = await post(client, asked, bare, **named)
        assert refused.status_code == 403 and views.TABLE not in refused.text
        # a caller that may read is told the capability, the tool that names the view, and the view
        discovered = (await post(client, message(2, "server/discover"), may_read)).json()["result"]
        assert discovered["capabilities"]["extensions"] == {EXTENSION_ID: {}}
        tools = (await post(client, message(3, "tools/list"), may_read)).json()["result"]["tools"]
        assert {tool["name"]: tool["_meta"] for tool in tools if "_meta" in tool} == {
            "get_audited_release": views.SHOWN
        }
        listed = (await post(client, message(4, "resources/list"), may_read)).json()["result"]["resources"]
        assert [each["mimeType"] for each in listed if each["uri"] == views.TABLE] == [APP_MIME_TYPE]
        # the answer that a view shows comes over HTTP as it comes in memory, for a client that shows views
        # as for any other
        call = {"name": "get_audited_release", "arguments": {"cohort": SERVED, "number": 1}}
        declared = {"extensions": {EXTENSION_ID: {"mimeTypes": [APP_MIME_TYPE]}}}
        able = {**META, "io.modelcontextprotocol/clientCapabilities": declared}
        answers = []
        for number, meta in ((5, META), (6, able)):
            answered = await post(client, message(number, "tools/call", **call, _meta=meta), may_read)
            assert answered.status_code == 200
            answers.append(answered.json()["result"])
        assert answers[0]["structuredContent"] == answers[1]["structuredContent"]
        assert answers[0]["content"] == answers[1]["content"]
        assert json.loads(answers[0]["content"][0]["text"]) == answers[0]["structuredContent"]
        assert answers[0]["structuredContent"]["files"]["tables/sex_by_stage.csv"] == BY_SEX_AND_STAGE


# ----------------------------------------------------------------------------- what is never passed on
@pytest.mark.anyio
async def test_nothing_about_the_view_tells_a_count_outside_the_files_of_a_release(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    folder = holding(tmp_path, first(), by_hand(), with_age())
    async with serving(ledgers=tmp_path) as client:
        # what the server says about the view: the tool that names it, the resource, and the document
        tools = (await client.list_tools()).tools
        listed = (await client.list_resources()).resources
        said: dict[str, object] = {
            "tools": [tool.model_dump(mode="json") for tool in tools if tool.meta is not None],
            "resources": [each.model_dump(mode="json") for each in listed if each.uri == views.TABLE],
            "view": (await shown(client)).model_dump(mode="json"),
        }
        answers = [
            await answer(client, "get_audited_release", cohort=SERVED, number=number) for number in (1, 2, 3)
        ]
    assert len(said["tools"]) == 1 and len(said["resources"]) == 1
    texts = list(strings(said))
    assert views.DOCUMENT in texts and not [text for text in texts if COUNTED.search(text)]
    # no key of a count, as the releases of the ledger state them
    state = ledger.read(folder)
    keys = {
        count
        for each in state.releases
        for table in each.tables.values()
        for count in table.counts
        if "|" in count
    }
    assert len(keys) == 18 and not any(count in text for count in keys for text in texts)
    # the counts are in the files of the answers, which is what a view shows, and the log of the server holds
    # no line of such a file and no key of a count for these calls
    lines = {
        line
        for told in answers
        for path, text in told["files"].items()
        if path.endswith(".csv")
        for line in text.splitlines()[1:]
    }
    assert "Female,[c],[c],51,280,394" in lines and len(lines) > 8
    assert not any(line in caplog.text for line in lines) and not any(key in caplog.text for key in keys)

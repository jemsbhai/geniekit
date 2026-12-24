"""The server object and how it is served.

:func:`build` makes the server for the settings of an operator, with every tool, resource and prompt that
these settings allow, and :func:`instructions` gives what such a server tells a client about itself.
:func:`run` serves it as its settings say. Over standard input and output a client starts the server as a
subprocess, and the two exchange one JSON-RPC message per line. Over HTTP the server listens at an address
of its machine, every message of a client is a request of its own, and no request is taken without an
access token that the server can check. The call of a tool that asks for a scope of its own is refused there
where the token lacks that scope. :func:`asgi` gives the server over HTTP as an ASGI app. A server whose
operator allows tasks holds the work of its tasks for as long as it serves.
"""

from __future__ import annotations

import contextlib
import re
from collections.abc import AsyncIterator, Callable, Sequence
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from mcp.server import MCPServer
from mcp.server.auth.routes import build_resource_metadata_url
from mcp.server.auth.settings import AuthSettings
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import AnyHttpUrl
from starlette.middleware import Middleware

from .._version import __version__
from . import cohorts, metadata, prompts, tables, tasks, tokens, views, writes
from .settings import _TOKENS, Settings

if TYPE_CHECKING:
    from starlette.applications import Starlette

__all__ = [
    "INSTRUCTIONS",
    "NAME",
    "WITH_LEDGERS",
    "WITH_LIMIT",
    "WITH_OUT",
    "WITH_TASKS",
    "asgi",
    "build",
    "instructions",
    "run",
]

#: The name under which the server presents itself to a client.
NAME = "geniekit"

#: What a client is told about the server as a whole. A host program may pass it on to its model.
INSTRUCTIONS = (
    "This server belongs to the Python package geniekit for the six public AACR Project GENIE BPC cohorts "
    "(NSCLC, CRC, BrCa, PANC, Prostate, BLADDER). Four of its tools answer from the metadata that the "
    "package ships, and no cohort is read for them. list_public_releases lists the public releases. "
    "lookup_variable shows how each cohort declares a variable, and list_variable_differences lists the "
    "variables that the cohorts do not declare alike. list_crosswalk_rules lists the rules by which the "
    "package harmonizes the cohorts. The same metadata can be read as resources: geniekit://registry, "
    "geniekit://dictionary and geniekit://crosswalk. summarize_synthetic_cohort says what a synthetic "
    "cohort is made of: the package generates such a cohort from a seed, and no patient in it is real."
)

#: What a server that has a folder of ledgers tells in addition.
WITH_LEDGERS = (
    "This server holds ledgers. A ledger keeps every release that was given out for a cohort, and a count "
    "of a cohort is told only in a release of its ledger. list_cohorts lists the cohorts that have a "
    "ledger, and describe_cohort gives the variables of one cohort with their levels and no count. "
    "list_audited_releases lists the releases that the ledger of a cohort holds, get_audited_release gives "
    "one of them as its files, and audit_cohort audits all of them together and gives the verdict. The "
    "same can be read as resources: geniekit://cohorts, and geniekit://cohorts/ followed by the name of a "
    "cohort. That address followed by /releases lists the releases of the cohort, and followed by "
    "/releases/ and a number it gives one release."
)

#: What a server that gives tables on demand tells in addition.
WITH_LIMIT = (
    "This server gives a table on demand. request_table counts one table of a cohort, makes its release "
    "with the policy that the request names, and audits that release together with everything that the "
    "ledger of the cohort holds. When the audit passes, the release enters the ledger and is the answer, "
    "as its files. Otherwise the request is refused, and the answer names the kind of the refusal and no "
    "count. A request may bring in a limited number of cells of a cohort, and list_cohorts tells that "
    "limit."
)

#: What a server that has a folder for written files tells in addition.
WITH_OUT = (
    "This server writes files. write_synthetic_cohort generates a synthetic cohort and writes its tables as "
    "CSV files into a new folder, below the folder that the operator set for written files. Before it "
    "writes, the server asks the user to confirm, and it writes only after a yes. The answer of the tool "
    "names the folder and tells no count."
)

#: What a server whose operator allows tasks tells in addition.
WITH_TASKS = (
    "This server can answer a long call with a task, which is an experimental part of it. A client that "
    "supports the Tasks extension of the protocol may get a handle in place of the answer of audit_cohort, "
    "and of request_table where the server has that tool, when the call is still in work after a moment. "
    "It asks for the state of the task under that handle until the task has ended, and finds the answer "
    "of the tool there. Such a call reports no progress, and a task tells no count."
)


# the addresses on which a server listens that only its own machine reaches, and the names under which
# that machine reaches itself, as a request names them
_ALONE = ("127.0.0.1", "localhost", "::1")
_OWN = ("127.0.0.1", "localhost", "[::1]")

# one part of the path of an address, as the server takes it
_PART = re.compile(r"[A-Za-z0-9._~-]+")


def instructions(settings: Settings | None = None) -> str:
    """What a server with these settings tells a client about itself."""
    settings = Settings() if settings is None else settings
    told = [INSTRUCTIONS]
    if settings.ledgers is not None:
        told.append(WITH_LEDGERS)
    if settings.limit is not None:
        told.append(WITH_LIMIT)
    if settings.out is not None:
        told.append(WITH_OUT)
    if settings.tasks is not None:
        told.append(WITH_TASKS)
    return " ".join(told)


def _shared(
    settings: Settings, held: Sequence[tasks.Tasks] = ()
) -> Callable[[MCPServer], contextlib.AbstractAsyncContextManager[Settings]]:
    """What the handlers of a server share while it serves: its settings.

    The SDK calls the function that is returned when the server starts to serve, and hands what it gives to
    every call, in its context. So a function that the SDK runs for a tool finds the settings of the server
    that was called, also where one process holds two servers. ``held`` are the tasks of the server, whose
    work is held from then on until the server stops serving.
    """

    @contextlib.asynccontextmanager
    async def serving(server: MCPServer) -> AsyncIterator[Settings]:
        async with contextlib.AsyncExitStack() as stack:
            for each in held:
                await stack.enter_async_context(each.running())
            yield settings

    return serving


def _address(given: str | None, words: str) -> AnyHttpUrl:
    """An address of the settings as the SDK holds it; a ValueError for one that the SDK does not take."""
    try:
        return AnyHttpUrl(given)
    except ValueError:
        raise ValueError(f"{words}, {given}, cannot be read as an http or https address") from None


def _checked(settings: Settings) -> dict[str, Any]:
    """What makes a server check a token on every request, as the SDK takes it for a server object.

    A server over HTTP gets the token check of its settings, and with it the address of the issuer and its
    own address, which the SDK tells a client that comes without a token, and the scope without which a
    token does not reach the server. A token is held to the address of the server by the check and by the
    SDK. A server over standard input and output gets none of this: no token is checked there, so a key
    set is not read for it either. A key set or an address that cannot stand raises a ValueError.
    """
    if settings.transport != "http":
        return {}
    return {
        "token_verifier": tokens.Verifier(settings),
        "auth": AuthSettings(
            issuer_url=_address(settings.issuer, _TOKENS["issuer"]),
            resource_server_url=_address(settings.resource, _TOKENS["resource"]),
            required_scopes=[tokens.READ],
            validate_token_resource=True,
        ),
    }


def _endpoint(settings: Settings) -> str:
    """The path at which a server over HTTP takes its requests: the path of its address, or / without one.

    So the address of the settings is the address that a client sends its requests to, letter for letter.
    A path that a client would not send as it stands raises a ValueError.
    """
    path = urlsplit(settings.resource or "").path or "/"
    parts = path.strip("/").split("/") if path.strip("/") else []
    plain = "//" not in path and all(_PART.fullmatch(part) and part not in (".", "..") for part in parts)
    if not plain:
        raise ValueError(
            f"{_TOKENS['resource']}, {settings.resource}, has a path that the server cannot serve: each part "
            "of a path is made of letters, digits and the signs - . _ ~, with one / between two parts"
        )
    return path


def _taken(settings: Settings) -> TransportSecuritySettings:
    """Which requests a server over HTTP takes, by the name that they call it and by where they come from.

    A request names the host that it was sent to. The server takes it under the name of its address, with
    the port of that address or, where that is the usual port of http or https, also without one. A server
    that listens on an address which only its own machine reaches also takes the names of that machine,
    with any port. A request that a page in a browser sends names the origin of that page: it is taken
    where that origin is the address of the server or, on such a server, one of its own machine. The
    settings ``allowed_hosts`` and ``allowed_origins`` add to the two lists. Any other request is refused
    before the server looks at it, so a page of another site cannot reach a server on the machine of its
    reader under a name of its own. A request that names no origin, as a client outside a browser sends
    it, is held to the host alone.
    """
    parts = urlsplit(settings.resource or "")
    scheme, name = parts.scheme.lower(), parts.hostname or ""
    name = f"[{name}]" if ":" in name else name
    usual = 443 if scheme == "https" else 80
    port = parts.port or usual
    hosts = [f"{name}:{port}"] + ([name] if port == usual else [])
    origins = [f"{scheme}://{host}" for host in hosts]
    if settings.host in _ALONE:
        hosts += [f"{own}:*" for own in _OWN]
        origins += [f"http://{own}:*" for own in _OWN]
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=list(dict.fromkeys([*hosts, *settings.allowed_hosts])),
        allowed_origins=list(dict.fromkeys([*origins, *settings.allowed_origins])),
    )


def _served(settings: Settings) -> dict[str, Any]:
    """How a server is served over HTTP, as the SDK takes it: everything but the port."""
    return {
        "host": settings.host,
        "streamable_http_path": _endpoint(settings),
        "transport_security": _taken(settings),
    }


class _Server(MCPServer):
    """The server object of the package: that of the SDK, with the scopes of the tools held over HTTP.

    The app that the SDK builds for a server over HTTP checks the token of every request and the scope to
    read. This class adds the check that holds the call of a tool to the scope of that tool
    (:class:`geniekit.server.tokens.Scoped`). The SDK serves the app that this method returns, so a server
    that is run and one that is driven as an ASGI app hold a request to the same.
    """

    def streamable_http_app(self, **options: Any) -> Starlette:
        web = super().streamable_http_app(**options)
        held = self.settings.auth
        if held is not None and held.resource_server_url is not None:
            told = str(build_resource_metadata_url(held.resource_server_url))
            # at the end of the list the check runs behind the two of the SDK that take the token of a request
            web.user_middleware.append(Middleware(tokens.Scoped, metadata=told))
        return web


def build(settings: Settings | None = None) -> MCPServer:
    """Make the server for ``settings``, or for no setting at all.

    Every call makes a new server object. Its tools, its resources and its prompts are added in a fixed
    order, so that two servers with the same settings list the same of each in the same order. What needs
    a setting is there only where the setting was given. A tool that writes comes after the tools that read
    and after the one that asks for a table. A server that has a folder of ledgers has the table view
    (:mod:`geniekit.server.views`), and it tells a client that it supports MCP Apps. A server whose operator
    allows tasks tells a client that it supports MCP Tasks (:mod:`geniekit.server.tasks`): it adds no tool
    and no resource for that, so the lists of a server stay as they are.

    A server whose transport is HTTP checks a token on every request that reaches it over HTTP, and a
    token needs the scope :data:`geniekit.server.tokens.READ` to reach it. The tools of
    :data:`geniekit.server.tokens.TOOLS` each need a scope of their own beside it. A key set of the issuer
    that cannot stand raises a ValueError here.
    """
    settings = Settings() if settings is None else settings
    held = tasks.extensions(settings)
    server = _Server(
        NAME,
        instructions=instructions(settings),
        version=__version__,
        lifespan=_shared(settings, held),
        extensions=[*views.extensions(settings), *held],
        middleware=[tasks.listening] if held else None,
        **_checked(settings),
    )
    metadata.register(server)
    served = cohorts.register(server, settings)
    if served is not None:
        tables.register(server, settings, served)
    writes.register(server, settings)
    prompts.register(server, served, settings)
    return server


def asgi(settings: Settings) -> Starlette:
    """Make the server for ``settings`` as an ASGI app, which is what :func:`run` serves over HTTP.

    The app takes the requests of the protocol at the path of the address of the server, each with an
    access token, and it tells at a second path, to anyone who asks, which issuer signs the tokens that it
    takes. One process serves the app: what a tool asks a user travels with a state that only the process
    which asked can read. Settings whose transport is not HTTP raise a ValueError, and so does what
    :func:`build` refuses.
    """
    if settings.transport != "http":
        raise ValueError("a server has an ASGI app only where its transport is http")
    return build(settings).streamable_http_app(**_served(settings))


def run(settings: Settings | None = None) -> int:
    """Serve as the settings say until the server is stopped, and return the exit code 0.

    Over standard input and output the server ends when the client closes them. Standard output carries the
    messages of the protocol and nothing else, and what the server logs goes to standard error. Over HTTP
    the server listens at the host and the port of its settings until its process is stopped, as an
    operator does with an interrupt from the keyboard. The web server that the SDK starts for it logs one
    line for each request, with the address of its sender, its first line and its status, and no header.
    What cannot be served raises a ValueError before anything is served: a key set of the issuer that
    cannot stand, and an address of the server whose path it cannot serve.
    """
    settings = Settings() if settings is None else settings
    server = build(settings)
    if settings.transport == "http":
        # an operator stops the server with an interrupt from the keyboard, which is no error
        with contextlib.suppress(KeyboardInterrupt):
            server.run(transport="streamable-http", port=settings.port, **_served(settings))
    else:
        server.run(transport="stdio")
    return 0

"""The table view of a server: one release of a ledger, shown as its tables.

A client program that shows MCP Apps can show the answer of a tool in a view of the server instead of as text
alone. The view is an HTML document that the server gives as a resource under an address that starts with
``ui://``. A tool names that address in what it declares about itself, the host of the client reads the
document once, shows it in a frame of its own that is closed off from the rest of the program, and hands it
the answer of every call of the tool. The server itself exchanges nothing with the view: what the view shows
is the answer that the tool gave, and every client receives that answer whether it shows views or not.

This server has one view. It shows a release as the ledger of a cohort holds it: what the log
``release.json`` declares, and each table and each file of statistics as its file prints it, cell by cell. The
tools that answer with the files of a release name the view (:data:`SHOWN`). The view counts nothing, works
nothing out and prints nothing that the files of the release do not hold, beside the cohort, the number and
the SHA-256 that come with them. For a request that was refused it shows the kind of the refusal and the
terms of the request, which hold no count.

The document is one text (:data:`DOCUMENT`) with its styles and its script inside it. It loads nothing: no
script, no style sheet, no image and no font from any address, and it opens no connection. It calls no tool
and reads no resource. To its host it says that it is there and how large it is, and nothing else. So the
server asks the host for no origin and for no permission of the browser.
"""

from __future__ import annotations

from mcp.server import MCPServer
from mcp.server.apps import APP_MIME_TYPE, Apps
from mcp.server.extension import Extension
from mcp.server.mcpserver.resources import TextResource

from .._version import __version__
from .settings import Settings

__all__ = ["DOCUMENT", "PROTOCOL", "SHOWN", "TABLE", "extensions", "register"]

#: The address of the view: a resource that holds the HTML document.
TABLE = "ui://geniekit/table.html"

#: What a tool declares about itself so that a host shows its answer in the view.
SHOWN = {"ui": {"resourceUri": TABLE}}

#: The revision of MCP Apps in which the view speaks with its host.
PROTOCOL = "2026-01-26"

_DOCUMENT = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Release of a ledger</title>
<style>
:root {
  color-scheme: light dark;
  --own-text: light-dark(#171717, #fafafa);
  --own-quiet: light-dark(#525252, #a3a3a3);
  --own-ground: light-dark(#ffffff, #171717);
  --own-head: light-dark(#f5f5f5, #262626);
  --own-line: light-dark(#d4d4d4, #404040);
}
body {
  margin: 0;
  padding: 12px 16px;
  color: var(--color-text-primary, var(--own-text));
  background: var(--color-background-primary, var(--own-ground));
  font-family: var(--font-sans, system-ui, sans-serif);
  font-size: var(--font-text-sm-size, 14px);
  line-height: var(--font-text-sm-line-height, 1.5);
}
h1 { margin: 0 0 8px; font-size: var(--font-heading-sm-size, 16px); }
h2 { margin: 16px 0 2px; font-size: var(--font-text-md-size, 15px); }
p { margin: 4px 0; }
dl { display: grid; grid-template-columns: max-content auto; gap: 2px 12px; margin: 4px 0 8px; }
dt { color: var(--color-text-secondary, var(--own-quiet)); }
dd { margin: 0; overflow-wrap: anywhere; }
.quiet { color: var(--color-text-secondary, var(--own-quiet)); }
.wide { overflow-x: auto; }
table { border-collapse: collapse; margin: 6px 0 4px; }
th, td {
  border: var(--border-width-regular, 1px) solid var(--color-border-primary, var(--own-line));
  padding: 3px 10px;
  text-align: right;
  white-space: nowrap;
}
th { background: var(--color-background-secondary, var(--own-head)); }
th:first-child { text-align: left; }
td.hidden { color: var(--color-text-secondary, var(--own-quiet)); }
</style>
</head>
<body>
<main id="view"><p class="quiet">Waiting for a release of a ledger.</p></main>
<script>
"use strict";
(function () {
  var host = window.parent;
  var view = document.getElementById("view");
  var waiting = {};
  var asked = 0;
  var ready = false;
  var size = "";
  var refusals = {
    fail: "The audit of its release together with everything that the ledger holds fails.",
    unsettled: "Its audit was not settled in the time that the operator of the server allows.",
    too_large: "It would bring in more cells of the cohort than the server allows for one request."
  };

  function send(message) {
    message.jsonrpc = "2.0";
    host.postMessage(message, "*");
  }

  function request(method, params) {
    asked += 1;
    var id = asked;
    return new Promise(function (resolve, reject) {
      waiting[id] = [resolve, reject];
      send({ id: id, method: method, params: params });
    });
  }

  function element(name, text, kind) {
    var made = document.createElement(name);
    if (text !== undefined && text !== null) { made.textContent = String(text); }
    if (kind) { made.className = kind; }
    return made;
  }

  function clear() {
    while (view.firstChild) { view.removeChild(view.firstChild); }
  }

  function say(words) {
    clear();
    view.appendChild(element("p", words, "quiet"));
  }

  function declared(list, name, value) {
    if (value === undefined || value === null || value === "") { return; }
    list.appendChild(element("dt", name));
    list.appendChild(element("dd", value));
  }

  function chosen(where) {
    return Object.keys(where || {}).map(function (variable) {
      return variable + ": " + [].concat(where[variable]).join(", ");
    }).join("; ");
  }

  /* the lines of a file as the package writes it: a field in quotes can hold a comma, a quote, a line feed */
  function lines(text) {
    var rows = [];
    var row = [];
    var field = "";
    var quoted = false;
    var sign;
    for (var at = 0; at < text.length; at += 1) {
      sign = text.charAt(at);
      if (quoted) {
        if (sign === '"' && text.charAt(at + 1) === '"') { field += sign; at += 1; }
        else if (sign === '"') { quoted = false; }
        else { field += sign; }
      }
      else if (sign === '"') { quoted = true; }
      else if (sign === ",") { row.push(field); field = ""; }
      else if (sign === "\n") { row.push(field); rows.push(row); row = []; field = ""; }
      else if (sign !== "\r") { field += sign; }
    }
    if (field !== "" || row.length) { row.push(field); rows.push(row); }
    return rows;
  }

  /* one file as a table: every cell is put into the page as text, as the file prints it */
  function table(text, marker) {
    var made = document.createElement("table");
    var head = document.createElement("thead");
    var body = document.createElement("tbody");
    lines(text).forEach(function (cells, at) {
      var line = document.createElement("tr");
      cells.forEach(function (cell, place) {
        var heading = at === 0 || place === 0;
        var one = element(heading ? "th" : "td", cell, !heading && cell === marker ? "hidden" : "");
        if (heading) { one.scope = at === 0 ? "col" : "row"; }
        line.appendChild(one);
      });
      (at === 0 ? head : body).appendChild(line);
    });
    made.appendChild(head);
    made.appendChild(body);
    var around = element("div", null, "wide");
    around.appendChild(made);
    return around;
  }

  function hidden(log) {
    var bounds = log.hidden || {};
    var words = "printed as " + log.marker;
    if (bounds.upper === undefined || bounds.upper === null) {
      return words + ", and at least " + bounds.lower;
    }
    return words + ", and from " + bounds.lower + " to " + bounds.upper;
  }

  function shown(log) {
    var rule = log.shown || {};
    if (rule.rule !== "rounded") { return rule.rule; }
    var words = "rounded to a multiple of " + rule.base + ", and hidden up to " + rule.limit;
    return rule.margins ? words + "; margins: " + rule.margins : words;
  }

  function release(told) {
    var files = told.files;
    var log = null;
    try { log = JSON.parse(files["release.json"]); } catch (error) { log = null; }
    if (!log || typeof log !== "object") { say("The answer holds no log of a release."); return; }
    var populations = log.populations || {};
    var tables = log.tables || {};
    var statistics = log.statistics || {};
    clear();
    view.appendChild(element("h1", "Release " + told.number + " of the ledger of " + told.cohort));
    var list = document.createElement("dl");
    declared(list, "Policy", log.policy);
    declared(list, "Threshold k", log.k);
    declared(list, "Unit", log.unit);
    declared(list, "A hidden count", hidden(log));
    declared(list, "A shown count", shown(log));
    declared(list, "SHA-256", told.sha256);
    view.appendChild(list);
    Object.keys(tables).forEach(function (name) {
      var layout = tables[name] || {};
      var counted = populations[layout.population] || {};
      var whole = populations[counted.subset_of] || {};
      var text = files["tables/" + name + ".csv"];
      if (typeof text !== "string") { return; }
      view.appendChild(element("h2", name));
      var about = document.createElement("dl");
      declared(about, "Rows", layout.rows);
      declared(about, "Columns", layout.columns);
      declared(about, "Population", counted.label);
      declared(about, "A part of", whole.label);
      declared(about, "Filter", chosen(counted.where));
      view.appendChild(about);
      view.appendChild(table(text, log.marker));
    });
    Object.keys(statistics).forEach(function (name) {
      var text = files["statistics/" + name + ".csv"];
      if (typeof text !== "string") { return; }
      view.appendChild(element("h2", name));
      view.appendChild(element("p", (statistics[name] || {}).label, "quiet"));
      view.appendChild(table(text, log.marker));
    });
  }

  function refused(told) {
    clear();
    view.appendChild(element("h1", "The request for a table was refused"));
    view.appendChild(element("p", refusals[told.refusal] || told.refusal));
    var list = document.createElement("dl");
    declared(list, "Cohort", told.cohort);
    declared(list, "Rows", told.rows);
    declared(list, "Columns", told.columns);
    declared(list, "Filter", chosen(told.filters));
    declared(list, "Policy", told.policy);
    declared(list, "Threshold k", told.threshold);
    view.appendChild(list);
  }

  function input(named) {
    if (named.number !== undefined) {
      say("Waiting for release " + named.number + " of the ledger of " + named.cohort + ".");
    }
    else if (named.cohort !== undefined) { say("Waiting for a table of " + named.cohort + "."); }
  }

  function result(given) {
    var told = given.structuredContent;
    var first = (given.content || [])[0] || {};
    if (given.isError) { say(first.text || "The server answered with an error."); }
    else if (told && told.files && typeof told.files === "object") { release(told); }
    else if (told && told.refusal) { refused(told); }
    else { say("The answer holds no release."); }
  }

  function context(given) {
    var root = document.documentElement;
    var variables = (given.styles || {}).variables || {};
    if (given.theme === "light" || given.theme === "dark") { root.style.colorScheme = given.theme; }
    Object.keys(variables).forEach(function (name) {
      if (name.indexOf("--") === 0 && typeof variables[name] === "string") {
        root.style.setProperty(name, variables[name]);
      }
    });
  }

  function measure() {
    if (!ready) { return; }
    var root = document.documentElement;
    var kept = root.style.height;
    root.style.height = "max-content";
    var height = Math.ceil(root.getBoundingClientRect().height);
    root.style.height = kept;
    var width = Math.ceil(window.innerWidth);
    if (width + "x" + height !== size) {
      size = width + "x" + height;
      send({ method: "ui/notifications/size-changed", params: { width: width, height: height } });
    }
  }

  window.addEventListener("message", function (event) {
    var message = event.data;
    if (event.source !== host || !message || message.jsonrpc !== "2.0") { return; }
    if (message.method === undefined) {
      var kept = waiting[message.id];
      if (!kept) { return; }
      delete waiting[message.id];
      if (message.error) { kept[1](message.error); } else { kept[0](message.result || {}); }
      return;
    }
    if (message.id !== undefined) {
      if (message.method === "ui/resource-teardown" || message.method === "ping") {
        send({ id: message.id, result: {} });
      }
      else { send({ id: message.id, error: { code: -32601, message: "Method not found" } }); }
      return;
    }
    var params = message.params || {};
    if (message.method === "ui/notifications/tool-input") { input(params.arguments || {}); }
    else if (message.method === "ui/notifications/tool-result") { result(params); }
    else if (message.method === "ui/notifications/tool-cancelled") { say("The call was stopped."); }
    else if (message.method === "ui/notifications/host-context-changed") { context(params); }
    measure();
  });

  if (window.ResizeObserver) {
    var watching = new ResizeObserver(measure);
    watching.observe(document.documentElement);
    watching.observe(document.body);
  }

  request("ui/initialize", {
    appInfo: { name: "geniekit table view", version: "__VERSION__" },
    appCapabilities: { availableDisplayModes: ["inline"] },
    protocolVersion: "__PROTOCOL__"
  }).then(function (told) {
    context(told.hostContext || {});
    send({ method: "ui/notifications/initialized", params: {} });
    ready = true;
    measure();
  }, function () {
    say("The host did not take this view.");
  });
}());
</script>
</body>
</html>
"""

#: The HTML document of the view, as the resource gives it.
DOCUMENT = _DOCUMENT.replace("__VERSION__", __version__).replace("__PROTOCOL__", PROTOCOL)


def extensions(settings: Settings) -> list[Extension]:
    """What a server with these settings says that it supports beyond the protocol itself.

    A server that has a folder of ledgers has the view, so it says that it supports MCP Apps. A server without
    ledgers gives no release and has no view, and it says nothing of the kind. The SDK takes this when the
    server object is made and at no later time.
    """
    return [Apps()] if settings.ledgers is not None else []


def register(server: MCPServer) -> None:
    """Add the view to ``server`` as a resource, under :data:`TABLE`.

    It is for a server that has a folder of ledgers, whose tools name the view (:data:`SHOWN`), and it comes
    after the tools and the resources of the tables. The host is asked for a border around the view, and
    for nothing else.
    """
    server.add_resource(
        TextResource(
            uri=TABLE,
            name="table_view",
            title="Table view: one release of a ledger",
            description=(
                "The view in which a host that shows MCP Apps shows one release of a ledger: what its log "
                "declares, and its tables as their files print them. It is an HTML document that loads "
                "nothing and calls no tool."
            ),
            mime_type=APP_MIME_TYPE,
            text=DOCUMENT,
            meta={"ui": {"prefersBorder": True}},
        )
    )

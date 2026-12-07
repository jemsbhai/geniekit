"""The core of the server: its settings, the first tool and the subcommand ``geniekit mcp``.

The tool is called through the client that the SDK connects to a server object in memory: no process is
started for it and no port is opened. The subcommand is also started once as a process, as a host program
starts it, and a scripted client writes the messages of the protocol to its standard input.

Everything here answers from the metadata that the package ships. No cohort is generated and no release
is read.
"""

from __future__ import annotations

import contextlib
import dataclasses
import inspect
import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

import pytest

import geniekit
from geniekit import cli, releases

pytest.importorskip("mcp", reason="the server needs the SDK that the extra mcp brings")

from mcp import Client

from geniekit.server import Settings, app, build, metadata

WAIT = 120  # seconds that a process of a test may take before the test gives up

# where the package under test is imported from, for the processes that the tests start
SOURCE = str(Path(geniekit.__file__).resolve().parents[1])

LABELS = ", ".join(releases.COHORTS)

# what every request of a scripted client carries: the revision of the protocol, and who asks
META = {
    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
    "io.modelcontextprotocol/clientInfo": {"name": "tests of geniekit", "version": "0"},
    "io.modelcontextprotocol/clientCapabilities": {},
}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
async def client():
    async with Client(build(), raise_exceptions=True) as connected:
        yield connected


def text_of(result) -> str:
    """The one text of a tool result."""
    (block,) = result.content
    return block.text


def request(number: int, method: str, **params: object) -> dict:
    """One request as it goes over the line, with its metadata in the message itself."""
    return {"jsonrpc": "2.0", "id": number, "method": method, "params": {**params, "_meta": META}}


# ----------------------------------------------------------------------------- the extra and the settings
def test_the_extra_brings_the_sdk_and_scipy():
    tomllib = pytest.importorskip("tomllib", reason="tomllib comes with Python 3.11")
    text = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    extras = tomllib.loads(text)["project"]["optional-dependencies"]
    # one range for the SDK and the range of the audited layer, with no Python floor of its own
    assert extras["mcp"] == ["mcp>=2.3.0,<3", "scipy>=1.10,<2"]
    assert "scipy>=1.10,<2" in extras["audit"]


def test_settings_are_given_by_name_and_fixed_once_made():
    settings = Settings()
    assert settings == Settings() and dataclasses.is_dataclass(settings)
    with pytest.raises(TypeError):
        Settings("stdio")
    with pytest.raises(TypeError):
        Settings(no_such_setting=1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        settings.no_such_setting = 1


# ----------------------------------------------------------------------------- the server
@pytest.mark.anyio
async def test_the_server_says_what_it_is(client):
    assert client.protocol_version == "2026-07-28"
    assert client.server_info.name == "geniekit" == app.NAME
    assert client.server_info.version == geniekit.__version__
    assert client.instructions == app.INSTRUCTIONS and "list_public_releases" in client.instructions
    assert client.server_capabilities.tools is not None


@pytest.mark.anyio
async def test_two_servers_list_the_same_tools_in_the_same_order(client):
    first = [tool.name for tool in (await client.list_tools()).tools]
    assert first[0] == "list_public_releases" and len(set(first)) == len(first)
    async with Client(build(Settings()), raise_exceptions=True) as other:
        assert [tool.name for tool in (await other.list_tools()).tools] == first


# ----------------------------------------------------------------------------- the public releases
@pytest.mark.anyio
async def test_the_tool_declares_what_it_takes_and_what_it_gives(client):
    (tool,) = [tool for tool in (await client.list_tools()).tools if tool.name == "list_public_releases"]
    assert tool.title and tool.title != tool.name
    # the description is the docstring of the tool, with each paragraph on one line
    paragraphs = inspect.getdoc(metadata.list_public_releases).split("\n\n")
    assert tool.description.split("\n\n") == [" ".join(paragraph.split()) for paragraph in paragraphs]
    # it changes nothing, and it answers from the files of the package alone
    assert tool.annotations.read_only_hint is True and tool.annotations.open_world_hint is False
    # the one argument can be left out, and it names the six cohorts
    assert list(tool.input_schema["properties"]) == ["cohort"] and "required" not in tool.input_schema
    assert all(
        cohort in tool.input_schema["properties"]["cohort"]["description"] for cohort in releases.COHORTS
    )
    # the answer is declared: the date of the registry and the releases
    assert tool.output_schema["required"] == ["registry_generated_on", "releases"]
    declared = tool.output_schema["$defs"]["PublicRelease"]
    assert declared["properties"]["n_patients"]["type"] == "integer"
    assert all("description" in field for field in declared["properties"].values())


@pytest.mark.anyio
async def test_the_public_releases_are_those_of_the_registry(client):
    result = await client.call_tool("list_public_releases", {})
    assert result.is_error is False
    answer = result.structured_content
    # the text for the model is the same answer as JSON
    assert json.loads(text_of(result)) == answer
    assert answer["registry_generated_on"] == releases.registry_generated_on()
    listed = answer["releases"]
    assert [release["cohort"] for release in listed] == list(releases.COHORTS)
    # by hand, from the registry: the published number of patients of each release, and one release in full
    assert [release["n_patients"] for release in listed] == [1846, 1485, 1130, 1109, 1116, 716]
    by_hand = {
        "cohort": "CRC",
        "version": "v2.0-public",
        "label": "CRC v2.0-public",
        "full_name": "Colorectal Cancer",
        "n_patients": 1485,
        "institutions": ["DFCI", "MSK", "VICC"],
        "schema_generation": 1,
        "release_folder": "syn30991637",
        "synapse_url": "https://www.synapse.org/Synapse:syn30991637",
        "cbioportal_study_id": "crc_public_genie_bpc",
        "cbioportal_url": "https://genie.cbioportal.org/study/summary?id=crc_public_genie_bpc",
        "clinical_tables": [
            "cancer_index",
            "cancer_non_index",
            "cpt",
            "imaging",
            "med_onc",
            "pathology",
            "patient",
            "regimen",
            "tumor_marker",
        ],
        "genomic_tables": ["cna", "cna_seg", "fusions", "gene_matrix", "mutations", "tmb"],
        "sources": dict(releases.get_release("CRC").sources),
    }
    assert {field: listed[1][field] for field in by_hand} == by_hand
    # every release, against the registry of the package
    for release, known in zip(listed, releases.list_releases(), strict=True):
        assert release["version"] == known.version and release["label"] == known.label
        assert release["n_patients"] == known.n_patients
        assert release["institutions"] == list(known.institutions)
        assert release["schema_generation"] == known.schema_generation
        assert release["release_folder"] == known.release_folder
        assert release["clinical_tables"] == sorted(known.clinical)
        assert release["genomic_tables"] == sorted(known.genomic)
        assert set(release["sources"]) == {"aacr_page", "data_guide_url", "variable_synopsis_url"}


@pytest.mark.anyio
async def test_one_cohort_is_named_as_the_package_takes_it(client):
    for name, cohort in [("CRC", "CRC"), ("crc", "CRC"), ("Breast Cancer", "BrCa"), (" bladder ", "BLADDER")]:
        result = await client.call_tool("list_public_releases", {"cohort": name})
        (release,) = result.structured_content["releases"]
        assert result.is_error is False and release["cohort"] == cohort
    # no cohort at all is the same as leaving the argument out
    everything = await client.call_tool("list_public_releases", {})
    result = await client.call_tool("list_public_releases", {"cohort": None})
    assert result.structured_content == everything.structured_content


@pytest.mark.anyio
async def test_an_unknown_cohort_is_refused_in_the_words_of_the_server(client):
    result = await client.call_tool("list_public_releases", {"cohort": "RENAL"})
    assert result.is_error is True and result.structured_content is None
    assert text_of(result).endswith(f"Unknown cohort 'RENAL'. The cohorts are {LABELS}.")
    # the message of the package for the same mistake is not passed on
    with pytest.raises(ValueError, match="expected one of"):
        releases.normalize_cohort("RENAL")
    assert "expected one of" not in text_of(result)
    # an argument of another type does not reach the tool
    result = await client.call_tool("list_public_releases", {"cohort": 7})
    assert result.is_error is True and "Unknown cohort" not in text_of(result)


# ----------------------------------------------------------------------------- the subcommand
def test_the_command_line_has_the_subcommand(capsys):
    args = cli.build_parser().parse_args(["mcp"])
    assert args.command == "mcp" and args.func is cli.cmd_mcp
    with pytest.raises(SystemExit) as stopped:
        cli.main(["mcp", "--help"])
    assert stopped.value.code == 0 and "Model Context Protocol" in capsys.readouterr().out
    with pytest.raises(SystemExit) as stopped:
        cli.main(["mcp", "--no-such-option"])
    assert stopped.value.code == 2


def test_the_command_line_does_not_import_the_server():
    listing = (
        "import sys; import geniekit.cli; "
        "found = [name for name in sys.modules if name.split('.')[0] == 'mcp']; "
        "found += [name for name in sys.modules if name.startswith('geniekit.server')]; "
        "print(sorted(found))"
    )
    done = subprocess.run(
        [sys.executable, "-c", listing],
        capture_output=True,
        text=True,
        timeout=WAIT,
        env={**os.environ, "PYTHONPATH": SOURCE},
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"


def test_without_the_sdk_the_subcommand_says_what_to_install(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "mcp", None)
    assert cli.main(["mcp"]) == 2
    captured = capsys.readouterr()
    assert "geniekit[mcp]" in captured.err and "not installed" in captured.err
    # standard output is the line of the protocol: nothing is written there
    assert captured.out == ""


def test_the_subcommand_runs_a_server_with_its_settings(monkeypatch):
    seen = []

    def run(settings):
        seen.append(settings)
        return 3

    monkeypatch.setattr(app, "run", run)
    # the exit code of the command is that of the run
    assert cli.main(["mcp"]) == 3
    assert seen == [Settings()]


def test_the_subcommand_serves_over_standard_input_and_output(tmp_path):
    lines: queue.Queue[bytes | None] = queue.Queue()

    def read(stream) -> None:
        for line in stream:
            lines.put(line)
        lines.put(None)  # the process closed its output

    def line_within(seconds: float) -> bytes | None:
        with contextlib.suppress(queue.Empty):
            return lines.get(timeout=seconds)
        return b""

    def ask(message: dict) -> dict:
        process.stdin.write((json.dumps(message) + "\n").encode("utf-8"))
        process.stdin.flush()
        line = line_within(WAIT)
        assert line, f"no answer to {message['method']}"
        return json.loads(line)

    # what the process logs goes to a file of the test, whatever pytest does with standard error
    with (tmp_path / "stderr.txt").open("wb") as errors:
        process = subprocess.Popen(
            [sys.executable, "-m", "geniekit.cli", "mcp"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errors,
            env={**os.environ, "PYTHONPATH": SOURCE},
        )
        threading.Thread(target=read, args=(process.stdout,), daemon=True).start()
        try:
            found = ask(request(1, "server/discover"))
            called = ask(request(2, "tools/call", name="list_public_releases", arguments={"cohort": "crc"}))
            # the client ends the server by closing its input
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
    # standard output carried the two answers and nothing else
    assert rest is None
    process.stdout.close()
    assert found["jsonrpc"] == "2.0" and found["id"] == 1
    assert "2026-07-28" in found["result"]["supportedVersions"]
    assert found["result"]["instructions"] == app.INSTRUCTIONS
    told = found["result"]["_meta"]["io.modelcontextprotocol/serverInfo"]
    assert told["name"] == "geniekit" and told["version"] == geniekit.__version__
    assert called["jsonrpc"] == "2.0" and called["id"] == 2
    (release,) = called["result"]["structuredContent"]["releases"]
    assert called["result"].get("isError", False) is False
    assert release["label"] == "CRC v2.0-public" and release["n_patients"] == 1485

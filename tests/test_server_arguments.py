"""An argument that a tool does not declare: every tool of a server refuses it.

The SDK leaves such an argument out and calls the tool without it, so a misspelled argument would be answered
as if it had not been given. Everything is called through the client that the SDK connects to a server object
in memory. The test takes the tools from the list of the server, whatever it holds, and the one ledger is made
in a folder of the test with ``geniekit ledger make``, under the name of a synthetic cohort. No release of
real patients is read.
"""

from __future__ import annotations

import pytest

from geniekit import synthetic
from geniekit.aggregate import ledger, model

from .test_server_cohorts import MADE, answer, make, never, refusal, serving

pytest.importorskip("mcp", reason="the server needs the SDK that the extra mcp brings")

from geniekit.server import cohorts, metadata

LIMIT = 2197  # cells, as the tests of a table on demand set it


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def taken(schema: dict) -> dict:
    """Arguments that a tool takes: a value for each argument that its input schema requires."""
    given = {}
    for name in schema.get("required", []):
        declared = schema["properties"][name]
        if "enum" in declared:
            given[name] = declared["enum"][0]
        elif declared["type"] == "integer":
            given[name] = declared.get("minimum", 1)
        else:
            assert declared["type"] == "string", f"the test has no value for the argument {name}"
            given[name] = "anything"
    return given


@pytest.mark.anyio
async def test_every_tool_refuses_an_argument_that_it_does_not_declare(tmp_path, monkeypatch):
    make(tmp_path, MADE)
    # a call that is refused reads no ledger, generates no cohort, counts nothing and enters nothing
    for module, name in (
        (ledger, "read"),
        (ledger, "files"),
        (ledger, "add"),
        (synthetic, "generate"),
        (model, "request"),
    ):
        monkeypatch.setattr(module, name, never)
    async with serving() as plain, serving(ledgers=tmp_path, limit=LIMIT) as client:
        fewer, tools = (await plain.list_tools()).tools, (await client.list_tools()).tools
        # by hand: five tools need no setting, five more need the ledgers, and one more the limit
        assert len(fewer) >= 5 and len(tools) >= 11
        for server, listed in ((plain, fewer), (client, tools)):
            for tool in listed:
                declared = list(tool.input_schema["properties"])
                # the context of a call is no argument of a tool
                assert "ctx" not in declared
                known = f"Its arguments are {', '.join(declared)}." if declared else "It takes no argument."
                for more in ("more", "ctx", "Cohort"):
                    given = {**taken(tool.input_schema), more: "anything"}
                    assert await refusal(server, tool.name, **given) == (
                        f"Error executing tool {tool.name}: The tool {tool.name} takes no argument {more!r}. "
                        f"{known}"
                    )
        # by hand, for a tool without arguments and for one with several
        assert await refusal(client, "list_cohorts", cohort=MADE) == (
            "Error executing tool list_cohorts: The tool list_cohorts takes no argument 'cohort'. It takes "
            "no argument."
        )
        assert await refusal(client, "list_audited_releases", cohort=MADE, number=1) == (
            "Error executing tool list_audited_releases: The tool list_audited_releases takes no argument "
            "'number'. Its arguments are cohort, limit, offset."
        )
        # a misspelled argument is not passed over: the same call with the name as the tool declares it is
        # answered, for one table of the data dictionary
        told = await answer(client, "lookup_variable", variable="record_id", table="patient")
        assert [each["table"] for each in told["tables"]] == ["patient"]
        assert len((await answer(client, "lookup_variable", variable="record_id"))["tables"]) > 1
        assert await refusal(client, "lookup_variable", variable="record_id", tabel="patient") == (
            "Error executing tool lookup_variable: The tool lookup_variable takes no argument 'tabel'. Its "
            "arguments are variable, table."
        )
        # what a tool declares is still checked first, in the words of the SDK
        result = await client.call_tool("describe_cohort", {"more": 1})
        assert result.is_error is True and "describe_cohortArguments" in result.content[0].text
    # a call from Python has no context: Python itself refuses an argument that a function does not take
    assert metadata.lookup_variable("record_id", "patient").variable == "record_id"
    assert cohorts.summarize_synthetic_cohort("crc").cohort == "CRC"
    with pytest.raises(TypeError):
        metadata.lookup_variable("record_id", tabel="patient")

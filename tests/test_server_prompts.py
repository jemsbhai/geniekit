"""The prompts of a server, and the completion of what a user fills in.

Everything is called through the client that the SDK connects to a server object in memory. A prompt is asked
for as a host program asks for it, with arguments that are texts, and a completion with the reference to a
prompt or to an address template. The ledgers are made in a folder of the test with ``geniekit ledger make``,
under the names of synthetic cohorts, and the releases of one of them are those of the ledger tests. No
release of real patients is read.
"""

from __future__ import annotations

import inspect
import re
import threading

import pytest

from geniekit import dictionary, releases, synthetic
from geniekit.aggregate import ledger

from .test_server_cohorts import (
    COUNTED,
    MADE,
    PUBLIC,
    answer,
    make,
    never,
    numbers,
    read,
    refusal,
    serving,
    strings,
)
from .test_server_tables import SERVED, by_hand, first, holding

pytest.importorskip("mcp", reason="the server needs the SDK that the extra mcp brings")

from mcp import MCPError
from mcp.types import INVALID_PARAMS, PromptReference, ResourceTemplateReference

from geniekit.server import cohorts, metadata, prompts, tables

PROMPTS = ["compare_variable", "explore_cohort", "ask_for_table"]

# the name of a tool in a text, by the words with which the tools of the server start
TOOL = re.compile(r"\b(?:list|lookup|describe|get|audit|request|summarize|write)_[a-z_]+\b")

# two variables and one filter of the synthetic colorectal cohorts, as their table of patients has them
TABLE = {"rows": "sex", "columns": "stage_dx", "filter_variable": "institution", "filter_level": "DFCI"}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def of(name: str) -> PromptReference:
    """The reference to a prompt, as a completion takes it."""
    return PromptReference(name=name)


def at(address: str) -> ResourceTemplateReference:
    """The reference to an address template, as a completion takes it."""
    return ResourceTemplateReference(uri=address)


async def text(client, name: str, **arguments: str) -> str:
    """The text of a prompt: one message, which goes into the conversation as the words of the user."""
    (message,) = (await client.get_prompt(name, arguments)).messages
    assert message.role == "user" and message.content.type == "text"
    return message.content.text


async def turned_down(client, name: str, **arguments: str) -> str:
    """The words with which a prompt refuses its arguments, under the error of the protocol for that."""
    with pytest.raises(MCPError) as stopped:
        await client.get_prompt(name, arguments)
    assert stopped.value.error.code == INVALID_PARAMS and stopped.value.error.data is None
    return stopped.value.error.message


async def completed(client, ref, argument: str, typed: str = "", **chosen: str) -> list[str]:
    """The names that a completion gives. Beside them it tells how many names start so, and no more."""
    done = (await client.complete(ref, {"name": argument, "value": typed}, chosen or None)).completion
    assert len(done.values) == min(done.total, prompts.MOST)
    assert done.has_more is (done.total > prompts.MOST)
    return done.values


async def unknown(client, ref, argument: str = "cohort") -> str:
    """The words with which a completion refuses a prompt or an address that the server does not have."""
    with pytest.raises(MCPError) as stopped:
        await client.complete(ref, {"name": argument, "value": ""})
    assert stopped.value.error.code == INVALID_PARAMS
    return stopped.value.error.message


# ----------------------------------------------------------------------------- what a server offers
@pytest.mark.anyio
async def test_every_server_offers_the_prompt_on_the_metadata():
    async with serving() as client:
        assert client.server_capabilities.prompts is not None
        assert client.server_capabilities.completions is not None
        listed = (await client.list_prompts()).prompts
        assert [prompt.name for prompt in listed][:1] == PROMPTS[:1] == list(prompts.PROMPTS[:1])
        # the prompts on a cohort need a folder of ledgers
        assert not set(PROMPTS[1:]) & {prompt.name for prompt in listed}
        prompt = listed[0]
        assert prompt.title and prompt.title != prompt.name
        # the description is the docstring of the prompt, with each paragraph on one line
        paragraphs = inspect.getdoc(prompts.compare_variable).split("\n\n")
        assert prompt.description.split("\n\n") == [" ".join(paragraph.split()) for paragraph in paragraphs]
        # a variable has to be named, and a table can be: one of those that the dictionary has
        assert [(each.name, each.required) for each in prompt.arguments] == [
            ("variable", True),
            ("table", False),
        ]
        assert all(each.description for each in prompt.arguments)
        assert all(table in prompt.arguments[1].description for table in dictionary.TABLES)


@pytest.mark.anyio
async def test_a_server_with_ledgers_offers_the_prompts_on_a_cohort(tmp_path):
    make(tmp_path, MADE)
    async with serving(ledgers=tmp_path) as client:
        listed = (await client.list_prompts()).prompts
        # the two prompts follow that on the metadata, in this order
        assert [prompt.name for prompt in listed][1:3] == PROMPTS[1:]
        assert [prompt.name for prompt in listed][:3] == list(prompts.PROMPTS)
        for prompt in listed[1:3]:
            assert prompt.title and prompt.title != prompt.name
            paragraphs = inspect.getdoc(getattr(prompts.Prompts, prompt.name)).split("\n\n")
            assert prompt.description.split("\n\n") == [" ".join(part.split()) for part in paragraphs]
            assert all(each.description for each in prompt.arguments)
        explore, table = listed[1:3]
        # a cohort has to be named; a table needs its rows, and its columns and its filter can be left out
        assert [(each.name, each.required) for each in explore.arguments] == [("cohort", True)]
        assert [(each.name, each.required) for each in table.arguments] == [
            ("cohort", True),
            ("rows", True),
            ("columns", False),
            ("filter_variable", False),
            ("filter_level", False),
        ]
        # two servers with the same settings list the same prompts in the same order
        async with serving(ledgers=tmp_path) as other:
            again = (await other.list_prompts()).prompts
            assert [prompt.name for prompt in again] == [prompt.name for prompt in listed]


def test_the_prompts_on_a_cohort_need_the_cohorts_of_a_server():
    held = prompts.Prompts()
    assert held.cohorts is None
    for asked in (lambda: held.explore_cohort(MADE), lambda: held.ask_for_table(MADE, "sex")):
        with pytest.raises(ValueError, match="no prompt on a cohort"):
            asked()


@pytest.mark.anyio
async def test_a_prompt_names_only_tools_that_the_server_has(tmp_path):
    make(tmp_path, MADE)
    async with serving(ledgers=tmp_path) as client:
        tools = {tool.name for tool in (await client.list_tools()).tools}
        texts = {
            "compare_variable": await text(
                client, "compare_variable", variable="naaccr_sex_code", table="patient"
            ),
            "explore_cohort": await text(client, "explore_cohort", cohort=MADE),
            "ask_for_table": await text(client, "ask_for_table", cohort=MADE, **TABLE),
        }
        named = {name: set(TOOL.findall(told)) for name, told in texts.items()}
        # by hand: the tools that each prompt sends a model to
        assert named == {
            "compare_variable": {"lookup_variable", "list_crosswalk_rules"},
            "explore_cohort": {"describe_cohort", "list_audited_releases", "get_audited_release"},
            "ask_for_table": {"list_audited_releases", "get_audited_release"},
        }
        assert all(found <= tools for found in named.values())
        # the prompt for a table names a table as the list of the releases declares one
        assert {"rows", "columns", "where"} <= set(tables.ListedTable.model_fields)
        asked = texts["ask_for_table"]
        assert "the rows sex and the columns stage_dx" in asked and "filter (where)" in asked


# ----------------------------------------------------------------------------- the prompt on a variable
@pytest.mark.anyio
async def test_the_prompt_on_a_variable_asks_the_metadata_tools():
    async with serving() as client:
        told = await text(client, "compare_variable", variable="naaccr_sex_code")
        paragraphs = told.split("\n\n")
        # by hand: the question, where the answer is to come from, and three steps
        assert paragraphs[0] == (
            "How do the AACR Project GENIE BPC cohorts declare the variable naaccr_sex_code, and how does "
            "geniekit harmonize it?"
        )
        assert paragraphs[1] == (
            "Answer from the metadata tools of this server. They read no cohort, so the answer holds no "
            "count of patients."
        )
        assert len(paragraphs) == 5 and [part[:3] for part in paragraphs[2:]] == ["1. ", "2. ", "3. "]
        assert paragraphs[2].startswith("1. Call lookup_variable for naaccr_sex_code. For each table that")
        assert paragraphs[3].startswith(
            "2. Call list_crosswalk_rules and pick the rules whose variables name naaccr_sex_code. Say what"
        )
        # a name is taken as lookup_variable takes it, and a table narrows the question
        narrowed = await text(client, "compare_variable", variable=" NAACCR_Sex_Code ", table="patient")
        parts = narrowed.split("\n\n")
        assert parts[0] == (
            "How do the AACR Project GENIE BPC cohorts declare the variable naaccr_sex_code in the table "
            "patient, and how does geniekit harmonize it?"
        )
        assert parts[2].startswith("1. Call lookup_variable for naaccr_sex_code with the table patient. For")
        assert parts[3].startswith("2. Call list_crosswalk_rules with the table patient and pick the rules")
        assert parts[1] == paragraphs[1] and parts[4] == paragraphs[4]
        # a table that is left empty is left out
        assert await text(client, "compare_variable", variable="naaccr_sex_code", table=" ") == told
        # the tools that the prompt names answer for its arguments
        looked = await answer(client, "lookup_variable", variable="naaccr_sex_code", table="patient")
        assert looked["variable"] == "naaccr_sex_code"
        assert (await answer(client, "list_crosswalk_rules", table="patient"))["rules"]


@pytest.mark.anyio
async def test_a_variable_or_a_table_that_does_not_exist_is_refused_in_the_words_of_the_server():
    async with serving() as client:
        # the words are those of the tool for the same mistake
        words = await turned_down(client, "compare_variable", variable="no_such_variable")
        assert words == "No cohort declares a variable 'no_such_variable'."
        assert (await refusal(client, "lookup_variable", variable="no_such_variable")).endswith(words)
        close = await turned_down(client, "compare_variable", variable="naaccr_sex_cod")
        assert close.startswith("No cohort declares a variable 'naaccr_sex_cod'. Close names: ")
        assert "naaccr_sex_code" in close.split("Close names: ")[1]
        words = await turned_down(client, "compare_variable", variable="naaccr_sex_code", table="cancer")
        assert (
            words == "The table 'cancer' declares no variable 'naaccr_sex_code'. It is declared in: patient."
        )
        # and those of the resource for a table that the dictionary does not have
        words = await turned_down(
            client, "compare_variable", variable="naaccr_sex_code", table="no_such_table"
        )
        assert words == f"Unknown table 'no_such_table'. The tables are {', '.join(dictionary.TABLES)}."
        with pytest.raises(MCPError) as refused:
            await client.read_resource("geniekit://dictionary/NSCLC/no_such_table")
        assert refused.value.error.message == words
        # a prompt that the server does not have, a prompt without its variable, and an argument that the
        # prompt does not take give no text
        for name, arguments in (
            ("no_such_prompt", {"variable": "naaccr_sex_code"}),
            ("compare_variable", {}),
            ("compare_variable", {"table": "patient"}),
            ("compare_variable", {"variable": "naaccr_sex_code", "cohort": "CRC"}),
        ):
            with pytest.raises(MCPError):
                await client.get_prompt(name, arguments)


# ----------------------------------------------------------------------------- the prompt on a cohort
@pytest.mark.anyio
async def test_the_prompt_on_a_cohort_asks_for_its_variables_and_for_what_its_ledger_holds(
    tmp_path, monkeypatch
):
    make(tmp_path, MADE)
    make(tmp_path, PUBLIC)
    monkeypatch.setattr(synthetic, "generate", never)  # the prompt builds no table of patients
    async with serving(ledgers=tmp_path) as client:
        told = await text(client, "explore_cohort", cohort=MADE)
        paragraphs = told.split("\n\n")
        # by hand: the question and three steps
        assert paragraphs[0] == f"What can I ask about the cohort {MADE} on this server?"
        assert len(paragraphs) == 4 and [part[:3] for part in paragraphs[1:]] == ["1. ", "2. ", "3. "]
        assert paragraphs[1].startswith(
            f"1. Call describe_cohort for {MADE}. Give its row variables, each with"
        )
        assert paragraphs[2].startswith(f"2. Call list_audited_releases for {MADE}, part by part where")
        assert paragraphs[3] == (
            "3. Apart from the published number of patients, neither answer holds a count, so give no other. "
            "This server tells a count of a cohort only in a release of its ledger, which "
            "get_audited_release gives. Do not estimate a count."
        )
        # a cohort that the server does not serve is refused in the words of its tools
        words = await turned_down(client, "explore_cohort", cohort="nothing")
        assert words == f"This server has no cohort 'nothing'. Its cohorts are {PUBLIC}, {MADE}."
        assert (await refusal(client, "describe_cohort", cohort="nothing")).endswith(words)
        words = await turned_down(client, "explore_cohort", cohort=PUBLIC)
        assert words == f"The cohort {PUBLIC} is not served. {cohorts.NO_RELEASES}"
        assert (await refusal(client, "describe_cohort", cohort=PUBLIC)).endswith(words)
        with pytest.raises(MCPError):
            await client.get_prompt("explore_cohort", {})


# ----------------------------------------------------------------------------- the prompt for a table
@pytest.mark.anyio
async def test_the_prompt_for_a_table_leads_to_the_audited_releases_and_to_nothing_else(tmp_path):
    make(tmp_path, MADE)
    async with serving(ledgers=tmp_path) as client:
        one_way = await text(client, "ask_for_table", cohort=MADE, rows="sex")
        paragraphs = one_way.split("\n\n")
        # by hand: the request, where the answer is to come from, and four steps
        assert len(paragraphs) == 6 and [part[:3] for part in paragraphs[2:]] == ["1. ", "2. ", "3. ", "4. "]
        assert paragraphs[0] == f"Show me a table of the cohort {MADE}: sex, for all patients."
        assert paragraphs[1] == (
            "This server tells a count of a cohort only in a release of its ledger. Answer from the audited "
            "releases of that ledger and from nothing else."
        )
        assert paragraphs[2] == (
            f"1. Call list_audited_releases for {MADE}, part by part where the ledger holds more releases "
            "than one answer lists. Look for a table with the rows sex and no columns that counts the whole "
            "cohort, so that its filter (where) is empty."
        )
        assert paragraphs[3].startswith(
            f"2. If a release holds the table, call get_audited_release for {MADE} with the number of that "
            "release. Read the log release.json first:"
        )
        assert paragraphs[3].endswith("with the number and the SHA-256 of the release.")
        assert paragraphs[4] == (
            "3. Give a count only as a file of a release prints it. Leave a hidden count hidden, and do not "
            "estimate a count."
        )
        assert paragraphs[5] == (
            "4. If no release of the ledger holds the table, say so. This server gives no table that its "
            "ledger does not hold."
        )
        # two variables and a filter change the request and what is looked for, and nothing else
        two_way = (await text(client, "ask_for_table", cohort=MADE, **TABLE)).split("\n\n")
        assert two_way[0] == (
            f"Show me a table of the cohort {MADE}: sex by stage_dx, for the patients whose institution is "
            "DFCI."
        )
        assert two_way[2] == (
            f"1. Call list_audited_releases for {MADE}, part by part where the ledger holds more releases "
            "than one answer lists. Look for a table with the rows sex and the columns stage_dx that counts "
            "the part of the cohort whose filter (where) holds institution with the one level DFCI and "
            "nothing else. A table that has the two variables the other way round holds the same counts."
        )
        assert two_way[1] == paragraphs[1] and two_way[3:] == paragraphs[3:]
        # what is left empty is left out
        empty = {"columns": "", "filter_variable": " ", "filter_level": ""}
        assert await text(client, "ask_for_table", cohort=MADE, rows="sex", **empty) == one_way


@pytest.mark.anyio
async def test_a_table_of_what_a_cohort_does_not_have_is_refused_in_the_words_of_the_server(tmp_path):
    make(tmp_path, MADE)
    make(tmp_path, PUBLIC)
    async with serving(ledgers=tmp_path) as client:
        described = await answer(client, "describe_cohort", cohort=MADE)
        names = ", ".join(variable["name"] for variable in described["variables"])
        # a variable that is no row variable of the cohort, in any of its three places
        for wrong in (
            {"rows": "sx"},
            {"rows": "sex", "columns": "sx"},
            {"rows": "sex", "filter_variable": "sx", "filter_level": "Male"},
        ):
            words = await turned_down(client, "ask_for_table", cohort=MADE, **wrong)
            assert words == f"The cohort {MADE} has no row variable 'sx'. Its row variables are {names}."
        # the identifier of a patient is a column of the table of patients and no row variable
        words = await turned_down(client, "ask_for_table", cohort=MADE, rows="record_id")
        assert words.startswith(f"The cohort {MADE} has no row variable 'record_id'.")
        words = await turned_down(client, "ask_for_table", cohort=MADE, rows="sex", columns="sex")
        assert (
            words
            == "A table has two different variables, and sex was given for its rows and for its columns."
        )
        # a filter is a variable with one of its levels
        for half in ({"filter_variable": "institution"}, {"filter_level": "DFCI"}):
            words = await turned_down(client, "ask_for_table", cohort=MADE, rows="sex", **half)
            assert words == "A filter has a variable and a level, and one of the two was left out."
        for classifying in ({"rows": "sex"}, {"rows": "institution", "columns": "sex"}):
            chosen = {**classifying, "filter_variable": "sex", "filter_level": "Male"}
            words = await turned_down(client, "ask_for_table", cohort=MADE, **chosen)
            assert words == "The variable sex classifies the table, so it cannot be its filter as well."
        chosen = {"rows": "sex", "filter_variable": "institution", "filter_level": "dfci"}
        words = await turned_down(client, "ask_for_table", cohort=MADE, **chosen)
        assert words == (
            f"The variable institution of the cohort {MADE} has no level 'dfci'. Its levels are DFCI, MSK, "
            "VICC."
        )
        # a cohort that the server does not serve, in the words of its tools
        words = await turned_down(client, "ask_for_table", cohort="nothing", rows="sex")
        assert words == f"This server has no cohort 'nothing'. Its cohorts are {PUBLIC}, {MADE}."
        words = await turned_down(client, "ask_for_table", cohort=PUBLIC, rows="sex")
        assert words == f"The cohort {PUBLIC} is not served. {cohorts.NO_RELEASES}"
        # a table without its rows gives no text
        with pytest.raises(MCPError):
            await client.get_prompt("ask_for_table", {"cohort": MADE})


# ----------------------------------------------------------------------------- completion on the metadata
@pytest.mark.anyio
async def test_completion_gives_the_cohorts_the_tables_and_the_variables_of_the_metadata():
    async with serving() as client:
        address = at(metadata.DICTIONARY_TABLE)
        # the six cohorts, and those that start with what was typed, in either case
        assert await completed(client, address, "cohort") == list(releases.COHORTS)
        assert await completed(client, address, "cohort", "b") == ["BrCa", "BLADDER"]
        assert await completed(client, address, "cohort", "x") == []
        # the tables of the dictionary: all of them, or those of a chosen cohort. By hand: the lung cohort
        # declares no table of tumor markers and none of radiation
        assert await completed(client, address, "table") == list(dictionary.TABLES)
        lung = ["patient", "cancer", "regimen", "imaging", "pathology", "med_onc", "cpt"]
        assert await completed(client, address, "table", cohort="nsclc") == lung
        assert await completed(client, address, "table", "P", cohort="NSCLC") == ["patient", "pathology"]
        assert await completed(client, address, "table", cohort="RENAL") == list(dictionary.TABLES)
        # an address that completion fills in is one that the resource answers
        for table in lung:
            assert (await read(client, f"geniekit://dictionary/NSCLC/{table}"))["table"] == table
        # the variables of the dictionary by the alphabet, a hundred at a time
        prompt = of("compare_variable")
        frame = dictionary.load().frame
        declared = sorted(frame["variable"].unique())
        done = (await client.complete(prompt, {"name": "variable", "value": ""})).completion
        assert (
            (len(done.values), done.total, done.has_more)
            == (100, 1067, True)
            == (prompts.MOST, len(declared), True)
        )
        assert done.values == declared[:100] and done.values[0] == "age_death_yrs"
        assert await completed(client, prompt, "variable", "NAACCR_S") == [
            "naaccr_seer_sum_stage",
            "naaccr_sex_code",
        ]
        assert await completed(client, prompt, "variable", "no_such") == []
        # of a chosen table, its variables alone
        markers = sorted(frame[frame["table"] == "tumor_marker"]["variable"].unique())
        assert await completed(client, prompt, "variable", table="tumor_marker") == markers
        assert await completed(client, prompt, "variable", "dx_tm", table="tumor_marker") == [
            "dx_tm_days",
            "dx_tm_mos",
            "dx_tm_yrs",
        ]
        assert await completed(client, prompt, "variable", "naaccr_sex", table="tumor_marker") == []
        # the tables that declare a chosen variable, and all of them where none is chosen
        assert await completed(client, prompt, "table") == list(dictionary.TABLES)
        assert await completed(client, prompt, "table", variable=" NAACCR_Sex_Code ") == ["patient"]
        assert await completed(client, prompt, "table", variable="no_such_variable") == list(
            dictionary.TABLES
        )


# ----------------------------------------------------------------------------- completion on the cohorts
@pytest.mark.anyio
async def test_completion_gives_the_cohorts_that_a_server_serves_and_the_numbers_of_their_releases(
    tmp_path, monkeypatch
):
    holding(tmp_path, first(), by_hand())
    make(tmp_path, MADE)
    make(tmp_path, PUBLIC)  # a ledger that is listed and not served
    monkeypatch.setattr(synthetic, "generate", never)  # a name or a number needs no table of patients
    async with serving(ledgers=tmp_path) as client:
        served = [MADE, SERVED]
        told = (await answer(client, "list_cohorts"))["cohorts"]
        assert [each["cohort"] for each in told if each["served"]] == served
        assert [each["cohort"] for each in told] == [PUBLIC, *served]
        places = [of("explore_cohort"), of("ask_for_table")]
        places += [at(cohorts.COHORT), at(tables.RELEASES), at(tables.RELEASE)]
        for place in places:
            assert await completed(client, place, "cohort") == served
            assert await completed(client, place, "cohort", "SYNTHETIC_crc_7") == [SERVED]
            assert await completed(client, place, "cohort", "CRC") == []
        # the numbers of the releases that a ledger holds
        address = at(tables.RELEASE)
        assert await completed(client, address, "number", cohort=SERVED) == ["1", "2"]
        assert await completed(client, address, "number", "2", cohort=SERVED) == ["2"]
        assert await completed(client, address, "number", "3", cohort=SERVED) == []
        for number in ("1", "2"):
            given = await read(client, f"geniekit://cohorts/{SERVED}/releases/{number}")
            assert given["number"] == int(number)
        # a ledger without a release has no number, and neither has a cohort that is not chosen or not served
        for chosen in ({"cohort": MADE}, {}, {"cohort": PUBLIC}, {"cohort": "nothing"}):
            assert await completed(client, address, "number", **chosen) == []


@pytest.mark.anyio
async def test_completion_gives_the_row_variables_of_a_cohort_and_their_levels(tmp_path, monkeypatch):
    make(tmp_path, MADE)
    make(tmp_path, PUBLIC)
    generated = []
    generate = synthetic.generate

    def counted(*given, **options):
        generated.append((given, options))
        return generate(*given, **options)

    monkeypatch.setattr(synthetic, "generate", counted)
    async with serving(ledgers=tmp_path) as client:
        table = of("ask_for_table")
        places = ("rows", "columns", "filter_variable", "filter_level")
        # nothing is told before a cohort is chosen, and nothing of a cohort that is not served
        for chosen in ({}, {"cohort": PUBLIC}, {"cohort": "nothing"}):
            for place in places:
                assert await completed(client, table, place, filter_variable="sex", **chosen) == []
        assert generated == []
        # the row variables in the order of the columns, as describe_cohort gives them
        rows = await completed(client, table, "rows", cohort=MADE)
        described = await answer(client, "describe_cohort", cohort=MADE)
        levels = {variable["name"]: variable["levels"] for variable in described["variables"]}
        assert rows == list(levels) and len(rows) > 10
        assert rows[:4] == ["institution", "sex", "race_ethnicity", "stage_dx"]  # by hand
        assert await completed(client, table, "rows", "S", cohort=MADE) == ["sex", "stage_dx"]
        # a variable that has its place in the table is not offered for another
        assert await completed(client, table, "columns", cohort=MADE, rows="sex") == [
            name for name in rows if name != "sex"
        ]
        chosen = {"cohort": MADE, "columns": "sex", "filter_variable": "institution"}
        assert await completed(client, table, "rows", **chosen) == rows[2:]
        chosen = {"cohort": MADE, "rows": "sex", "columns": "institution"}
        assert await completed(client, table, "filter_variable", "s", **chosen) == ["stage_dx"]
        assert await completed(client, table, "filter_variable", "i", **chosen) == [
            "index_days",
            "index_source",
        ]
        # the levels of the variable of a filter, in the order of a release
        chosen = {"cohort": MADE, "filter_variable": "institution"}
        assert await completed(client, table, "filter_level", **chosen) == ["DFCI", "MSK", "VICC"]
        assert await completed(client, table, "filter_level", "m", **chosen) == ["MSK"]
        for name in rows:
            assert (
                await completed(client, table, "filter_level", cohort=MADE, filter_variable=name)
                == levels[name]
            )
        # no level without its variable, and none of a column that is no row variable
        assert await completed(client, table, "filter_level", cohort=MADE) == []
        assert await completed(client, table, "filter_level", cohort=MADE, filter_variable="record_id") == []
        # the cohort was generated once, from its name
        assert generated == [(("CRC",), {"n_patients": 60, "seed": 3})]
        # what completion fills in is what the prompt takes
        told = await text(client, "ask_for_table", cohort=MADE, **TABLE)
        assert told.startswith(
            f"Show me a table of the cohort {MADE}: sex by stage_dx, for the patients whose"
        )
        assert generated == [(("CRC",), {"n_patients": 60, "seed": 3})]


@pytest.mark.anyio
async def test_completion_answers_for_every_argument_and_every_placeholder(tmp_path):
    holding(tmp_path, first())
    make(tmp_path, MADE)
    chosen = {"cohort": MADE, "variable": "naaccr_sex_code", "table": "patient", **TABLE}

    def others(name: str) -> dict[str, str]:
        """What a user has filled in beside one argument; the ledger with a release is that of SERVED."""
        rest = {other: value for other, value in chosen.items() if other != name}
        return {**rest, "cohort": SERVED} if name == "number" else rest

    async with serving(ledgers=tmp_path) as client:
        asked = []
        for prompt in (await client.list_prompts()).prompts:
            for argument in prompt.arguments:
                asked.append((prompt.name, argument.name))
                assert await completed(client, of(prompt.name), argument.name, **others(argument.name)), (
                    asked[-1]
                )
        for template in (await client.list_resource_templates()).resource_templates:
            for placeholder in re.findall(r"\{(\w+)\}", template.uri_template):
                asked.append((template.uri_template, placeholder))
                names = await completed(client, at(template.uri_template), placeholder, **others(placeholder))
                assert names, asked[-1]
        # by hand: 2, 1 and 5 arguments of the three prompts, and 2, 1, 1 and 2 placeholders of the four
        # addresses
        assert len(asked) == 14 == len(set(asked))


@pytest.mark.anyio
async def test_completion_refuses_a_prompt_or_an_address_that_the_server_does_not_have(tmp_path):
    make(tmp_path, MADE)
    async with serving() as client:
        # without ledgers a server has neither the prompts on a cohort nor the addresses of the cohorts
        for name in ("no_such_prompt", "explore_cohort", "ask_for_table"):
            words = await unknown(client, of(name))
            assert words == f"This server has no prompt {name!r}. Its prompts are compare_variable."
        for address in (
            cohorts.COHORT,
            tables.RELEASE,
            "geniekit://registry",
            "geniekit://dictionary/CRC/{table}",
        ):
            words = await unknown(client, at(address))
            assert words == (
                f"This server has no address template {address!r}. Its address templates are "
                "geniekit://dictionary/{cohort}/{table}."
            )
    async with serving(ledgers=tmp_path) as client:
        words = await unknown(client, of("no_such_prompt"))
        assert words == f"This server has no prompt 'no_such_prompt'. Its prompts are {', '.join(PROMPTS)}."
        # the addresses that completion knows are those that the server lists, in their order
        templates = [
            each.uri_template for each in (await client.list_resource_templates()).resource_templates
        ]
        words = await unknown(client, at("geniekit://nothing/{name}"), "name")
        assert words == (
            "This server has no address template 'geniekit://nothing/{name}'. Its address templates are "
            f"{', '.join(templates)}."
        )
        # an argument that a prompt does not have, and a placeholder that an address does not have, have no
        # list
        assert await completed(client, of("ask_for_table"), "no_such_argument") == []
        assert await completed(client, at(cohorts.COHORT), "number", cohort=MADE) == []


@pytest.mark.anyio
async def test_the_names_of_a_completion_are_looked_up_in_a_worker_thread(tmp_path, monkeypatch):
    make(tmp_path, MADE)
    seen = []
    names = prompts.Prompts._names

    def watched(self, chosen):
        seen.append(threading.get_ident())
        return names(self, chosen)

    monkeypatch.setattr(prompts.Prompts, "_names", watched)
    async with serving(ledgers=tmp_path) as client:
        assert await completed(client, of("explore_cohort"), "cohort") == [MADE]
    # the server went on in its own thread while the ledgers were read in another
    assert len(seen) == 1 and seen[0] != threading.get_ident()


# ----------------------------------------------------------------------------- what is never passed on
@pytest.mark.anyio
async def test_no_prompt_and_no_completion_tells_a_count(tmp_path):
    folder = holding(tmp_path, first(), by_hand())
    make(tmp_path, MADE)
    make(tmp_path, PUBLIC)
    async with serving(ledgers=tmp_path) as client:
        # what the server says about its prompts, what they ask and how they refuse
        said: dict[str, object] = {}
        said["prompts"] = [prompt.model_dump(mode="json") for prompt in (await client.list_prompts()).prompts]
        said["texts"] = [
            await text(client, "compare_variable", variable="naaccr_sex_code", table="patient"),
            await text(client, "explore_cohort", cohort=SERVED),
            await text(client, "ask_for_table", cohort=SERVED, **TABLE),
        ]
        said["refusals"] = [
            await turned_down(client, "ask_for_table", cohort=SERVED, rows="no_such_variable"),
            await turned_down(
                client, "ask_for_table", cohort=SERVED, **{**TABLE, "filter_level": "no_such_level"}
            ),
            await turned_down(client, "explore_cohort", cohort=PUBLIC),
            await unknown(client, of("no_such_prompt")),
            await unknown(client, at("geniekit://nothing/{name}")),
        ]
        # what completion gives for the cohort whose ledger holds releases
        table = of("ask_for_table")
        rows = await completed(client, table, "rows", cohort=SERVED)
        gave = [await completed(client, table, "cohort"), rows]
        gave += [
            await completed(client, table, "filter_level", cohort=SERVED, filter_variable=name)
            for name in rows
        ]
        gave.append(await completed(client, at(tables.RELEASE), "number", cohort=SERVED))
        said["completions"] = gave
        assert len(rows) > 10 and gave[-1] == ["1", "2"]
        texts = list(strings(said))
        assert not [told for told in texts if COUNTED.search(told)]
        # nothing of it is a number: an answer holds texts, and of a completion the names alone
        assert list(numbers(said)) == []
        # no key of a count, as the releases of the ledger state them. By hand: the table of all patients
        # has 8 cells and 6 margins below its total, and the table of the women has 4 cells
        state = ledger.read(folder)
        keys = {
            count
            for made in state.releases
            for held in made.tables.values()
            for count in held.counts
            if "|" in count
        }
        assert len(keys) == 18 and "all|sex=Female&stage=I" in keys and "women|stage=IV" in keys
        assert not any(count in told for count in keys for told in texts)
        # the text of a prompt is fixed words and its arguments: for another cohort the name alone differs,
        # whatever the two ledgers hold
        for name, arguments in (("explore_cohort", {}), ("ask_for_table", TABLE)):
            one = await text(client, name, cohort=SERVED, **arguments)
            other = await text(client, name, cohort=MADE, **arguments)
            assert one != other and one.replace(SERVED, "<cohort>") == other.replace(MADE, "<cohort>")

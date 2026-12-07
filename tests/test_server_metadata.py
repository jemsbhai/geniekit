"""The tools and the resources of the server on the metadata of the package.

Everything is called through the client that the SDK connects to a server object in memory. The answers
are compared with what the data dictionary, the crosswalk and the registry of the package give for the same
question, and with values that the tests of those modules already hold by hand. No cohort is generated and
no release is read.
"""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Iterator

import pytest

from geniekit import dictionary, harmonize, releases

pytest.importorskip("mcp", reason="the server needs the SDK that the extra mcp brings")

from mcp import Client, MCPError
from mcp.types import INVALID_PARAMS

from geniekit.server import app, build, metadata

TOOLS = ["list_public_releases", "lookup_variable", "list_variable_differences", "list_crosswalk_rules"]
LABELS = ", ".join(releases.COHORTS)
EVERYWHERE = list(releases.COHORTS)

# the number of declared variables of each cohort, as tests/test_dictionary.py counts the synopses
DECLARED = {"NSCLC": 565, "CRC": 740, "BrCa": 872, "PANC": 865, "Prostate": 839, "BLADDER": 890}

# a number of patients in a text, told as tests/test_harmonize.py tells it in the basis of a rule
COUNTED = re.compile(r"(?i)(?<![-\w/.#])(?<!generation )\d+\s+(?:\w+\s+){0,2}patients?\b")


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


async def answer(client, tool: str, **arguments: object) -> dict:
    """The structured answer of a tool that did not fail; its text is the same answer as JSON."""
    result = await client.call_tool(tool, arguments)
    assert result.is_error is False, text_of(result)
    assert json.loads(text_of(result)) == result.structured_content
    return result.structured_content


async def refusal(client, tool: str, **arguments: object) -> str:
    """The words with which a tool refuses its arguments."""
    result = await client.call_tool(tool, arguments)
    assert result.is_error is True and result.structured_content is None
    return text_of(result)


async def read(client, address: str) -> object:
    """What a resource holds: one JSON text under the address that was asked for."""
    (content,) = (await client.read_resource(address)).contents
    assert content.uri == address and content.mime_type == "application/json"
    return json.loads(content.text)


def enums(schema: object) -> list[list[str]]:
    """Every list of permitted values in a JSON schema, wherever the schema holds it."""
    if isinstance(schema, dict):
        found = [schema["enum"]] if "enum" in schema else []
        return found + [each for value in schema.values() for each in enums(value)]
    if isinstance(schema, list):
        return [each for value in schema for each in enums(value)]
    return []


def strings(value: object) -> Iterator[str]:
    """Every text in a parsed JSON value: the names of its members as well as their values."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for name, held in value.items():
            yield name
            yield from strings(held)
    elif isinstance(value, list):
        for held in value:
            yield from strings(held)


@functools.lru_cache(maxsize=1)
def told() -> list[dict]:
    """Every difference that the data dictionary tells, as the tool gives one; worked out once."""
    rows = dictionary.load().differences().to_dict("records")
    return [{**row, "present_in": row["present_in"].split(",")} for row in rows]


# ----------------------------------------------------------------------------- what the server offers
@pytest.mark.anyio
async def test_the_metadata_tools_come_first_and_declare_themselves(client):
    tools = (await client.list_tools()).tools
    assert [tool.name for tool in tools][:4] == TOOLS
    by_name = {tool.name: tool for tool in tools}
    for name in TOOLS:
        tool = by_name[name]
        assert tool.title and tool.title != name
        # the description has each paragraph on one line, and the answer is declared
        assert all(part and "\n" not in part for part in tool.description.split("\n\n"))
        assert tool.output_schema["type"] == "object" and tool.output_schema["properties"]
        # nothing is changed, and the answer comes from the files of the package alone
        assert tool.annotations.read_only_hint is True and tool.annotations.open_world_hint is False
    # a variable has to be named; a table and a kind are chosen from those that exist
    looked = by_name["lookup_variable"].input_schema
    assert looked["required"] == ["variable"] and list(looked["properties"]) == ["variable", "table"]
    assert enums(looked) == [list(dictionary.TABLES)]
    differences = by_name["list_variable_differences"].input_schema
    assert list(differences["properties"]) == ["table", "kinds", "limit", "offset"]
    assert "required" not in differences
    assert enums(differences) == [list(dictionary.TABLES), list(metadata.DIFFERENCES)]
    assert differences["properties"]["limit"]["minimum"] == 1
    assert differences["properties"]["limit"]["maximum"] == 500
    assert differences["properties"]["offset"]["minimum"] == 0
    rules = by_name["list_crosswalk_rules"].input_schema
    assert list(rules["properties"]) == ["cohort", "table", "kinds"] and "required" not in rules
    assert enums(rules) == [list(dictionary.TABLES), list(harmonize.crosswalk.RULE_KINDS)]


@pytest.mark.anyio
async def test_the_instructions_name_every_metadata_tool_and_resource(client):
    assert client.instructions == app.INSTRUCTIONS
    for name in TOOLS:
        assert name in client.instructions
    for address in (metadata.REGISTRY, metadata.DICTIONARY, metadata.CROSSWALK):
        assert address in client.instructions


# ----------------------------------------------------------------------------- lookup_variable
@pytest.mark.anyio
async def test_a_variable_is_shown_cohort_by_cohort(client):
    found = await answer(client, "lookup_variable", variable="ca_cigarette")
    assert found["variable"] == "ca_cigarette"
    (cancer,) = found["tables"]
    # the later releases declare it, and the two older ones have it under another name
    assert cancer["table"] == "cancer"
    assert cancer["present_in"] == ["BrCa", "PANC", "Prostate", "BLADDER"]
    assert cancer["missing_in"] == ["NSCLC", "CRC"]
    assert cancer["differences"] == ["missing_in_some"]
    assert [declaration["cohort"] for declaration in cancer["declarations"]] == cancer["present_in"]
    for declaration in cancer["declarations"]:
        assert declaration["label"] == "Cigarette Use at Time of Diagnosis"
        assert declaration["dtype"] == "Character" and declaration["released"] is True
        assert len(declaration["values"]) == 6 and "Former user (quit < 1 year)" in declaration["values"]
    old = await answer(client, "lookup_variable", variable="ca_lung_cigarette")
    assert old["tables"][0]["present_in"] == ["NSCLC", "CRC"]


@pytest.mark.anyio
async def test_the_differences_of_a_variable_are_named_as_the_dictionary_names_them(client):
    # declared everywhere, as text in the two older releases and as a number in the later ones
    stage = (await answer(client, "lookup_variable", variable="naaccr_seer_sum_stage"))["tables"][0]
    assert stage["present_in"] == EVERYWHERE and stage["missing_in"] == []
    assert stage["differences"] == ["dtype", "value_set"]
    types = {declaration["cohort"]: declaration["dtype"] for declaration in stage["declarations"]}
    assert types["NSCLC"] == "Character" and types["BLADDER"] == "Numeric"
    # the same twenty levels everywhere, two of them in another case
    brain = (await answer(client, "lookup_variable", variable="ca_type_brain"))["tables"][0]
    assert brain["differences"] == ["value_text"]
    assert all(len(declaration["values"]) == 20 for declaration in brain["declarations"])
    # nothing differs
    record = await answer(client, "lookup_variable", variable="record_id", table="patient")
    assert record["tables"][0]["differences"] == []
    # for every variable of one table, the kinds are those of the list of differences
    kinds: dict[str, list[str]] = {}
    for row in told():
        if row["table"] == "patient":
            kinds.setdefault(row["variable"], []).append(row["kind"])
    for variable in dictionary.load().variables(table="patient")["variable"].unique():
        found = await answer(client, "lookup_variable", variable=variable, table="patient")
        assert found["tables"][0]["differences"] == kinds.get(variable, []), variable


@pytest.mark.anyio
async def test_a_variable_of_several_tables_is_shown_table_by_table(client):
    found = await answer(client, "lookup_variable", variable="record_id")
    assert [table["table"] for table in found["tables"]] == list(dictionary.TABLES)
    # one table can be chosen, and the name is taken in any case
    (cpt,) = (await answer(client, "lookup_variable", variable=" Record_ID ", table="cpt"))["tables"]
    assert cpt["table"] == "cpt" and cpt["present_in"] == EVERYWHERE
    assert cpt == next(table for table in found["tables"] if table["table"] == "cpt")
    # the institutions of a cohort are the permitted values of its variable
    patient = (await answer(client, "lookup_variable", variable="institution", table="patient"))["tables"][0]
    values = {declaration["cohort"]: declaration["values"] for declaration in patient["declarations"]}
    assert len(values["CRC"]) == 3 and len(values["NSCLC"]) == 4


@pytest.mark.anyio
async def test_a_declared_variable_that_was_not_released_is_marked(client):
    (cpt,) = (await answer(client, "lookup_variable", variable="cpt_report_post_last_alive"))["tables"]
    released = {declaration["cohort"]: declaration["released"] for declaration in cpt["declarations"]}
    assert released["NSCLC"] is False
    assert all(there for cohort, there in released.items() if cohort != "NSCLC")


@pytest.mark.anyio
async def test_an_unknown_variable_is_refused_in_the_words_of_the_server(client):
    words = await refusal(client, "lookup_variable", variable="ca_cigarete")
    assert "No cohort declares a variable 'ca_cigarete'. Close names: ca_cigarette, " in words
    words = await refusal(client, "lookup_variable", variable="no_such_variable_at_all")
    assert words.endswith("No cohort declares a variable 'no_such_variable_at_all'.")
    # a variable of another table
    words = await refusal(client, "lookup_variable", variable="ca_cigarette", table="patient")
    assert words.endswith(
        "The table 'patient' declares no variable 'ca_cigarette'. It is declared in: cancer."
    )
    # a table that does not exist is refused before the tool runs, and a variable has to be given
    assert "ca_cigarette" not in await refusal(client, "lookup_variable", variable="ca_cigarette", table="x")
    await refusal(client, "lookup_variable")


# ----------------------------------------------------------------------------- list_variable_differences
@pytest.mark.anyio
async def test_the_differences_are_those_of_the_data_dictionary(client):
    everything = told()
    first = await answer(client, "list_variable_differences")
    assert first["total"] == len(everything) and first["offset"] == 0
    # by hand, from the tests of the data dictionary: 600 variables are not declared by every cohort, and
    # two are declared with different types
    assert first["by_kind"]["missing_in_some"] == 600 and first["by_kind"]["dtype"] == 2
    assert list(first["by_kind"]) == list(metadata.DIFFERENCES)
    assert sum(first["by_kind"].values()) == sum(first["by_table"].values()) == first["total"]
    assert list(first["by_table"]) == list(dictionary.TABLES)
    # a part at a time: fifty where no limit is given, and the next part from a higher offset
    assert first["differences"] == everything[:50]
    walked: list[dict] = []
    while len(walked) < first["total"]:
        part = await answer(client, "list_variable_differences", limit=500, offset=len(walked))
        assert part["total"] == first["total"] and part["offset"] == len(walked)
        assert part["by_kind"] == first["by_kind"] and part["by_table"] == first["by_table"]
        assert 0 < len(part["differences"]) <= 500
        walked += part["differences"]
    assert walked == everything
    # past the end there is nothing left, and that is no mistake
    past = await answer(client, "list_variable_differences", offset=first["total"])
    assert past["differences"] == [] and past["total"] == first["total"]
    # no kinds at all is the same as leaving the kinds out
    assert await answer(client, "list_variable_differences", kinds=[]) == first


@pytest.mark.anyio
async def test_the_differences_of_a_table_or_of_a_kind_can_be_chosen(client):
    declared = dictionary.load()
    types = await answer(client, "list_variable_differences", kinds=["dtype"])
    assert types["total"] == 2 and types["by_kind"] == {"dtype": 2}
    assert {difference["variable"] for difference in types["differences"]} == {
        "naaccr_seer_sum_stage",
        "cpt_seq_date",
    }
    assert types["by_table"] == {"cancer": 1, "cpt": 1}
    patient = await answer(client, "list_variable_differences", table="patient", limit=500)
    assert patient["by_table"] == {"patient": patient["total"]}
    assert patient["differences"] == [row for row in told() if row["table"] == "patient"]
    assert patient["total"] == len(declared.differences(table="patient"))
    both = await answer(client, "list_variable_differences", table="cancer", kinds=["label", "dtype"])
    chosen = declared.differences(table="cancer", kinds=["label", "dtype"])
    assert both["total"] == len(chosen) and set(both["by_kind"]) == {"dtype", "label"}
    assert [(row["variable"], row["kind"]) for row in both["differences"]] == list(
        zip(chosen["variable"], chosen["kind"], strict=True)
    )
    # a difference tells where the variable is declared and what differs
    race = next(row for row in patient["differences"] if row["variable"] == "race_ethnicity")
    assert race == {
        "table": "patient",
        "variable": "race_ethnicity",
        "kind": "missing_in_some",
        "present_in": ["NSCLC", "CRC"],
        "detail": "missing in BrCa, PANC, Prostate, BLADDER",
    }


@pytest.mark.anyio
async def test_a_part_of_the_differences_has_its_bounds(client):
    one = await answer(client, "list_variable_differences", limit=1, offset=3)
    assert len(one["differences"]) == 1 and one["differences"] == told()[3:4]
    for arguments in ({"limit": 0}, {"limit": 501}, {"offset": -1}, {"kinds": ["no_such_kind"]}):
        await refusal(client, "list_variable_differences", **arguments)
    await refusal(client, "list_variable_differences", table="no_such_table")


# ----------------------------------------------------------------------------- list_crosswalk_rules
@pytest.mark.anyio
async def test_the_rules_are_those_of_the_crosswalk_in_their_order(client):
    crosswalk = harmonize.load_crosswalk()
    listed = await answer(client, "list_crosswalk_rules")
    assert listed["version"] == 1 and listed["generated"] == crosswalk.generated
    assert listed["generations"] == {"1": ["NSCLC", "CRC"], "2": ["BrCa", "PANC", "Prostate", "BLADDER"]}
    assert [rule["id"] for rule in listed["rules"]] == [rule.id for rule in crosswalk.rules]
    # by hand, from the file of the crosswalk: its first two rules
    assert listed["rules"][0] == {
        "id": "cigarette-rename",
        "kind": "rename",
        "table": "cancer",
        "cohorts": ["NSCLC", "CRC"],
        "variables": ["ca_lung_cigarette"],
        "caveat": None,
        "basis": listed["rules"][0]["basis"],
        "params": {"from": "ca_lung_cigarette", "to": "ca_cigarette"},
    }
    assert listed["rules"][0]["basis"].startswith('Both fields are "Cigarette Use at Time of Diagnosis" with')
    assert listed["rules"][1] == {
        "id": "cigarette-spelling",
        "kind": "recode",
        "table": "cancer",
        "cohorts": ["NSCLC"],
        "variables": ["ca_cigarette"],
        "caveat": None,
        "basis": 'Spelling of one level; every other cohort writes "quit < 1 year".',
        "params": {
            "variable": "ca_cigarette",
            "map": {"Former user (quit <1 year)": "Former user (quit < 1 year)"},
        },
    }
    # every rule, against the crosswalk of the package
    for rule, known in zip(listed["rules"], crosswalk.rules, strict=True):
        assert rule["kind"] == known.kind and rule["table"] == known.table
        assert rule["cohorts"] == list(known.cohorts) and rule["variables"] == list(known.variables)
        assert rule["caveat"] == known.caveat and rule["params"] == json.loads(json.dumps(known.params))
        assert rule["basis"] == known.basis
    assert {rule["caveat"] for rule in listed["rules"]} > {None, "population"}


@pytest.mark.anyio
async def test_the_rules_of_a_cohort_a_table_or_a_kind_can_be_chosen(client):
    crosswalk = harmonize.load_crosswalk()
    renames = await answer(client, "list_crosswalk_rules", kinds=["rename"])
    assert {rule["kind"] for rule in renames["rules"]} == {"rename"}
    assert {"cigarette-rename", "dmets-post-dx", "dmets-liver", "dmets-breast", "dmets-brain"} <= {
        rule["id"] for rule in renames["rules"]
    }
    # the rules of a cohort, named as the package takes it
    bladder = await answer(client, "list_crosswalk_rules", cohort="bladder")
    assert [rule["id"] for rule in bladder["rules"]] == [
        rule.id for rule in crosswalk.rules if "BLADDER" in rule.cohorts
    ]
    assert "cigarette-rename" not in {rule["id"] for rule in bladder["rules"]}
    assert {"pfs-cohort-collapse", "additive-levels", "tables-by-cohort"} <= {
        rule["id"] for rule in bladder["rules"]
    }
    # the rules of a table are those on that table and those on all tables
    patient = await answer(client, "list_crosswalk_rules", table="patient")
    assert {rule["table"] for rule in patient["rules"]} == {"patient", "*"}
    assert {"sex-collapse", "race-ethnicity-derived", "tables-by-cohort"} <= {
        rule["id"] for rule in patient["rules"]
    }
    assert "cigarette-rename" not in {rule["id"] for rule in patient["rules"]}
    # together
    chosen = await answer(client, "list_crosswalk_rules", cohort="BLADDER", table="patient", kinds=["derive"])
    assert "race-ethnicity-derived" in [rule["id"] for rule in chosen["rules"]]
    assert [rule["id"] for rule in chosen["rules"]] == [
        rule.id
        for rule in crosswalk.rules
        if "BLADDER" in rule.cohorts and rule.table in ("patient", "*") and rule.kind == "derive"
    ]
    # the head of the answer does not depend on the choice
    for key in ("version", "generated", "generations"):
        assert chosen[key] == renames[key]
    # no kinds at all is the same as leaving the kinds out
    assert await answer(client, "list_crosswalk_rules", kinds=[]) == await answer(
        client, "list_crosswalk_rules"
    )


@pytest.mark.anyio
async def test_rules_are_refused_for_what_does_not_exist(client):
    words = await refusal(client, "list_crosswalk_rules", cohort="RENAL")
    assert words.endswith(f"Unknown cohort 'RENAL'. The cohorts are {LABELS}.")
    await refusal(client, "list_crosswalk_rules", table="no_such_table")
    await refusal(client, "list_crosswalk_rules", kinds=["no_such_kind"])


# ----------------------------------------------------------------------------- the resources
@pytest.mark.anyio
async def test_the_resources_are_listed_with_their_addresses(client):
    listed = (await client.list_resources()).resources
    assert [resource.uri for resource in listed][:3] == [
        "geniekit://registry",
        "geniekit://dictionary",
        "geniekit://crosswalk",
    ]
    assert [resource.uri for resource in listed][:3] == [
        metadata.REGISTRY,
        metadata.DICTIONARY,
        metadata.CROSSWALK,
    ]
    assert [resource.name for resource in listed][:3] == ["registry", "dictionary", "crosswalk"]
    templates = (await client.list_resource_templates()).resource_templates
    assert templates[0].uri_template == "geniekit://dictionary/{cohort}/{table}" == metadata.DICTIONARY_TABLE
    assert templates[0].name == "dictionary_table"
    for resource in [*listed[:3], templates[0]]:
        assert resource.title and resource.mime_type == "application/json"
        assert all(part and "\n" not in part for part in resource.description.split("\n\n"))


@pytest.mark.anyio
async def test_the_registry_is_read_as_the_package_ships_it(client):
    registry = await read(client, "geniekit://registry")
    assert registry == releases.load_registry()
    assert registry["source"]["synapse_data_releases_folder"] == "syn27056700"
    assert [release["cohort"] for release in registry["releases"]] == EVERYWHERE
    # every file of a release has its Synapse id, which the tool on the releases leaves out
    crc = registry["releases"][1]
    assert crc["release_folder"] == "syn30991637" and crc["n_patients"] == 1485
    assert crc["files"]["clinical"]["patient"]["filename"] == "patient_level_dataset.csv"
    assert crc["files"]["clinical"]["patient"]["synapse_id"].startswith("syn")


@pytest.mark.anyio
async def test_the_overview_of_the_dictionary_leads_to_every_table(client):
    declared = dictionary.load()
    overview = await read(client, "geniekit://dictionary")
    assert overview["tables"] == list(dictionary.TABLES)
    assert overview["template"] == "geniekit://dictionary/{cohort}/{table}"
    assert [cohort["cohort"] for cohort in overview["cohorts"]] == EVERYWHERE
    for cohort in overview["cohorts"]:
        known = releases.get_release(cohort["cohort"])
        assert cohort["version"] == known.version and cohort["schema_generation"] == known.schema_generation
        assert cohort["variable_synopsis"] == known.sources["variable_synopsis_url"]
        # by hand, from the tests of the data dictionary: the number of declared variables of the cohort
        assert sum(part["variables"] for part in cohort["tables"]) == DECLARED[cohort["cohort"]]
        for part in cohort["tables"]:
            assert part["address"] == f"geniekit://dictionary/{cohort['cohort']}/{part['table']}"
            # the address holds the table, with as many variables as the overview tells
            table = await read(client, part["address"])
            assert table["cohort"] == cohort["cohort"] and table["table"] == part["table"]
            assert table["version"] == cohort["version"] and len(table["variables"]) == part["variables"]
            rows = declared.variables(cohort["cohort"], part["table"])
            assert [variable["variable"] for variable in table["variables"]] == list(rows["variable"])
    # tumor markers and radiation therapy are tables of some cohorts only
    there = {cohort["cohort"]: [part["table"] for part in cohort["tables"]] for cohort in overview["cohorts"]}
    assert [cohort for cohort in EVERYWHERE if "tumor_marker" in there[cohort]] == [
        "CRC",
        "BrCa",
        "PANC",
        "Prostate",
    ]
    assert [cohort for cohort in EVERYWHERE if "radiation" in there[cohort]] == [
        "PANC",
        "Prostate",
        "BLADDER",
    ]


@pytest.mark.anyio
async def test_a_table_of_the_dictionary_holds_its_variables_in_their_order(client):
    declared = dictionary.load()
    patient = await read(client, "geniekit://dictionary/NSCLC/patient")
    assert patient["cohort"] == "NSCLC" and patient["version"] == "v2.0-public"
    # by hand, from the dictionary: the first three variables of the patient table
    assert [variable["variable"] for variable in patient["variables"][:3]] == [
        "cohort",
        "record_id",
        "institution",
    ]
    assert patient["variables"][1] == {
        "variable": "record_id",
        "label": "Record ID",
        "dtype": "Character",
        "values": ["GENIE-[INSTITUTION]-XXXXXX"],
        "released": True,
    }
    assert len(patient["variables"][2]["values"]) == 4
    # every variable, against the data dictionary
    rows = declared.variables("NSCLC", "patient").to_dict("records")
    assert patient["variables"] == [
        {
            "variable": row["variable"],
            "label": row["label"],
            "dtype": row["dtype"],
            "values": row["values"],
            "released": bool(row["released"]),
        }
        for row in rows
    ]
    # the one variable of this cohort that its synopsis declares and its files do not hold
    cpt = await read(client, "geniekit://dictionary/NSCLC/cpt")
    assert [variable["variable"] for variable in cpt["variables"] if not variable["released"]] == [
        "cpt_report_post_last_alive"
    ]
    # the cohort can be named as the package takes it
    assert await read(client, "geniekit://dictionary/nsclc/patient") == patient


@pytest.mark.anyio
async def test_the_crosswalk_is_read_as_the_tool_lists_it(client):
    crosswalk = await read(client, "geniekit://crosswalk")
    assert crosswalk == await answer(client, "list_crosswalk_rules")
    assert len(crosswalk["rules"]) == len(harmonize.load_crosswalk().rules) >= 20


@pytest.mark.anyio
async def test_what_does_not_exist_is_not_found(client):
    missing = {
        "geniekit://dictionary/NSCLC/radiation": "The cohort NSCLC has no table 'radiation'.",
        "geniekit://dictionary/RENAL/patient": f"Unknown cohort 'RENAL'. The cohorts are {LABELS}.",
        "geniekit://dictionary/NSCLC/no_such_table": (
            f"Unknown table 'no_such_table'. The tables are {', '.join(dictionary.TABLES)}."
        ),
    }
    for address, words in missing.items():
        with pytest.raises(MCPError) as refused:
            await client.read_resource(address)
        assert refused.value.error.code == INVALID_PARAMS
        assert refused.value.error.message == words and refused.value.error.data == {"uri": address}
    with pytest.raises(MCPError) as refused:
        await client.read_resource("geniekit://nothing")
    assert refused.value.error.code == INVALID_PARAMS
    assert refused.value.error.data == {"uri": "geniekit://nothing"}


# ----------------------------------------------------------------------------- what is never passed on
@pytest.mark.anyio
async def test_no_metadata_text_tells_a_number_of_patients(client):
    # a number of patients is told over a line break as well, and the name of a member is none
    assert COUNTED.search("as in 12 CRC\npatients") and not COUNTED.search("n_patients")
    # what the server says about itself, its tools and its resources
    said: dict[str, object] = {"instructions": client.instructions}
    said["tools"] = [tool.model_dump(mode="json") for tool in (await client.list_tools()).tools]
    listed = (await client.list_resources()).resources
    templates = (await client.list_resource_templates()).resource_templates
    said["resources"] = [each.model_dump(mode="json") for each in [*listed, *templates]]
    # the answers of the tools: the releases, the rules, and the differences part by part
    for tool in ("list_public_releases", "list_crosswalk_rules"):
        said[tool] = await answer(client, tool)
    total = (await answer(client, "list_variable_differences", limit=1))["total"]
    for offset in range(0, total, 500):
        part = await answer(client, "list_variable_differences", limit=500, offset=offset)
        said[f"differences from {offset}"] = part
    # every resource: the registry, the crosswalk, and the dictionary table by table, which holds every
    # label and every permitted value that a lookup of a variable can give
    for address in (metadata.REGISTRY, metadata.CROSSWALK, metadata.DICTIONARY):
        said[address] = await read(client, address)
    overview = said[metadata.DICTIONARY]
    assert isinstance(overview, dict)
    for cohort in overview["cohorts"]:
        for part in cohort["tables"]:
            said[part["address"]] = await read(client, part["address"])
    assert len(said) > 50
    counted = {name: text for name, held in said.items() for text in strings(held) if COUNTED.search(text)}
    assert counted == {}

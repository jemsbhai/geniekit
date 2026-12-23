"""The cohorts that a server serves: its two folders, and what it tells about a cohort without a count.

Everything is called through the client that the SDK connects to a server object in memory. The ledgers are
made in a folder of the test with ``geniekit ledger make``, as an operator makes them, and the cohorts are
synthetic. The path of a release is taken by a synthetic cohort that is written to a folder of the test and
read back as a release is read. No release is read.
"""

from __future__ import annotations

import contextlib
import dataclasses
import inspect
import json
import re
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest

from geniekit import aggregate, cli, harmonize, io, releases, synthetic
from geniekit.aggregate import ledger, model, release

from .test_cli_ledger import NAME, first

pytest.importorskip("mcp", reason="the server needs the SDK that the extra mcp brings")

from mcp import Client, MCPError
from mcp.types import INVALID_PARAMS

from geniekit.server import Settings, app, build, cohorts

TOOLS = ["list_public_releases", "lookup_variable", "list_variable_differences", "list_crosswalk_rules"]
LABELS = ", ".join(releases.COHORTS)

MADE = "synthetic_CRC_60_3"  # a synthetic cohort, which a server generates from its name
PUBLIC = "CRC_v2.0-public"  # the folder of a public release, as geniekit download names it
OTHER = "CRC_v0.0-test"  # the folder of a release that the registry does not hold

# a number of patients in a text, told as tests/test_server_metadata.py tells it
COUNTED = re.compile(r"(?i)(?<![-\w/.#])(?<!generation )\d+\s+(?:\w+\s+){0,2}patients?\b")


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@contextlib.asynccontextmanager
async def serving(**settings: object):
    """A client of a server with these settings."""
    async with Client(build(Settings(**settings)), raise_exceptions=True) as connected:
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


def numbers(value: object) -> Iterator[int | float]:
    """Every number in a parsed JSON value."""
    if isinstance(value, bool):
        return
    if isinstance(value, int | float):
        yield value
    elif isinstance(value, dict):
        for held in value.values():
            yield from numbers(held)
    elif isinstance(value, list):
        for held in value:
            yield from numbers(held)


def make(ledgers: Path, name: str, *more: object) -> Path:
    """Make the ledger of a cohort at k = 5 as an operator does, with ``geniekit ledger make``."""
    words = ["ledger", "make", "--ledgers", str(ledgers), "--cohort", name, "--k", "5", *map(str, more)]
    assert cli.main(words) == 0
    return ledgers / name


def patients_of(data: io.CohortData) -> pd.DataFrame:
    """The table of patients of a cohort, made as the tests of the audited layer make it."""
    return aggregate.first_index_cancers(aggregate.analytic_table(harmonize.harmonize(data)))


def variables_of(table: pd.DataFrame) -> list[dict]:
    """The row variables of a table of patients with their levels, as the package gives them."""
    rows = model.row_variables(table)
    return [{"name": name, "levels": list(model.classify(table[name])[0])} for name in rows]


def never(*given, **options):
    raise AssertionError("nothing of this kind is to happen here")


# ----------------------------------------------------------------------------- the settings
def test_the_settings_name_two_folders_that_exist(tmp_path):
    ledgers, held = tmp_path / "ledgers", tmp_path / "releases"
    ledgers.mkdir()
    held.mkdir()
    assert Settings() == Settings(ledgers=None, releases=None)
    settings = Settings(ledgers=str(ledgers), releases=held)
    assert settings == Settings(ledgers=ledgers, releases=str(held))
    assert (settings.ledgers, settings.releases) == (ledgers, held)
    assert isinstance(settings.ledgers, Path) and isinstance(settings.releases, Path)
    # what is not there, and what is no folder, cannot stand
    (tmp_path / "file").write_text("", encoding="utf-8")
    for missing in (tmp_path / "nowhere", tmp_path / "file"):
        with pytest.raises(ValueError, match="the folder of the ledgers"):
            Settings(ledgers=missing)
        with pytest.raises(ValueError, match="the folder of the releases"):
            Settings(ledgers=ledgers, releases=missing)
    # a release that has no ledger is never read, so the releases are not given alone
    with pytest.raises(ValueError, match="never read"):
        Settings(releases=held)
    with pytest.raises(TypeError):
        Settings(ledgers=7)
    with pytest.raises(dataclasses.FrozenInstanceError):
        settings.ledgers = held


def test_the_subcommand_takes_the_two_folders_and_nothing_from_the_environment(tmp_path, monkeypatch, capsys):
    ledgers, held = tmp_path / "ledgers", tmp_path / "releases"
    ledgers.mkdir()
    held.mkdir()
    seen = []
    monkeypatch.setattr(app, "run", lambda settings: seen.append(settings) or 0)
    # a folder that the environment names is no setting
    monkeypatch.setenv("GENIEKIT_DATA_DIR", str(held))
    assert cli.main(["mcp"]) == 0
    assert cli.main(["mcp", "--ledgers", str(ledgers)]) == 0
    assert cli.main(["mcp", "--ledgers", str(ledgers), "--releases", str(held)]) == 0
    assert seen == [Settings(), Settings(ledgers=ledgers), Settings(ledgers=ledgers, releases=held)]
    assert capsys.readouterr() == ("", "")
    # a setting that cannot stand ends the command before a server runs, and standard output stays empty
    for words, named in (
        (["--ledgers", str(tmp_path / "nowhere")], "the folder of the ledgers"),
        (["--ledgers", str(ledgers), "--releases", str(tmp_path / "nowhere")], "the folder of the releases"),
        (["--releases", str(held)], "never read"),
    ):
        assert cli.main(["mcp", *words]) == 2
        captured = capsys.readouterr()
        assert captured.out == "" and captured.err.startswith("error: ") and named in captured.err
    assert len(seen) == 3
    # the two arguments are told with the command
    with pytest.raises(SystemExit) as stopped:
        cli.main(["mcp", "--help"])
    told = capsys.readouterr().out
    assert stopped.value.code == 0 and "--ledgers" in told and "--releases" in told


# ----------------------------------------------------------------------------- what a server offers
@pytest.mark.anyio
async def test_a_server_without_ledgers_offers_no_cohort():
    async with serving() as client:
        tools = [tool.name for tool in (await client.list_tools()).tools]
        assert tools == [*TOOLS, "summarize_synthetic_cohort"]
        assert client.instructions == app.INSTRUCTIONS == app.instructions(Settings())
        assert "summarize_synthetic_cohort" in client.instructions
        assert "list_cohorts" not in client.instructions and "ledger" not in client.instructions
        listed = [resource.uri for resource in (await client.list_resources()).resources]
        templates = (await client.list_resource_templates()).resource_templates
        assert len(listed) == 3 and cohorts.COHORTS not in listed
        assert [each.uri_template for each in templates] == ["geniekit://dictionary/{cohort}/{table}"]
        with pytest.raises(MCPError) as refused:
            await client.read_resource(cohorts.COHORTS)
        assert refused.value.error.code == INVALID_PARAMS


@pytest.mark.anyio
async def test_a_server_with_ledgers_offers_its_cohorts(tmp_path):
    make(tmp_path, MADE)
    async with serving(ledgers=tmp_path) as client:
        tools = (await client.list_tools()).tools
        names = [tool.name for tool in tools]
        assert names[:7] == [*TOOLS, "summarize_synthetic_cohort", "list_cohorts", "describe_cohort"]
        for tool in tools[4:]:
            assert tool.title and tool.title != tool.name
            # the description has each paragraph on one line, and the answer is declared
            assert all(part and "\n" not in part for part in tool.description.split("\n\n"))
            assert tool.output_schema["type"] == "object" and tool.output_schema["properties"]
            assert tool.annotations.read_only_hint is True and tool.annotations.open_world_hint is False
        by_name = {tool.name: tool for tool in tools}
        # a synthetic cohort needs its public cohort; its size and its seed are those of the generator
        made = by_name["summarize_synthetic_cohort"].input_schema
        assert list(made["properties"]) == ["cohort", "n_patients", "seed"] and made["required"] == ["cohort"]
        generate = inspect.signature(synthetic.generate).parameters
        assert made["properties"]["n_patients"]["default"] == generate["n_patients"].default == 200
        assert made["properties"]["seed"]["default"] == generate["seed"].default == 0
        assert made["properties"]["n_patients"]["minimum"] == 1 and made["properties"]["seed"]["minimum"] == 0
        assert all(cohort in made["properties"]["cohort"]["description"] for cohort in releases.COHORTS)
        # the cohorts are listed without an argument, and one cohort is named
        assert by_name["list_cohorts"].input_schema["properties"] == {}
        described = by_name["describe_cohort"].input_schema
        assert list(described["properties"]) == ["cohort"] and described["required"] == ["cohort"]
        # the instructions name what the ledgers add
        assert client.instructions == f"{app.INSTRUCTIONS} {app.WITH_LEDGERS}"
        assert client.instructions == app.instructions(Settings(ledgers=tmp_path))
        for name in ("list_cohorts", "describe_cohort", cohorts.COHORTS):
            assert name in client.instructions
        # the resources of the cohorts follow those of the metadata
        listed = (await client.list_resources()).resources
        assert [resource.uri for resource in listed][3:4] == ["geniekit://cohorts"] == [cohorts.COHORTS]
        templates = (await client.list_resource_templates()).resource_templates
        assert [each.uri_template for each in templates][1:2] == ["geniekit://cohorts/{cohort}"]
        assert templates[1].uri_template == cohorts.COHORT
        assert (listed[3].name, templates[1].name) == ("cohorts", "cohort")
        for resource in [listed[3], templates[1]]:
            assert resource.title and resource.mime_type == "application/json"
            assert all(part and "\n" not in part for part in resource.description.split("\n\n"))


# ----------------------------------------------------------------------------- a synthetic cohort
@pytest.mark.anyio
async def test_a_synthetic_cohort_is_told_by_its_name_and_its_tables(monkeypatch):
    monkeypatch.setattr(synthetic, "generate", never)  # no cohort is generated for the answer
    async with serving() as client:
        told = await answer(client, "summarize_synthetic_cohort", cohort="crc", n_patients=60, seed=3)
        # by hand, for the colorectal cohort
        assert told == {
            "name": "synthetic_CRC_60_3",
            "cohort": "CRC",
            "version": "v2.0-public",
            "n_patients": 60,
            "seed": 3,
            "clinical_tables": [
                "patient",
                "cancer_index",
                "cancer_non_index",
                "regimen",
                "imaging",
                "pathology",
                "med_onc",
                "tumor_marker",
                "cpt",
            ],
            "genomic_tables": ["mutations", "fusions", "cna"],
        }
        # the name is the one under which a ledger is made for the cohort
        assert told["name"] == MADE and synthetic.parse_name(told["name"]) == ("CRC", 60, 3)
        assert ledger.published_size(told["name"]) == (60, "from the name of the synthetic cohort")
        # the numbers of the answer are those that were asked for, and no other
        assert sorted(numbers(told)) == [3, 60]
        # left out, the size and the seed are those of the generator
        default = await answer(client, "summarize_synthetic_cohort", cohort="Breast Cancer")
        assert (default["name"], default["n_patients"], default["seed"]) == ("synthetic_BrCa_200_0", 200, 0)
        assert (default["version"], default["genomic_tables"]) == ("v1.0-public", ["mutations", "sv", "cna"])


def test_the_tables_of_a_synthetic_cohort_are_those_that_the_generator_makes():
    for label in releases.COHORTS:
        told = cohorts.summarize_synthetic_cohort(label)
        generated = synthetic.generate(label, n_patients=80, seed=0)
        assert [*told.clinical_tables, *told.genomic_tables] == generated.names
        assert (told.cohort, told.version) == (generated.cohort, generated.version)
        # a small cohort lacks the tables that would have no row, and it has no other table
        assert set(synthetic.generate(label, n_patients=1, seed=0).names) <= set(generated.names)
    # by hand: one colorectal patient of the generator has no other cancer and no regimen
    lacking = set(synthetic.generate("CRC", n_patients=80, seed=0).names)
    lacking -= set(synthetic.generate("CRC", n_patients=1, seed=0).names)
    assert lacking == {"cancer_non_index", "regimen"}


@pytest.mark.anyio
async def test_a_synthetic_cohort_of_no_public_cohort_is_refused_in_the_words_of_the_server():
    async with serving() as client:
        words = await refusal(client, "summarize_synthetic_cohort", cohort="RENAL")
        assert words.endswith(f"Unknown cohort 'RENAL'. The cohorts are {LABELS}.")
        # a size or a seed that cannot be does not reach the tool
        for wrong in ({"n_patients": 0}, {"seed": -1}, {"n_patients": "many"}, {"n_patients": 1.5}):
            words = await refusal(client, "summarize_synthetic_cohort", cohort="CRC", **wrong)
            assert "Unknown cohort" not in words


# ----------------------------------------------------------------------------- the cohorts of a server
@pytest.mark.anyio
async def test_the_cohorts_are_those_that_have_a_ledger(tmp_path):
    ledgers = tmp_path / "ledgers"
    make(ledgers, MADE)
    make(ledgers, PUBLIC)
    # what is no ledger is no cohort
    (ledgers / "notes.txt").write_text("not a ledger", encoding="utf-8")
    (ledgers / "empty").mkdir()
    async with serving(ledgers=ledgers) as client:
        # by hand: the threshold of the command, the size of the name, and the 1485 patients of the registry
        assert await answer(client, "list_cohorts") == {
            "limit": None,
            "cohorts": [
                {
                    "cohort": PUBLIC,
                    "kind": "release",
                    "served": False,
                    "reason": cohorts.NO_RELEASES,
                    "unit": "patient",
                    "threshold": 5,
                    "cohort_size": 1485,
                    "releases": 0,
                },
                {
                    "cohort": MADE,
                    "kind": "synthetic",
                    "served": True,
                    "reason": None,
                    "unit": "patient",
                    "threshold": 5,
                    "cohort_size": 60,
                    "releases": 0,
                },
            ],
        }
        # a ledger that is made while the server runs is listed at the next question, and so is a release
        # that enters a ledger
        make(ledgers, NAME, "--cohort-size", 720)
        release.write(first(), tmp_path / "first")
        assert ledger.admit(ledgers / NAME, tmp_path / "first").verdict == "pass"
        told = (await answer(client, "list_cohorts"))["cohorts"]
        assert [each["cohort"] for each in told] == [PUBLIC, NAME, MADE]
        assert told[1] == {
            "cohort": NAME,
            "kind": "release",
            "served": False,
            "reason": cohorts.NO_RELEASES,
            "unit": "patient",
            "threshold": 5,
            "cohort_size": 720,
            "releases": 1,
        }


@pytest.mark.anyio
async def test_a_ledger_that_the_command_does_not_make_is_not_served(tmp_path):
    made = {
        "crc_v2.0-public": {"cohort": "crc_v2.0-public", "cohort_size": 1485},  # a release in another case
        "synthetic_CRC_60_3": {"cohort": "synthetic_CRC_60_3", "cohort_size": 61},  # not the size of its name
        "synthetic_CRC_60_4": {"cohort": "synthetic_CRC_60_3", "cohort_size": 60},  # of another cohort
        "synthetic_crc_60_5": {"cohort": "synthetic_crc_60_5", "cohort_size": 60},  # no synthetic name
        "TEST_v1": {"cohort": "TEST_v1", "cohort_size": 720, "unit": "sample"},  # it does not count patients
        "TEST v2": {"cohort": "TEST v2", "cohort_size": 720},  # no name that the command takes
    }
    for folder, options in made.items():
        ledger.make(tmp_path / folder, k=5, **options)
    # a folder with an index that is none
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / ledger.INDEX).write_text("{}", encoding="utf-8")
    async with serving(ledgers=tmp_path) as client:
        told = (await answer(client, "list_cohorts"))["cohorts"]
        assert [each["cohort"] for each in told] == sorted([*made, "broken"])
        assert all(each["served"] is False and each["reason"] == cohorts.NOT_MADE for each in told)
        by_name = {each["cohort"]: each for each in told}
        assert (
            by_name["synthetic_crc_60_5"]["kind"] == "synthetic" and by_name["TEST v2"]["kind"] == "release"
        )
        # what a ledger states is told, and a folder that cannot be read as a ledger states nothing
        assert (by_name["TEST_v1"]["unit"], by_name["synthetic_CRC_60_3"]["cohort_size"]) == ("sample", 61)
        assert by_name["broken"] == {
            "cohort": "broken",
            "kind": "release",
            "served": False,
            "reason": cohorts.NOT_MADE,
            "unit": None,
            "threshold": None,
            "cohort_size": None,
            "releases": None,
        }
        for name in [*made, "broken"]:
            words = await refusal(client, "describe_cohort", cohort=name)
            assert words.endswith(f"The cohort {name} is not served. {cohorts.NOT_MADE}")


@pytest.mark.anyio
async def test_what_is_no_cohort_of_the_server_is_refused_in_its_words(tmp_path):
    ledgers = tmp_path / "ledgers"
    ledgers.mkdir()
    make(tmp_path / "elsewhere", MADE)  # a ledger outside the folder of the ledgers
    async with serving(ledgers=ledgers) as client:
        assert await answer(client, "list_cohorts") == {"limit": None, "cohorts": []}
        outside = tmp_path / "elsewhere" / MADE
        for name in ("nothing", MADE, f"../elsewhere/{MADE}", str(outside), "", "."):
            words = await refusal(client, "describe_cohort", cohort=name)
            assert words.endswith(f"This server has no cohort {name!r}. It has none.")
        make(ledgers, MADE)
        words = await refusal(client, "describe_cohort", cohort="nothing")
        assert words.endswith(f"This server has no cohort 'nothing'. Its cohorts are {MADE}.")
        # a name of another type does not reach the tool
        result = await client.call_tool("describe_cohort", {"cohort": 7})
        assert result.is_error is True and "has no cohort" not in text_of(result)


# ----------------------------------------------------------------------------- the variables of a cohort
@pytest.mark.anyio
async def test_the_variables_of_a_cohort_come_with_their_levels_and_no_count(tmp_path):
    make(tmp_path, MADE)
    table = patients_of(synthetic.generate("CRC", n_patients=60, seed=3))
    assert len(table) == 60
    async with serving(ledgers=tmp_path) as client:
        told = await answer(client, "describe_cohort", cohort=MADE)
        assert {name: held for name, held in told.items() if name != "variables"} == {
            "cohort": MADE,
            "kind": "synthetic",
            "public_cohort": "CRC",
            "version": "v2.0-public",
            "unit": "patient",
            "threshold": 5,
            "cohort_size": 60,
        }
        # the row variables of the table of patients, in the order of its columns, each with its levels
        assert [variable["name"] for variable in told["variables"]] == model.row_variables(table)
        assert told["variables"] == variables_of(table)
        by_name = {variable["name"]: variable["levels"] for variable in told["variables"]}
        assert len(by_name) == len(told["variables"]) > 10
        assert all(len(levels) >= 2 for levels in by_name.values())
        assert not set(by_name) & set(model.LEFT_OUT)
        # by hand, for two of them: the levels come in the order of a release
        assert by_name["sex"] == ["Female", "Male"] and by_name["institution"] == ["DFCI", "MSK", "VICC"]
        # the rows without a value are the last level
        assert any(levels[-1] == model.MISSING for levels in by_name.values())
        assert all(model.MISSING not in levels[:-1] for levels in by_name.values())
        # the threshold and the published size are the only numbers of the answer
        assert sorted(numbers(told)) == [5, 60]


@pytest.mark.anyio
async def test_the_table_of_patients_is_built_once(tmp_path, monkeypatch):
    make(tmp_path, MADE)
    generated = []
    generate = synthetic.generate

    def counted(*given, **options):
        generated.append((given, options))
        return generate(*given, **options)

    monkeypatch.setattr(synthetic, "generate", counted)
    async with serving(ledgers=tmp_path) as client:
        await answer(client, "list_cohorts")
        assert generated == []  # the list of the cohorts needs no table
        told = await answer(client, "describe_cohort", cohort=MADE)
        assert await answer(client, "describe_cohort", cohort=MADE) == told
        assert await read(client, f"geniekit://cohorts/{MADE}") == told
        # the cohort was generated once, from its name
        assert generated == [(("CRC",), {"n_patients": 60, "seed": 3})]


def test_the_cohorts_of_a_server_give_its_table_of_patients_to_the_package(tmp_path):
    make(tmp_path, MADE)
    make(tmp_path, PUBLIC)
    held = cohorts.Cohorts(Settings(ledgers=tmp_path))
    assert held.names() == [PUBLIC, MADE] and held.folder(MADE) == tmp_path / MADE
    table = held.patients(MADE)
    pd.testing.assert_frame_equal(table, patients_of(synthetic.generate("CRC", n_patients=60, seed=3)))
    assert held.patients(MADE) is table
    # a cohort that is not served has neither a folder nor a table here
    for name, words in (
        (PUBLIC, f"The cohort {PUBLIC} is not served. {cohorts.NO_RELEASES}"),
        ("nothing", f"This server has no cohort 'nothing'. Its cohorts are {PUBLIC}, {MADE}."),
    ):
        for asked in (held.folder, held.patients):
            with pytest.raises(cohorts.RefusedError) as refused:
                asked(name)
            assert str(refused.value) == words
    # without a folder of ledgers there are no cohorts
    with pytest.raises(ValueError, match="serves no cohort"):
        cohorts.Cohorts(Settings())


# ----------------------------------------------------------------------------- a release
@pytest.mark.anyio
async def test_a_release_is_read_only_where_the_holder_of_access_set_its_folder(tmp_path, monkeypatch):
    ledgers, held = tmp_path / "ledgers", tmp_path / "releases"
    make(ledgers, OTHER, "--cohort-size", 60)
    # a synthetic cohort stands in for the release, and a second folder has no ledger
    stand_in = synthetic.generate("CRC", n_patients=60, seed=3)
    stand_in.to_dir(held / OTHER)
    stand_in.to_dir(held / "CRC_v0.0-none")
    read_from = []
    load = io.load_release

    def loading(path, *given, **options):
        read_from.append(Path(path))
        return load(path, *given, **options)

    monkeypatch.setattr(io, "load_release", loading)
    # a folder that the environment names is no setting: without the setting no release is read
    monkeypatch.setenv("GENIEKIT_DATA_DIR", str(held))
    async with serving(ledgers=ledgers) as client:
        (listed,) = (await answer(client, "list_cohorts"))["cohorts"]
        assert (listed["cohort"], listed["served"], listed["reason"]) == (OTHER, False, cohorts.NO_RELEASES)
        words = await refusal(client, "describe_cohort", cohort=OTHER)
        assert words.endswith(f"The cohort {OTHER} is not served. {cohorts.NO_RELEASES}")
    assert read_from == []
    async with serving(ledgers=ledgers, releases=held) as client:
        (listed,) = (await answer(client, "list_cohorts"))["cohorts"]
        assert listed == {
            "cohort": OTHER,
            "kind": "release",
            "served": True,
            "reason": None,
            "unit": "patient",
            "threshold": 5,
            "cohort_size": 60,
            "releases": 0,
        }
        assert read_from == []  # the list of the cohorts reads no release
        told = await answer(client, "describe_cohort", cohort=OTHER)
        assert (told["kind"], told["public_cohort"], told["version"]) == ("release", "CRC", "v2.0-public")
        # the variables are those of the files, read as a release is read
        assert told["variables"] == variables_of(patients_of(load(held / OTHER)))
        assert sorted(numbers(told)) == [5, 60]
        assert await answer(client, "describe_cohort", cohort=OTHER) == told
        assert read_from == [held / OTHER]
        # a release that has no ledger is no cohort of the server, and it is never read
        words = await refusal(client, "describe_cohort", cohort="CRC_v0.0-none")
        assert words.endswith(f"This server has no cohort 'CRC_v0.0-none'. Its cohorts are {OTHER}.")
        # a ledger whose release is not in the folder of the releases
        make(ledgers, "CRC_v0.0-gone", "--cohort-size", 60)
        gone = (await answer(client, "list_cohorts"))["cohorts"][0]
        assert (gone["cohort"], gone["served"], gone["reason"]) == ("CRC_v0.0-gone", False, cohorts.NO_FOLDER)
        words = await refusal(client, "describe_cohort", cohort="CRC_v0.0-gone")
        assert words.endswith(f"The cohort CRC_v0.0-gone is not served. {cohorts.NO_FOLDER}")
        assert read_from == [held / OTHER]


@pytest.mark.anyio
async def test_data_that_are_not_those_of_the_ledger_are_not_served(tmp_path):
    ledgers, held = tmp_path / "ledgers", tmp_path / "releases"
    # the registry publishes 1485 patients for this release, and the folder holds a cohort of 60
    make(ledgers, PUBLIC)
    synthetic.generate("CRC", n_patients=60, seed=3).to_dir(held / PUBLIC)
    # files that are no release
    make(ledgers, OTHER, "--cohort-size", 60)
    (held / OTHER).mkdir()
    (held / OTHER / "notes.txt").write_text("no release", encoding="utf-8")
    async with serving(ledgers=ledgers, releases=held) as client:
        told = (await answer(client, "list_cohorts"))["cohorts"]
        assert [(each["cohort"], each["served"]) for each in told] == [(OTHER, True), (PUBLIC, True)]
        size = await refusal(client, "describe_cohort", cohort=PUBLIC)
        assert size.endswith(
            f"The data of the cohort {PUBLIC} do not have the number of patients of its ledger, so it is not "
            "served."
        )
        files = await refusal(client, "describe_cohort", cohort=OTHER)
        assert files.endswith(
            f"The release of the cohort {OTHER} cannot be read as a cohort, so it is not served."
        )
        # neither refusal tells a number, and the message of the package is not passed on
        assert not re.search(r"\d", size.replace(PUBLIC, "")) and not re.search(
            r"\d", files.replace(OTHER, "")
        )
        assert "No GENIE BPC release files" not in files


# ----------------------------------------------------------------------------- the resources
@pytest.mark.anyio
async def test_the_cohorts_are_read_as_resources(tmp_path):
    make(tmp_path, MADE)
    make(tmp_path, PUBLIC)
    async with serving(ledgers=tmp_path) as client:
        assert await read(client, "geniekit://cohorts") == await answer(client, "list_cohorts")
        described = await answer(client, "describe_cohort", cohort=MADE)
        assert await read(client, f"geniekit://cohorts/{MADE}") == described
        both = f"{PUBLIC}, {MADE}"
        missing = {
            "geniekit://cohorts/nothing": f"This server has no cohort 'nothing'. Its cohorts are {both}.",
            f"geniekit://cohorts/{PUBLIC}": f"The cohort {PUBLIC} is not served. {cohorts.NO_RELEASES}",
        }
        for address, words in missing.items():
            with pytest.raises(MCPError) as refused:
                await client.read_resource(address)
            assert refused.value.error.code == INVALID_PARAMS
            assert refused.value.error.message == words and refused.value.error.data == {"uri": address}


# ----------------------------------------------------------------------------- what is never passed on
@pytest.mark.anyio
async def test_nothing_about_a_cohort_tells_a_number_of_patients(tmp_path):
    assert COUNTED.search("a cohort of 60 synthetic patients") and not COUNTED.search("cohort_size")
    make(tmp_path, MADE)
    make(tmp_path, PUBLIC)
    async with serving(ledgers=tmp_path) as client:
        # what the server says about itself, its tools and its resources
        said: dict[str, object] = {"instructions": client.instructions}
        said["tools"] = [tool.model_dump(mode="json") for tool in (await client.list_tools()).tools]
        listed = (await client.list_resources()).resources
        templates = (await client.list_resource_templates()).resource_templates
        said["resources"] = [each.model_dump(mode="json") for each in [*listed, *templates]]
        # what it answers and how it refuses
        made = await answer(client, "summarize_synthetic_cohort", cohort="CRC", n_patients=60, seed=3)
        answers = [made, await answer(client, "list_cohorts")]
        answers.append(await answer(client, "describe_cohort", cohort=MADE))
        said["answers"] = answers
        said["refusals"] = [
            await refusal(client, "describe_cohort", cohort=name) for name in (PUBLIC, "none")
        ]
        counted = {
            name: text for name, held in said.items() for text in strings(held) if COUNTED.search(text)
        }
        assert counted == {}
        # the numbers of the answers, by hand: what was asked for (60 and 3), and of the two ledgers the
        # threshold, the published size and the number of releases, with the first two told once more
        assert sorted(numbers(answers)) == [0, 0, 3, 5, 5, 5, 60, 60, 60, 1485]

"""The tables of a server: the releases that the ledgers of its cohorts hold, and the audit of a ledger.

Everything is called through the client that the SDK connects to a server object in memory. The ledgers are
made in a folder of the test with ``geniekit ledger make``, as an operator makes them, under the name of a
synthetic cohort, which a server serves without a folder of releases. Their releases are those of the ledger
tests, written by hand, under that name. One test counts a synthetic cohort and puts two requests through
its ledger. No release of real patients is read.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import re
import threading
import time
from pathlib import Path

import pytest

from geniekit import cli, synthetic
from geniekit.aggregate import audit, ledger, model, policies, release

from .test_audit_filter import by_sex_and_stage, stage_of_women, stage_truth
from .test_audit_ledger import edit, files
from .test_audit_policies import cell
from .test_server_cohorts import (
    COUNTED,
    PUBLIC,
    answer,
    make,
    never,
    numbers,
    read,
    refusal,
    serving,
    strings,
    text_of,
)

pytest.importorskip("mcp", reason="the server needs the SDK that the extra mcp brings")
pytest.importorskip("scipy.optimize", reason="the audit solves integer programs with SciPy")

from mcp import MCPError
from mcp.types import INVALID_PARAMS

from geniekit.server import Settings, app, cohorts, tables

TOOLS = ["list_audited_releases", "get_audited_release", "audit_cohort"]

SERVED = "synthetic_CRC_720_3"  # a synthetic cohort with the 720 patients of the releases of the ledger tests
EMPTY = "synthetic_CRC_720_4"  # a synthetic cohort whose ledger holds no release
MADE = "synthetic_CRC_60_3"  # a synthetic cohort that one test counts

WAIT = 120  # seconds: the longest that a test waits for another thread
SHORT = 0.3  # seconds that the server waits for the lock of a ledger where a test holds that lock

SHA256 = re.compile(r"[0-9a-f]{64}\Z")

# the table of all 720 patients as its file prints it, by hand: four counts are hidden around 3 women
BY_SEX_AND_STAGE = (
    "sex,I,II,III,IV,total\nFemale,[c],[c],51,280,394\nMale,[c],[c],22,280,326\ntotal,9,78,73,560,720\n"
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


# ----------------------------------------------------------------------------- constructed ledgers
def first() -> release.Release:
    """Sex by stage of all 720 patients, made beforehand. Four counts are hidden."""
    return dataclasses.replace(by_sex_and_stage(), cohort=SERVED)


def by_hand() -> release.Release:
    """The stages of the 394 women, with three counts hidden by hand so that it passes with ``first``."""
    return dataclasses.replace(stage_of_women([None, None, None, 280, 394]), cohort=SERVED, policy="by hand")


def alone() -> release.Release:
    """The stages of the women as the policy makes them alone: this does not pass with ``first``."""
    truth = dataclasses.replace(stage_truth(), cohort=SERVED)
    return policies.audited_suppression(truth, 5, cohort_size=720)[0]


def with_age() -> release.Release:
    """``first`` with a file of statistics: one median for the women and one for the men at stage IV."""
    rests = {
        "women at stage IV": (cell("all", sex="Female", stage="IV"),),
        "men at stage IV": (cell("all", sex="Male", stage="IV"),),
    }
    values = {"women at stage IV": ("61.2",), "men at stage IV": ("58.0",)}
    age = release.Statistics("Age at diagnosis, in years", ("median",), rests, values)
    return dataclasses.replace(first(), statistics={"age": age})


def holding(ledgers: Path, *made: release.Release, name: str = SERVED) -> Path:
    """The ledger of a cohort with these releases, each taken in as ``geniekit ledger admit`` takes it."""
    folder = make(ledgers, name)
    for number, each in enumerate(made, 1):
        taken = ledger.admit(folder, each)
        assert (taken.verdict, taken.number) == ("pass", number)
    return folder


def put(ledgers: Path, *made: release.Release) -> Path:
    """The ledger of the served cohort with releases that were put into it by hand, whatever an audit says."""
    folder = make(ledgers, SERVED)
    entries = []
    for number, each in enumerate(made, 1):
        target = folder / "releases" / f"{number:06d}"
        release.write(each, target)
        entries.append({"number": number, "sha256": ledger.digest(target)})
    log = json.loads((folder / "ledger.json").read_text(encoding="utf-8"))
    log["releases"] = entries
    (folder / "ledger.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8", newline="\n")
    return folder


def received(told: dict, place: Path) -> Path:
    """Write the files of an answer to a folder, as a caller does who keeps what was received."""
    for path, text in told["files"].items():
        target = place / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(text.encode("utf-8"))
    return place


# ----------------------------------------------------------------------------- the two times
def test_the_settings_hold_the_two_times_of_an_audit():
    settings = Settings()
    assert (settings.within, settings.time_limit) == (60.0, 10.0)
    given = Settings(within=30, time_limit=2.5)
    assert (given.within, given.time_limit) == (30.0, 2.5) and isinstance(given.within, float)
    assert given == Settings(within=30.0, time_limit=2.5) and given != settings
    for name in ("within", "time_limit"):
        # a time is a positive number of seconds, and there is no setting for an audit without a time
        for wrong in (0, -1, float("inf"), float("nan"), 10**400):
            with pytest.raises(ValueError, match="positive number of seconds"):
                Settings(**{name: wrong})
        for wrong in (True, "60", None):
            with pytest.raises(TypeError):
                Settings(**{name: wrong})
    with pytest.raises(dataclasses.FrozenInstanceError):
        settings.within = 5.0


def test_the_subcommand_takes_the_two_times(tmp_path, monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(app, "run", lambda settings: seen.append(settings) or 0)
    assert cli.main(["mcp"]) == 0
    assert cli.main(["mcp", "--within", "30", "--time-limit", "2.5"]) == 0
    assert cli.main(["mcp", "--ledgers", str(tmp_path), "--within", "120"]) == 0
    assert seen == [
        Settings(),
        Settings(within=30.0, time_limit=2.5),
        Settings(ledgers=tmp_path, within=120.0),
    ]
    assert capsys.readouterr() == ("", "")
    # left out, the times are those of the settings
    args = cli.build_parser().parse_args(["mcp"])
    defaults = {field.name: field.default for field in dataclasses.fields(Settings)}
    assert (args.within, args.time_limit) == (defaults["within"], defaults["time_limit"]) == (60.0, 10.0)
    # a time that cannot stand ends the command before a server runs, and standard output stays empty
    for words, named in ((["--within", "0"], "has to be settled"), (["--time-limit", "-1"], "one question")):
        assert cli.main(["mcp", *words]) == 2
        captured = capsys.readouterr()
        assert captured.out == "" and captured.err.startswith("error: ") and named in captured.err
    with pytest.raises(SystemExit) as stopped:
        cli.main(["mcp", "--within", "soon"])
    assert stopped.value.code == 2 and len(seen) == 3
    capsys.readouterr()
    # the two arguments are told with the command
    with pytest.raises(SystemExit) as stopped:
        cli.main(["mcp", "--help"])
    told = capsys.readouterr().out
    assert stopped.value.code == 0 and "--within" in told and "--time-limit" in told


# ----------------------------------------------------------------------------- what a server offers
@pytest.mark.anyio
async def test_a_server_with_ledgers_offers_the_releases_that_they_hold(tmp_path):
    make(tmp_path, SERVED)
    async with serving(ledgers=tmp_path) as client:
        tools = (await client.list_tools()).tools
        # the three tools follow those of the cohorts, in this order
        assert [tool.name for tool in tools][7:10] == TOOLS
        by_name = {tool.name: tool for tool in tools}
        for name in TOOLS:
            tool = by_name[name]
            assert tool.title and tool.title != tool.name
            # the description is the docstring of the tool, with each paragraph on one line
            paragraphs = inspect.getdoc(getattr(tables.Tables, name)).split("\n\n")
            assert tool.description.split("\n\n") == [" ".join(paragraph.split()) for paragraph in paragraphs]
            # the answer is declared, and every part of it is described
            assert tool.output_schema["type"] == "object"
            assert all("description" in field for field in tool.output_schema["properties"].values())
            # the tools read, and they change nothing
            assert tool.annotations.read_only_hint is True and tool.annotations.open_world_hint is False
        # a list comes a part at a time, a release is named by its number, and an audit takes the cohort alone
        listed = by_name["list_audited_releases"].input_schema
        assert list(listed["properties"]) == ["cohort", "limit", "offset"]
        assert listed["required"] == ["cohort"]
        limit, offset = listed["properties"]["limit"], listed["properties"]["offset"]
        assert (limit["default"], limit["minimum"], limit["maximum"]) == (50, 1, 500)
        assert (offset["default"], offset["minimum"]) == (0, 0)
        one = by_name["get_audited_release"].input_schema
        assert list(one["properties"]) == ["cohort", "number"] and one["required"] == ["cohort", "number"]
        assert (one["properties"]["number"]["type"], one["properties"]["number"]["minimum"]) == ("integer", 1)
        audited = by_name["audit_cohort"].input_schema
        assert list(audited["properties"]) == ["cohort"] and audited["required"] == ["cohort"]
        # of an audit the answer declares the verdict and its terms, and no finding
        assert list(by_name["audit_cohort"].output_schema["properties"]) == [
            "cohort",
            "verdict",
            "threshold",
            "cohort_size",
            "releases",
        ]
        assert all(
            verdict in tables.LedgerAudit.model_fields["verdict"].description for verdict in tables.VERDICTS
        )
        # the instructions name the three tools
        assert all(name in client.instructions for name in TOOLS)
        # the two addresses are templates, and they follow that of a cohort
        templates = (await client.list_resource_templates()).resource_templates
        assert [each.uri_template for each in templates][2:4] == [
            "geniekit://cohorts/{cohort}/releases",
            "geniekit://cohorts/{cohort}/releases/{number}",
        ]
        assert [templates[2].uri_template, templates[3].uri_template] == [tables.RELEASES, tables.RELEASE]
        assert (templates[2].name, templates[3].name) == ("releases", "release")
        for template in templates[2:4]:
            assert template.title and template.mime_type == "application/json"
            assert all(part and "\n" not in part for part in template.description.split("\n\n"))


@pytest.mark.anyio
async def test_a_server_without_ledgers_offers_no_release():
    async with serving() as client:
        names = [tool.name for tool in (await client.list_tools()).tools]
        assert not set(TOOLS) & set(names)
        assert not any(name in client.instructions for name in TOOLS)
        templates = (await client.list_resource_templates()).resource_templates
        assert not {tables.RELEASES, tables.RELEASE} & {each.uri_template for each in templates}
        for address in (f"geniekit://cohorts/{SERVED}/releases", f"geniekit://cohorts/{SERVED}/releases/1"):
            with pytest.raises(MCPError) as refused:
                await client.read_resource(address)
            assert refused.value.error.code == INVALID_PARAMS
        for name in TOOLS:
            result = await client.call_tool(name, {"cohort": SERVED, "number": 1})
            assert result.is_error is True and result.structured_content is None
    # without a folder of ledgers there are no tables
    with pytest.raises(ValueError, match="holds no release"):
        tables.Tables(Settings(), None)


def test_the_cohorts_of_a_server_give_the_ledger_of_a_served_cohort(tmp_path):
    folder = holding(tmp_path, first(), by_hand())
    make(tmp_path, PUBLIC)
    served = cohorts.Cohorts(Settings(ledgers=tmp_path))
    assert served.held(SERVED) == ledger.read(folder)
    assert served.held(SERVED).releases == (first(), by_hand())
    # the ledger is read anew for every question
    assert ledger.admit(folder, dataclasses.replace(by_hand(), policy="once more")).number == 3
    assert len(served.held(SERVED).releases) == 3
    # a cohort that is not served has no ledger here
    for name, words in (
        (PUBLIC, f"The cohort {PUBLIC} is not served. {cohorts.NO_RELEASES}"),
        ("nothing", f"This server has no cohort 'nothing'. Its cohorts are {PUBLIC}, {SERVED}."),
    ):
        with pytest.raises(cohorts.RefusedError) as refused:
            served.held(name)
        assert str(refused.value) == words


# ----------------------------------------------------------------------------- the list of the releases
@pytest.mark.anyio
async def test_the_releases_of_a_ledger_are_listed_by_what_they_declare(tmp_path):
    folder = holding(tmp_path, first(), by_hand(), with_age())
    state = ledger.read(folder)
    async with serving(ledgers=tmp_path) as client:
        told = await answer(client, "list_audited_releases", cohort=SERVED)
        # by hand, from the three releases: the table of all patients, the stages of the women, and the
        # table of all patients once more with a file of statistics
        whole = {
            "name": "sex_by_stage",
            "rows": "sex",
            "columns": "stage",
            "population": "all",
            "label": "All patients",
            "part_of": None,
            "where": {},
        }
        women = {
            "name": "stage_women",
            "rows": "stage",
            "columns": None,
            "population": "women",
            "label": "Women",
            "part_of": "all",
            "where": {"sex": ["Female"]},
        }
        assert told == {
            "cohort": SERVED,
            "total": 3,
            "offset": 0,
            "releases": [
                {
                    "number": 1,
                    "sha256": state.digests[0],
                    "policy": "audited-suppression",
                    "tables": [whole],
                    "statistics": [],
                },
                {
                    "number": 2,
                    "sha256": state.digests[1],
                    "policy": "by hand",
                    "tables": [women],
                    "statistics": [],
                },
                {
                    "number": 3,
                    "sha256": state.digests[2],
                    "policy": "audited-suppression",
                    "tables": [whole],
                    "statistics": ["age"],
                },
            ],
        }
        # the SHA-256 of a release is the one that the index of its ledger records for its folder
        for entry in told["releases"]:
            entered = folder / "releases" / f"{entry['number']:06d}"
            assert SHA256.match(entry["sha256"]) and entry["sha256"] == ledger.digest(entered)
        assert len({entry["sha256"] for entry in told["releases"]}) == 3
        # the list holds no count: its numbers are the total, the offset and the numbers of the releases
        assert sorted(numbers(told)) == [0, 1, 2, 3, 3]
        # a part of the list at a time
        part = await answer(client, "list_audited_releases", cohort=SERVED, limit=1, offset=1)
        assert (part["total"], part["offset"]) == (3, 1) and part["releases"] == told["releases"][1:2]
        rest = await answer(client, "list_audited_releases", cohort=SERVED, limit=500, offset=2)
        assert (rest["total"], rest["offset"]) == (3, 2) and rest["releases"] == told["releases"][2:]
        beyond = await answer(client, "list_audited_releases", cohort=SERVED, offset=3)
        assert beyond == {"cohort": SERVED, "total": 3, "offset": 3, "releases": []}
        # a limit and an offset that cannot be do not reach the tool
        for wrong in ({"limit": 0}, {"limit": 501}, {"offset": -1}, {"limit": "many"}):
            words = await refusal(client, "list_audited_releases", cohort=SERVED, **wrong)
            assert "has no" not in words and "is not served" not in words
        # a release that enters the ledger while the server runs is listed at the next question
        again = dataclasses.replace(by_hand(), policy="by hand, once more")
        assert ledger.admit(folder, again).number == 4
        longer = await answer(client, "list_audited_releases", cohort=SERVED)
        assert longer["total"] == 4 and longer["releases"][:3] == told["releases"]
        assert (longer["releases"][3]["number"], longer["releases"][3]["policy"]) == (4, "by hand, once more")
        assert longer["releases"][3]["tables"] == [women]


# ----------------------------------------------------------------------------- one release
@pytest.mark.anyio
async def test_a_release_is_given_as_the_files_that_the_ledger_holds(tmp_path):
    ledgers = tmp_path / "ledgers"
    folder = holding(ledgers, first(), by_hand(), with_age())
    state = ledger.read(folder)
    before = files(folder)
    async with serving(ledgers=ledgers) as client:
        told = await answer(client, "get_audited_release", cohort=SERVED, number=1)
        assert list(told) == ["cohort", "number", "sha256", "files"]
        assert (told["cohort"], told["number"], told["sha256"]) == (SERVED, 1, state.digests[0])
        # the files of the release under their paths: the log, and the table as it was written by hand
        assert list(told["files"]) == ["release.json", "tables/sex_by_stage.csv"]
        assert told["files"]["tables/sex_by_stage.csv"] == BY_SEX_AND_STAGE
        log = json.loads(told["files"]["release.json"])
        assert (log["format"], log["cohort"], log["k"]) == ("geniekit-release/1", SERVED, 5)
        assert (log["policy"], log["marker"], log["hidden"]) == (
            "audited-suppression",
            "[c]",
            {"lower": 1, "upper": None},
        )
        # they are the files of the ledger, byte for byte
        entered = folder / "releases" / "000001"
        assert {path: text.encode("utf-8") for path, text in told["files"].items()} == {
            path: data for path, data in files(entered).items() if data is not None
        }
        # from the answer alone: the SHA-256 is that of the files, the files are the release, and the
        # release passes the audit of a reader who was given the published size of the cohort
        as_bytes = {path: text.encode("utf-8") for path, text in told["files"].items()}
        assert ledger.digest(as_bytes) == told["sha256"]
        kept = received(told, tmp_path / "received")
        assert ledger.digest(kept) == told["sha256"]
        assert release.read(kept) == first() == state.releases[0]
        assert release.audit(kept, cohort_size=720).passes is True
        # a release with statistics is given with their files
        third = await answer(client, "get_audited_release", cohort=SERVED, number=3)
        assert list(third["files"]) == ["release.json", "statistics/age.csv", "tables/sex_by_stage.csv"]
        assert third["files"]["statistics/age.csv"] == (
            "group,median\nwomen at stage IV,61.2\nmen at stage IV,58.0\n"
        )
        assert third["files"]["tables/sex_by_stage.csv"] == BY_SEX_AND_STAGE
        assert (third["number"], third["sha256"]) == (3, state.digests[2])
        assert third["sha256"] != told["sha256"]
        assert release.read(received(third, tmp_path / "third")) == with_age()
        # the release that was made by hand is given as it was taken in
        second = await answer(client, "get_audited_release", cohort=SERVED, number=2)
        by_stage = "stage,count\nI,[c]\nII,[c]\nIII,[c]\nIV,280\ntotal,394\n"
        assert second["files"]["tables/stage_women.csv"] == by_stage
        assert release.read(received(second, tmp_path / "second")) == by_hand()
    # reading a ledger writes nothing to it
    assert files(folder) == before


@pytest.mark.anyio
async def test_what_a_ledger_does_not_hold_is_refused_in_the_words_of_the_server(tmp_path):
    ledgers = tmp_path / "ledgers"
    holding(ledgers, first(), by_hand())
    make(ledgers, EMPTY)
    make(ledgers, PUBLIC)
    one = "synthetic_CRC_720_5"
    holding(ledgers, dataclasses.replace(first(), cohort=one), name=one)
    known = f"{PUBLIC}, {SERVED}, {EMPTY}, {one}"
    async with serving(ledgers=ledgers) as client:
        # a number under which the ledger holds no release
        for name, held in (
            (SERVED, "Its releases have the numbers 1 to 2."),
            (one, "It holds one release, which has the number 1."),
            (EMPTY, "It holds no release yet."),
        ):
            words = await refusal(client, "get_audited_release", cohort=name, number=3)
            assert words.endswith(f"The ledger of the cohort {name} has no release 3. {held}")
        # a ledger without a release is listed as that, and it has nothing to audit
        assert await answer(client, "list_audited_releases", cohort=EMPTY) == {
            "cohort": EMPTY,
            "total": 0,
            "offset": 0,
            "releases": [],
        }
        words = await refusal(client, "audit_cohort", cohort=EMPTY)
        assert words.endswith(
            f"The ledger of the cohort {EMPTY} holds no release, so there is nothing to audit."
        )
        # a cohort that is not served, and what is no cohort of the server
        for tool, more in (
            ("list_audited_releases", {}),
            ("get_audited_release", {"number": 1}),
            ("audit_cohort", {}),
        ):
            words = await refusal(client, tool, cohort=PUBLIC, **more)
            assert words.endswith(f"The cohort {PUBLIC} is not served. {cohorts.NO_RELEASES}")
            words = await refusal(client, tool, cohort="nothing", **more)
            assert words.endswith(f"This server has no cohort 'nothing'. Its cohorts are {known}.")
        # what is no number of a release does not reach the tool
        for wrong in (0, -1, "one", 1.5, None):
            words = await refusal(client, "get_audited_release", cohort=SERVED, number=wrong)
            assert "has no release" not in words
        # a cohort has to be named
        for tool in TOOLS:
            result = await client.call_tool(tool, {"number": 1})
            assert result.is_error is True and "has no cohort" not in text_of(result)


# ----------------------------------------------------------------------------- the audit of a ledger
@pytest.mark.anyio
async def test_the_audit_of_a_cohort_gives_the_verdict_and_nothing_else_of_the_audit(tmp_path, monkeypatch):
    folder = holding(tmp_path, first(), by_hand())
    before = files(folder)
    seen = []
    audit_of = release.audit

    def watched(*made, **options):
        seen.append((made, options))
        return audit_of(*made, **options)

    monkeypatch.setattr(release, "audit", watched)
    # the summary of an audit names the counts that fail, so the server has no use for it
    monkeypatch.setattr(release.Audit, "summary", never)
    async with serving(ledgers=tmp_path, within=30, time_limit=2.5) as client:
        told = await answer(client, "audit_cohort", cohort=SERVED)
        # by hand: the threshold of the command, the size of the name, and the two releases
        assert told == {
            "cohort": SERVED,
            "verdict": "pass",
            "threshold": 5,
            "cohort_size": 720,
            "releases": 2,
        }
        assert await answer(client, "audit_cohort", cohort=SERVED) == told
    # each audit was that of everything in the ledger, held together, at its threshold and with its size,
    # with the time of the operator for one question and a solver that is held to the time of the audit
    assert len(seen) == 2
    for made, options in seen:
        assert made == (first(), by_hand())
        assert sorted(options) == ["cohort_size", "k", "solver", "time_limit"]
        assert (options["k"], options["cohort_size"], options["time_limit"]) == (5, 720, 2.5)
        assert callable(options["solver"]) and options["solver"] is not audit.highs
    # nothing is written
    assert files(folder) == before


@pytest.mark.anyio
async def test_a_ledger_that_does_not_pass_is_told_by_its_verdict_and_by_no_count(tmp_path):
    # the slice that the policy makes alone shows the 60 women at stage II, whom the table of all patients
    # hides, and the 3 women at stage I follow from the two. The step of the package refuses that slice, so
    # here it is put into the ledger by hand
    refused = holding(tmp_path / "refused", first())
    assert ledger.admit(refused, alone()).verdict == "fail" and len(ledger.read(refused).releases) == 1
    folder = put(tmp_path / "ledgers", first(), alone())
    report = ledger.read(folder).audit()
    failing = report.result.failing
    assert report.passes is False and failing and all("|" in count for count in failing)
    async with serving(ledgers=tmp_path / "ledgers") as client:
        result = await client.call_tool("audit_cohort", {"cohort": SERVED})
        told = result.structured_content
        assert result.is_error is False
        assert told == {
            "cohort": SERVED,
            "verdict": "fail",
            "threshold": 5,
            "cohort_size": 720,
            "releases": 2,
        }
        # nothing of the audit beyond its verdict: no key of a count, and no line of its summary
        said = text_of(result)
        assert json.loads(said) == told
        assert not any(count in said for count in failing) and "|" not in said
        assert not any(line in said for line in report.summary().splitlines()[1:])
        assert sorted(numbers(told)) == [2, 5, 720]
        # the releases of such a ledger are still what was given out, and they are told as before
        listed = await answer(client, "list_audited_releases", cohort=SERVED)
        assert [entry["number"] for entry in listed["releases"]] == [1, 2]


@pytest.mark.anyio
async def test_an_audit_that_is_not_settled_in_time_is_told_as_unsettled(tmp_path, monkeypatch):
    holding(tmp_path, first(), by_hand())
    limits = []
    highs = audit.highs

    def slow(program, time_limit):
        limits.append(time_limit)
        time.sleep(1.5)
        return highs(program, time_limit)

    # the solver of the package, where the ledger takes it for an audit that has a time
    monkeypatch.setattr(ledger, "highs", slow)
    async with serving(ledgers=tmp_path, within=1.0, time_limit=5.0) as client:
        told = await answer(client, "audit_cohort", cohort=SERVED)
        assert told == {
            "cohort": SERVED,
            "verdict": "unsettled",
            "threshold": 5,
            "cohort_size": 720,
            "releases": 2,
        }
    # the first question took longer than the operator allows, so no further question reached the solver
    assert len(limits) == 1 and 0 < limits[0] <= 1.0


@pytest.mark.anyio
async def test_releases_that_cannot_be_held_together_are_not_audited(tmp_path):
    # two releases that declare the population of the women in two ways: no step of the package enters both
    other = dataclasses.replace(
        stage_of_women(
            [None, None, None, 280, 394],
            release.Population("Some women", {"stage": ("I", "II", "III", "IV")}, "all"),
        ),
        cohort=SERVED,
    )
    put(tmp_path, by_hand(), other)
    async with serving(ledgers=tmp_path) as client:
        words = await refusal(client, "audit_cohort", cohort=SERVED)
        assert words.endswith(
            f"The releases of the cohort {SERVED} cannot be held together, so they are not audited."
        )
        # the message of the package is not passed on
        assert "declared differently" not in words


# ----------------------------------------------------------------------------- a ledger that cannot be read
@pytest.mark.anyio
async def test_a_ledger_that_is_not_as_its_index_records_it_gives_no_release(tmp_path):
    folder = holding(tmp_path, first(), by_hand())
    asked = (
        ("list_audited_releases", {}),
        ("get_audited_release", {"number": 1}),
        ("audit_cohort", {}),
    )
    async with serving(ledgers=tmp_path) as client:
        for tool, more in asked:
            await answer(client, tool, cohort=SERVED, **more)
        # a count of a table that was given out is changed by hand
        edit(folder / "releases" / "000002" / "tables" / "stage_women.csv", "280", "281")
        for tool, more in asked:
            words = await refusal(client, tool, cohort=SERVED, **more)
            assert words.endswith(f"The cohort {SERVED} is not served. {cohorts.NOT_MADE}")
            # the message of the package names the release, and it is not passed on
            assert "000002" not in words and "recorded" not in words


@pytest.mark.anyio
async def test_the_files_of_a_release_are_read_under_the_lock_of_its_ledger(tmp_path, monkeypatch):
    folder = holding(tmp_path, first())
    seen = []
    read_files = ledger.files

    def watched(*given, **options):
        seen.append((given, options))
        return read_files(*given, **options)

    monkeypatch.setattr(ledger, "files", watched)
    async with serving(ledgers=tmp_path) as client:
        told = await answer(client, "get_audited_release", cohort=SERVED, number=1)
        # the files come from the step of the package that reads them under the lock, with the wait of the
        # server for that lock
        assert seen == [((folder, 1), {"within": cohorts.WAIT})] and cohorts.WAIT == 10.0
        assert told["files"] == {path: data.decode("utf-8") for path, data in read_files(folder, 1).items()}
        # where that step does not give the files, the server refuses in its words, and the message of the
        # package is not passed on
        for raised, reason in (
            (TimeoutError("the lock of the ledger was not had within the time given"), cohorts.IN_USE),
            (
                ledger.LedgerError("release 000001: its files are not those that the index recorded"),
                cohorts.NOT_MADE,
            ),
            (IndexError("the ledger holds no release 1"), cohorts.NOT_MADE),
            (PermissionError("the file is in use"), cohorts.NOT_MADE),
        ):

            def failing(*given, raised=raised, **options):
                raise raised

            monkeypatch.setattr(ledger, "files", failing)
            words = await refusal(client, "get_audited_release", cohort=SERVED, number=1)
            assert words.endswith(f"The cohort {SERVED} is not served. {reason}")
            assert str(raised) not in words


@pytest.mark.anyio
async def test_a_ledger_that_is_in_use_is_told_as_that(tmp_path, monkeypatch):
    folder = holding(tmp_path, first())
    monkeypatch.setattr(cohorts, "WAIT", SHORT)
    held, go = threading.Event(), threading.Event()
    taken = []

    def slow(program, time_limit):
        held.set()
        go.wait(WAIT)
        return audit.highs(program, time_limit)

    def work():
        taken.append(ledger.admit(folder, by_hand(), solver=slow))

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    try:
        ends = time.monotonic() + WAIT
        while not held.wait(0.05):
            assert worker.is_alive(), "the step ended without a question to its solver"
            assert time.monotonic() < ends, "the step did not reach its solver in time"
        # while a step has the lock of the ledger, the server waits for a moment and then says so
        async with serving(ledgers=tmp_path) as client:
            for tool, more in (
                ("list_audited_releases", {}),
                ("get_audited_release", {"number": 1}),
                ("audit_cohort", {}),
            ):
                words = await refusal(client, tool, cohort=SERVED, **more)
                assert words.endswith(f"The cohort {SERVED} is not served. {cohorts.IN_USE}")
            go.set()
            worker.join(WAIT)
            # once the step has ended, the ledger is read with the release that entered
            listed = await answer(client, "list_audited_releases", cohort=SERVED)
            assert [entry["number"] for entry in listed["releases"]] == [1, 2]
    finally:
        go.set()
        worker.join(WAIT)
    assert not worker.is_alive() and taken[0].verdict == "pass" and taken[0].number == 2


# ----------------------------------------------------------------------------- the resources
@pytest.mark.anyio
async def test_the_releases_are_read_as_resources(tmp_path):
    ledgers = tmp_path / "ledgers"
    holding(ledgers, first(), by_hand())
    make(ledgers, PUBLIC)
    async with serving(ledgers=ledgers) as client:
        # the list holds every release of the ledger at once
        listed = await read(client, f"geniekit://cohorts/{SERVED}/releases")
        assert listed == await answer(client, "list_audited_releases", cohort=SERVED)
        assert [entry["number"] for entry in listed["releases"]] == [1, 2]
        for number in (1, 2):
            told = await read(client, f"geniekit://cohorts/{SERVED}/releases/{number}")
            assert told == await answer(client, "get_audited_release", cohort=SERVED, number=number)
        no_cohort = f"This server has no cohort 'nothing'. Its cohorts are {PUBLIC}, {SERVED}."
        not_served = f"The cohort {PUBLIC} is not served. {cohorts.NO_RELEASES}"
        no_release = f"The ledger of the cohort {SERVED} has no release"
        numbered = "Its releases have the numbers 1 to 2."
        missing = {
            f"geniekit://cohorts/{SERVED}/releases/3": f"{no_release} 3. {numbered}",
            f"geniekit://cohorts/{SERVED}/releases/0": f"{no_release} 0. {numbered}",
            f"geniekit://cohorts/{SERVED}/releases/-1": f"{no_release} -1. {numbered}",
            f"geniekit://cohorts/{SERVED}/releases/one": f"{no_release} one. {numbered}",
            f"geniekit://cohorts/{SERVED}/releases/1.0": f"{no_release} 1.0. {numbered}",
            # a release has one address: its number as the list gives it
            f"geniekit://cohorts/{SERVED}/releases/01": f"{no_release} 01. {numbered}",
            f"geniekit://cohorts/{SERVED}/releases/1000000": f"{no_release} 1000000. {numbered}",
            "geniekit://cohorts/nothing/releases": no_cohort,
            "geniekit://cohorts/nothing/releases/1": no_cohort,
            "geniekit://cohorts/nothing/releases/one": no_cohort,
            f"geniekit://cohorts/{PUBLIC}/releases": not_served,
            f"geniekit://cohorts/{PUBLIC}/releases/1": not_served,
        }
        for address, words in missing.items():
            with pytest.raises(MCPError) as refused:
                await client.read_resource(address)
            assert refused.value.error.code == INVALID_PARAMS, address
            assert refused.value.error.message == words and refused.value.error.data == {"uri": address}


# ----------------------------------------------------------------------------- what is never passed on
@pytest.mark.anyio
async def test_no_count_of_a_release_is_told_outside_its_files(tmp_path):
    folder = holding(tmp_path, first(), by_hand(), with_age())
    make(tmp_path, PUBLIC)
    async with serving(ledgers=tmp_path) as client:
        # what the server says about the three tools and the two addresses
        said: dict[str, object] = {"instructions": client.instructions}
        tools = (await client.list_tools()).tools
        said["tools"] = [tool.model_dump(mode="json") for tool in tools if tool.name in TOOLS]
        templates = (await client.list_resource_templates()).resource_templates
        said["resources"] = [each.model_dump(mode="json") for each in templates[2:4]]
        # what it answers outside the files of a release, and how it refuses
        listed = await answer(client, "list_audited_releases", cohort=SERVED)
        audited = await answer(client, "audit_cohort", cohort=SERVED)
        said["answers"] = [listed, audited]
        said["refusals"] = [
            await refusal(client, "get_audited_release", cohort=SERVED, number=9),
            await refusal(client, "audit_cohort", cohort=PUBLIC),
            await refusal(client, "list_audited_releases", cohort="none"),
        ]
        assert len(said["tools"]) == 3 and len(said["resources"]) == 2
        texts = list(strings(said))
        assert not [text for text in texts if COUNTED.search(text)]
        # no key of a count, as the releases of the ledger state them. By hand: the table of all patients
        # has 8 cells and 6 margins below its total, and the table of the women has 4 cells
        state = ledger.read(folder)
        keys = {
            count
            for made in state.releases
            for table in made.tables.values()
            for count in table.counts
            if "|" in count
        }
        assert len(keys) == 18 and "all|sex=Female&stage=I" in keys and "women|stage=IV" in keys
        assert not any(count in text for count in keys for text in texts)
        # the numbers outside the files, by hand: of the list the total, the offset and the three numbers of
        # the releases, and of the audit the threshold, the published size and the number of releases
        assert sorted(numbers([listed, audited])) == [0, 1, 2, 3, 3, 3, 5, 720]
        # the counts that the tables show are in none of them: 720 is the published size of the cohort
        shown = {
            value
            for made in state.releases
            for table in made.tables.values()
            for value in table.counts.values()
            if value is not None
        }
        assert {9, 22, 51, 73, 78, 280, 326, 394, 560, 720} == shown
        assert set(numbers([listed, audited])) & shown == {720}
        # a refusal holds no digit beyond the names of the cohorts and the numbers of releases
        assert said["refusals"][0].endswith("has no release 9. Its releases have the numbers 1 to 3.")
        for words in said["refusals"][1:]:
            assert not re.search(r"\d", words.replace(PUBLIC, "").replace(SERVED, "")), words


# ----------------------------------------------------------------------------- a synthetic cohort
@pytest.mark.anyio
async def test_a_table_of_a_synthetic_cohort_is_read_back_as_it_entered_the_ledger(tmp_path, monkeypatch):
    ledgers = tmp_path / "ledgers"
    folder = make(ledgers, MADE)
    # the table of patients as the server builds it, and two requests through the ledger: the sexes of all
    # patients, and those of the patients of one institution, made by the other audited policy
    table = cohorts.Cohorts(Settings(ledgers=ledgers)).patients(MADE)
    by_sex = model.request(table, "sex", limit=2197, cohort=MADE)
    at_one_site = model.request(table, "sex", limit=2197, cohort=MADE, filters={"institution": "DFCI"})
    entered = [
        ledger.add(folder, by_sex, "audited-suppression"),
        ledger.add(folder, at_one_site, "audited-rounding"),
    ]
    assert [(each.verdict, each.number) for each in entered] == [("pass", 1), ("pass", 2)]
    # the releases are read from the ledger alone: the server generates no cohort for them
    monkeypatch.setattr(synthetic, "generate", never)
    async with serving(ledgers=ledgers) as client:
        listed = await answer(client, "list_audited_releases", cohort=MADE)
        assert [(entry["number"], entry["policy"]) for entry in listed["releases"]] == [
            (1, "audited-suppression"),
            (2, "audited-rounding"),
        ]
        (whole,), (part,) = (entry["tables"] for entry in listed["releases"])
        assert whole == {
            "name": "sex",
            "rows": "sex",
            "columns": None,
            "population": "all",
            "label": "All patients",
            "part_of": None,
            "where": {},
        }
        # the request with a filter declares the part of the cohort that it counts
        assert (part["rows"], part["part_of"], part["where"]) == ("sex", "all", {"institution": ["DFCI"]})
        assert part["population"].startswith("filtered_") and part["label"] == "institution: DFCI"
        # what a caller reads back is the release that the ledger entered, and what was read back passes
        # the audit of a reader who holds both and was given the published size
        kept = []
        for each in entered:
            told = await answer(client, "get_audited_release", cohort=MADE, number=each.number)
            kept.append(received(told, tmp_path / f"received_{each.number}"))
            assert release.read(kept[-1]) == each.release
            assert told["sha256"] == listed["releases"][each.number - 1]["sha256"] == ledger.digest(kept[-1])
        assert release.audit(*kept, cohort_size=60).passes is True
        assert await answer(client, "audit_cohort", cohort=MADE) == {
            "cohort": MADE,
            "verdict": "pass",
            "threshold": 5,
            "cohort_size": 60,
            "releases": 2,
        }

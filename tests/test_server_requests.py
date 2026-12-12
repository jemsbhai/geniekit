"""A table on demand: the request that a server puts through the ledger of a cohort.

Everything is called through the client that the SDK connects to a server object in memory. The ledgers are
made in a folder of the test with ``geniekit ledger make``, as an operator makes them, under the name of a
synthetic cohort, which a server generates from its name. What a request is answered with is compared with
what the audited layer of the package gives for the same request in a second ledger, which the test keeps
beside that of the server. No release of real patients is read.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from geniekit import cli, io
from geniekit.aggregate import audit, ledger, model, release

from .test_audit_ledger import files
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
    text_of,
)
from .test_server_prompts import TABLE, TOOL, text, turned_down
from .test_server_tables import received

pytest.importorskip("mcp", reason="the server needs the SDK that the extra mcp brings")
pytest.importorskip("scipy.optimize", reason="the audit solves integer programs with SciPy")

import anyio

from geniekit.server import Settings, app, cohorts, tables

LIMIT = 2197  # cells: 13 x 13 x 13, so every two-way table of row variables with one filter

ARGUMENTS = ["cohort", "rows", "columns", "filters", "policy", "threshold"]

# what a refused request has in place of a release
NOTHING = {"number": None, "sha256": None, "files": None}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(scope="module")
def patients(tmp_path_factory) -> pd.DataFrame:
    """The table of patients of the synthetic cohort, as a server builds it."""
    ledgers = tmp_path_factory.mktemp("patients")
    make(ledgers, MADE)
    return cohorts.Cohorts(Settings(ledgers=ledgers)).patients(MADE)


def terms(rows: str, policy: str, columns: str | None = None, **filters: list[str]) -> dict:
    """The terms of a request for a table of the synthetic cohort, as an answer repeats them."""
    return {
        "cohort": MADE,
        "rows": rows,
        "columns": columns,
        "filters": filters,
        "policy": policy,
        "threshold": 5,
    }


def texts(folder: Path, number: int) -> dict[str, str]:
    """The files of one release of a ledger as texts, each under its path."""
    return {path: data.decode("utf-8") for path, data in ledger.files(folder, number).items()}


def stuck(program, time_limit):
    """A solver that settles no question."""
    return audit.LIMIT, None


# ----------------------------------------------------------------------------- the limit
def test_the_settings_hold_the_limit_of_a_request(tmp_path):
    assert Settings().limit is None and Settings(ledgers=tmp_path).limit is None
    given = Settings(ledgers=tmp_path, limit=LIMIT)
    assert given.limit == 2197 and type(given.limit) is int
    assert given == Settings(ledgers=tmp_path, limit=2197) and given != Settings(ledgers=tmp_path)
    assert Settings(ledgers=tmp_path, limit=1).limit == 1
    assert type(Settings(ledgers=tmp_path, limit=np.int64(12)).limit) is int
    # the limit is a whole number of cells from 1 on, and it has no value that stands for no limit
    for wrong in (0, -1, -2197):
        with pytest.raises(ValueError, match="whole number of cells from 1 on"):
            Settings(ledgers=tmp_path, limit=wrong)
    for wrong in (True, "2197", 2197.0, 2.5, float("inf")):
        with pytest.raises(TypeError, match="whole number of cells"):
            Settings(ledgers=tmp_path, limit=wrong)
    # a table is given only through a ledger
    with pytest.raises(ValueError, match="without the folder of the ledgers"):
        Settings(limit=LIMIT)
    with pytest.raises(dataclasses.FrozenInstanceError):
        given.limit = 5


def test_the_subcommand_takes_the_limit(tmp_path, monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(app, "run", lambda settings: seen.append(settings) or 0)
    assert cli.main(["mcp", "--ledgers", str(tmp_path)]) == 0
    assert cli.main(["mcp", "--ledgers", str(tmp_path), "--limit", "2197"]) == 0
    assert seen == [Settings(ledgers=tmp_path), Settings(ledgers=tmp_path, limit=2197)]
    assert capsys.readouterr() == ("", "")
    # left out, there is no limit: the argument has no default
    assert cli.build_parser().parse_args(["mcp"]).limit is None
    # a limit that cannot stand ends the command before a server runs, and standard output stays empty
    for words, named in (
        (["--ledgers", str(tmp_path), "--limit", "0"], "from 1 on"),
        (["--limit", "2197"], "without the folder of the ledgers"),
    ):
        assert cli.main(["mcp", *words]) == 2
        captured = capsys.readouterr()
        assert captured.out == "" and captured.err.startswith("error: ") and named in captured.err
    for wrong in ("many", "2.5"):
        with pytest.raises(SystemExit) as stopped:
            cli.main(["mcp", "--ledgers", str(tmp_path), "--limit", wrong])
        assert stopped.value.code == 2
    assert len(seen) == 2
    capsys.readouterr()
    # the argument is told with the command
    with pytest.raises(SystemExit) as stopped:
        cli.main(["mcp", "--help"])
    assert stopped.value.code == 0 and "--limit" in capsys.readouterr().out


# ----------------------------------------------------------------------------- what a server offers
@pytest.mark.anyio
async def test_a_server_with_a_limit_offers_a_table_on_demand(tmp_path):
    make(tmp_path, MADE)
    async with serving(ledgers=tmp_path) as plain:
        without = [tool.name for tool in (await plain.list_tools()).tools]
        # without a limit there is no table on demand, and nothing names one
        assert "request_table" not in without and "request_table" not in plain.instructions
        asked = {"cohort": MADE, "rows": "sex", "policy": "audited-suppression"}
        result = await plain.call_tool("request_table", asked)
        assert result.is_error is True and text_of(result) == "Unknown tool: request_table"
    async with serving(ledgers=tmp_path, limit=LIMIT) as client:
        tools = (await client.list_tools()).tools
        names = [tool.name for tool in tools]
        # the tool follows those that read a ledger, which are as on a server without a limit
        assert names[10:11] == ["request_table"] and names[:10] == without[:10]
        tool = tools[10]
        assert tool.title and tool.title != tool.name
        paragraphs = inspect.getdoc(tables.Tables.request_table).split("\n\n")
        assert tool.description.split("\n\n") == [" ".join(part.split()) for part in paragraphs]
        # a request names its cohort, its rows and its policy; the policy has no default
        schema = tool.input_schema
        assert list(schema["properties"]) == ARGUMENTS and schema["required"] == ["cohort", "rows", "policy"]
        assert all(each["description"] for each in schema["properties"].values())
        policy = schema["properties"]["policy"]
        assert policy["enum"] == list(ledger.POLICIES) and "default" not in policy
        assert all(name in policy["description"] for name in ledger.POLICIES)
        # the answer is declared: the terms of the request, then what an answer or a refusal adds
        assert list(tool.output_schema["properties"]) == [
            *ARGUMENTS,
            "verdict",
            "refusal",
            "number",
            "sha256",
            "files",
        ]
        assert all(
            kind in tool.output_schema["properties"]["refusal"]["description"] for kind in tables.REFUSALS
        )
        # it enters a release in a ledger, so it is the one tool that does not only read
        assert tool.annotations == tables.ENTERS
        hints = tool.annotations
        assert (hints.read_only_hint, hints.destructive_hint) == (False, False)
        assert (hints.idempotent_hint, hints.open_world_hint) == (False, False)
        assert all(other.annotations.read_only_hint is True for other in tools[:10])
        # the instructions name what the limit adds
        assert client.instructions == f"{app.INSTRUCTIONS} {app.WITH_LEDGERS} {app.WITH_LIMIT}"
        assert client.instructions == app.instructions(Settings(ledgers=tmp_path, limit=LIMIT))
        assert "request_table" in app.WITH_LIMIT and "list_cohorts" in app.WITH_LIMIT
        assert "request_table" not in f"{app.INSTRUCTIONS} {app.WITH_LEDGERS}"
        # nothing that the server says about the tool tells a number of patients
        said = [client.instructions, tool.model_dump(mode="json")]
        assert not [told for told in strings(said) if COUNTED.search(told)]
    # the request itself needs the limit as well
    settings = Settings(ledgers=tmp_path)
    held = tables.Tables(settings, cohorts.Cohorts(settings))
    with pytest.raises(ValueError, match="gives no table on demand"):
        held._request(MADE, "sex", None, {}, "audited-suppression", None)


@pytest.mark.anyio
async def test_the_limit_is_told_with_the_cohorts(tmp_path):
    make(tmp_path, MADE)
    async with serving(ledgers=tmp_path, limit=LIMIT) as client:
        told = await answer(client, "list_cohorts")
        assert told["limit"] == 2197 and [each["cohort"] for each in told["cohorts"]] == [MADE]
        assert await read(client, "geniekit://cohorts") == told
        # by hand: the limit, and of the one ledger the threshold, the published size and no release
        assert sorted(numbers(told)) == [0, 5, 60, 2197]
        declared = (await client.list_tools()).tools[5].output_schema["properties"]
        assert list(declared) == ["limit", "cohorts"] and "cells" in declared["limit"]["description"]
    async with serving(ledgers=tmp_path) as client:
        assert (await answer(client, "list_cohorts"))["limit"] is None


# ----------------------------------------------------------------------------- an answered request
@pytest.mark.anyio
async def test_a_request_is_answered_with_the_release_that_enters_the_ledger(tmp_path, patients):
    # the same request, put to the package in a ledger that the test keeps
    by_hand = make(tmp_path / "by_hand", MADE)
    expected = ledger.add(
        by_hand, model.request(patients, "sex", limit=LIMIT, cohort=MADE), ledger.POLICIES[0]
    )
    assert (expected.verdict, expected.number) == ("pass", 1)
    folder = make(tmp_path / "ledgers", MADE)
    async with serving(ledgers=tmp_path / "ledgers", limit=LIMIT) as client:
        told = await answer(client, "request_table", cohort=MADE, rows="sex", policy="audited-suppression")
        assert told == {
            **terms("sex", "audited-suppression"),
            "verdict": "pass",
            "refusal": None,
            "number": 1,
            "sha256": ledger.digest(by_hand / "releases" / "000001"),
            "files": texts(by_hand, 1),
        }
        # by hand: the log and the one table, which counts the two sexes of the 60 patients
        assert list(told["files"]) == ["release.json", "tables/sex.csv"]
        assert told["files"]["tables/sex.csv"] == "sex,count\nFemale,24\nMale,36\ntotal,60\n"
        # the release has entered the ledger of the server, and the answer holds its files as the ledger does
        assert texts(folder, 1) == told["files"] and ledger.read(folder).digests == (told["sha256"],)
        listed = await answer(client, "list_audited_releases", cohort=MADE)
        assert [(entry["number"], entry["sha256"]) for entry in listed["releases"]] == [(1, told["sha256"])]
        again = await answer(client, "get_audited_release", cohort=MADE, number=1)
        assert (again["sha256"], again["files"]) == (told["sha256"], told["files"])
        assert (await answer(client, "list_cohorts"))["cohorts"][0]["releases"] == 1
        # what was received is the release that the package made, and a reader audits it from the answer alone
        kept = received(told, tmp_path / "received")
        assert release.read(kept) == expected.release and ledger.digest(kept) == told["sha256"]
        assert release.audit(kept, cohort_size=60).passes is True


@pytest.mark.anyio
async def test_a_request_with_filters_counts_a_part_of_the_cohort(tmp_path, patients):
    one = {"institution": ["DFCI"]}
    two = {"institution": ["MSK", "DFCI"]}  # in another order than that of the cohort
    by_hand = make(tmp_path / "by_hand", MADE)
    asked = [
        (model.request(patients, "sex", limit=LIMIT, cohort=MADE, filters=one), "audited-suppression"),
        (
            model.request(patients, "sex", "stage_dx", limit=LIMIT, cohort=MADE, filters=two),
            "audited-rounding",
        ),
        (model.request(patients, "sex", limit=LIMIT, cohort=MADE, filters=one), "audited-suppression"),
    ]
    expected = [ledger.add(by_hand, truth, policy) for truth, policy in asked]
    assert [(each.verdict, each.number) for each in expected] == [("pass", 1), ("pass", 2), ("pass", 3)]
    folder = make(tmp_path / "ledgers", MADE)
    async with serving(ledgers=tmp_path / "ledgers", limit=LIMIT) as client:
        first = await answer(
            client, "request_table", cohort=MADE, rows="sex", filters=one, policy="audited-suppression"
        )
        assert first == {
            **terms("sex", "audited-suppression", institution=["DFCI"]),
            "verdict": "pass",
            "refusal": None,
            "number": 1,
            "sha256": ledger.digest(by_hand / "releases" / "000001"),
            "files": texts(by_hand, 1),
        }
        # two variables, the other policy, and the threshold of the ledger named; the chosen levels of a
        # filter come back in the order of the cohort
        second = await answer(
            client,
            "request_table",
            cohort=MADE,
            rows="sex",
            columns="stage_dx",
            filters=two,
            policy="audited-rounding",
            threshold=5,
        )
        assert second == {
            **terms("sex", "audited-rounding", "stage_dx", institution=["DFCI", "MSK"]),
            "verdict": "pass",
            "refusal": None,
            "number": 2,
            "sha256": ledger.digest(by_hand / "releases" / "000002"),
            "files": texts(by_hand, 2),
        }
        assert list(second["files"]) == ["release.json", "tables/sex_by_stage_dx.csv"]
        # the list of the releases declares each table as it was asked for
        listed = (await answer(client, "list_audited_releases", cohort=MADE))["releases"]
        (part,), (parts,) = (entry["tables"] for entry in listed)
        assert (part["rows"], part["columns"], part["where"]) == ("sex", None, first["filters"])
        assert (parts["rows"], parts["columns"], parts["where"]) == ("sex", "stage_dx", second["filters"])
        assert [entry["policy"] for entry in listed] == ["audited-suppression", "audited-rounding"]
        # the server does not look whether its ledger holds a table already: the same request enters again
        third = await answer(
            client, "request_table", cohort=MADE, rows="sex", filters=one, policy="audited-suppression"
        )
        assert (third["verdict"], third["number"]) == ("pass", 3) and third["files"] == texts(by_hand, 3)
        assert third["files"]["tables/sex.csv"] == first["files"]["tables/sex.csv"]
        # the two ledgers hold the same three releases, and everything in that of the server passes together
        assert ledger.read(folder).digests == ledger.read(by_hand).digests
        audited = await answer(client, "audit_cohort", cohort=MADE)
        assert (audited["verdict"], audited["releases"]) == ("pass", 3)


@pytest.mark.anyio
async def test_requests_that_come_at_once_enter_the_ledger_one_after_the_other(tmp_path):
    folder = make(tmp_path, MADE)
    asked = ("sex", "institution", "stage_dx")
    async with serving(ledgers=tmp_path, limit=LIMIT) as client:
        told = {}

        async def ask(rows: str) -> None:
            told[rows] = await answer(
                client, "request_table", cohort=MADE, rows=rows, policy="audited-suppression"
            )

        async with anyio.create_task_group() as group:
            for rows in asked:
                group.start_soon(ask, rows)
        # each request has its own number, whichever came first, and its own table as the ledger holds it
        assert sorted(each["number"] for each in told.values()) == [1, 2, 3]
        for rows in asked:
            answered = told[rows]
            assert (answered["rows"], answered["verdict"]) == (rows, "pass")
            assert answered["files"] == texts(folder, answered["number"])
            assert list(answered["files"]) == ["release.json", f"tables/{rows}.csv"]
        by_number = sorted(told.values(), key=lambda each: each["number"])
        assert ledger.read(folder).digests == tuple(each["sha256"] for each in by_number)


# ----------------------------------------------------------------------------- the three refusals
@pytest.mark.anyio
async def test_a_request_whose_audit_fails_is_refused_by_its_verdict_and_nothing_else(tmp_path, patients):
    part = {"institution": ["DFCI"]}
    by_hand = make(tmp_path / "by_hand", MADE)
    truth = model.request(patients, "sex", "stage_dx", limit=LIMIT, cohort=MADE, filters=part)
    expected = ledger.add(by_hand, truth, "audited-rounding")
    assert expected.verdict == "fail" and expected.audit.passes is False and not expected.answered
    folder = make(tmp_path / "ledgers", MADE)
    empty = files(folder)
    async with serving(ledgers=tmp_path / "ledgers", limit=LIMIT) as client:
        asked = {"cohort": MADE, "rows": "sex", "columns": "stage_dx", "filters": part}
        result = await client.call_tool("request_table", {**asked, "policy": "audited-rounding"})
        # a refusal is an answer of the server and no error
        assert result.is_error is False and json.loads(text_of(result)) == result.structured_content
        assert result.structured_content == {
            **terms("sex", "audited-rounding", "stage_dx", institution=["DFCI"]),
            "verdict": "fail",
            "refusal": "fail",
            **NOTHING,
        }
        # by hand: the name of the cohort and the threshold, and no number beside them
        assert sorted(numbers(result.structured_content)) == [5]
        # the audit names the counts that fail, and no key of a count is in the refusal
        keys = set(expected.audit.result.findings)
        assert keys and not [key for key in keys if key in text_of(result)]
        assert not [told for told in strings(result.structured_content) if COUNTED.search(told)]
        # the ledger is as it was, and a request that passes is answered after it
        assert files(folder) == empty
        told = await answer(client, "request_table", **asked, policy="audited-suppression")
        assert (told["verdict"], told["refusal"], told["number"]) == ("pass", None, 1)


@pytest.mark.anyio
async def test_a_request_that_is_not_settled_in_time_is_refused_as_unsettled(tmp_path, patients, monkeypatch):
    by_hand = make(tmp_path / "by_hand", MADE)
    truth = model.request(patients, "race_ethnicity", limit=LIMIT, cohort=MADE)
    # the package leaves this request open where its solver settles nothing
    assert ledger.add(by_hand, truth, "audited-suppression", solver=stuck).verdict == "unsettled"
    folder = make(tmp_path / "ledgers", MADE)
    empty = files(folder)
    limits = []
    highs = audit.highs

    def open_ended(program, time_limit):
        limits.append(time_limit)
        return stuck(program, time_limit)

    # the solver of the package, where the ledger takes it for a request that has a time
    monkeypatch.setattr(ledger, "highs", open_ended)
    asked = {"cohort": MADE, "rows": "race_ethnicity", "policy": "audited-suppression"}
    async with serving(ledgers=tmp_path / "ledgers", limit=LIMIT, within=30.0, time_limit=2.5) as client:
        told = await answer(client, "request_table", **asked)
        assert told == {
            **terms("race_ethnicity", "audited-suppression"),
            "verdict": "unsettled",
            "refusal": "unsettled",
            **NOTHING,
        }
        assert files(folder) == empty
        # every question had the time of the operator for one question, or what was left of the request
        assert limits and all(0 < each <= 2.5 for each in limits)
        # with a solver that settles its questions the same request is answered
        monkeypatch.setattr(ledger, "highs", highs)
        told = await answer(client, "request_table", **asked)
        assert (told["verdict"], told["refusal"], told["number"]) == ("pass", None, 1)


@pytest.mark.anyio
async def test_a_request_that_is_too_large_is_refused_and_the_refusal_tells_no_limit(tmp_path, monkeypatch):
    folder = make(tmp_path, MADE)
    empty = files(folder)
    asked = {"cohort": MADE, "rows": "sex", "columns": "stage_dx", "filters": {"institution": ["DFCI"]}}
    asked["policy"] = "audited-suppression"
    reached = []

    def left_open(*given, **options):
        reached.append(options)
        return ledger.Answer("unsettled")

    # no request of this test is audited: one is refused before the ledger, and the other is told as open
    monkeypatch.setattr(ledger, "add", left_open)
    async with serving(ledgers=tmp_path, limit=11) as client:
        described = await answer(client, "describe_cohort", cohort=MADE)
        levels = {each["name"]: len(each["levels"]) for each in described["variables"]}
        # by hand: 2 sexes, 2 stages and 3 institutions, so the request brings in 12 cells of the cohort
        assert (levels["sex"], levels["stage_dx"], levels["institution"]) == (2, 2, 3)
        result = await client.call_tool("request_table", asked)
        assert result.is_error is False and result.structured_content == {
            **terms("sex", "audited-suppression", "stage_dx", institution=["DFCI"]),
            "verdict": None,
            "refusal": "too_large",
            **NOTHING,
        }
        # neither the limit, 11, nor the number of cells, 12: the one number is the threshold
        assert sorted(numbers(result.structured_content)) == [5]
        assert not [told for told in strings(result.structured_content) if re.search("1[12]", told)]
        assert reached == [] and files(folder) == empty
        # list_cohorts tells the limit, and a table of 4 cells is within it
        assert (await answer(client, "list_cohorts"))["limit"] == 11
        told = await answer(
            client, "request_table", cohort=MADE, rows="sex", columns="stage_dx", policy=asked["policy"]
        )
        assert (told["verdict"], told["refusal"]) == ("unsettled", "unsettled") and len(reached) == 1
    # a request of as many cells as the limit is not too large, and the times of the operator go with it
    async with serving(ledgers=tmp_path, limit=12, within=30.0, time_limit=2.5) as client:
        told = await answer(client, "request_table", **asked)
        assert (told["verdict"], told["refusal"]) == ("unsettled", "unsettled")
        assert reached[1:] == [{"time_limit": 2.5, "within": 30.0, "solver": reached[1]["solver"]}]
        assert callable(reached[1]["solver"])
        # two filters: their variables come back in the order of the names, each with its levels in the
        # order of the cohort (by hand: 2 sexes, 3 institutions and 2 stages are 12 cells as well)
        both = {"stage_dx": ["Stage IV"], "institution": ["VICC", "DFCI"]}
        told = await answer(
            client, "request_table", cohort=MADE, rows="sex", filters=both, policy=asked["policy"]
        )
        assert told["filters"] == {"institution": ["DFCI", "VICC"], "stage_dx": ["Stage IV"]}
        assert list(told["filters"]) == ["institution", "stage_dx"] and len(reached) == 3


# ----------------------------------------------------------------------------- what is no request
@pytest.mark.anyio
async def test_what_a_cohort_does_not_have_is_an_error_in_the_words_of_the_server(tmp_path, monkeypatch):
    folder = make(tmp_path, MADE)
    make(tmp_path, PUBLIC)
    empty = files(folder)
    # nothing is counted, nothing is audited and no release is read for what is no request
    monkeypatch.setattr(model, "request", never)
    monkeypatch.setattr(ledger, "add", never)
    monkeypatch.setattr(io, "load_release", never)
    policy = {"policy": "audited-suppression"}
    async with serving(ledgers=tmp_path, limit=LIMIT) as client:
        described = await answer(client, "describe_cohort", cohort=MADE)
        names = ", ".join(variable["name"] for variable in described["variables"])
        # a variable that is no row variable of the cohort, in any of its three places
        for wrong in (
            {"rows": "sx"},
            {"rows": "sex", "columns": "sx"},
            {"rows": "sex", "filters": {"sx": ["Male"]}},
            {"rows": "record_id"},
        ):
            words = await refusal(client, "request_table", cohort=MADE, **wrong, **policy)
            name = "sx" if "record_id" not in wrong.values() else "record_id"
            assert words == (
                f"Error executing tool request_table: The cohort {MADE} has no row variable {name!r}. Its "
                f"row variables are {names}."
            )
        # the words are those of the prompt for the same mistake
        mistakes = (
            ({"rows": "sx"}, {"rows": "sx"}),
            ({"rows": "sex", "columns": "sex"}, {"rows": "sex", "columns": "sex"}),
            (
                {"rows": "sex", "filters": {"sex": ["Male"]}},
                {"rows": "sex", "filter_variable": "sex", "filter_level": "Male"},
            ),
            (
                {"rows": "institution", "columns": "sex", "filters": {"sex": ["Male"]}},
                {"rows": "institution", "columns": "sex", "filter_variable": "sex", "filter_level": "Male"},
            ),
            (
                {"rows": "sex", "filters": {"institution": ["DFCI", "dfci"]}},
                {"rows": "sex", "filter_variable": "institution", "filter_level": "dfci"},
            ),
        )
        said = []
        for asked, prompted in mistakes:
            words = await refusal(client, "request_table", cohort=MADE, **asked, **policy)
            said.append(words.removeprefix("Error executing tool request_table: "))
            assert said[-1] == await turned_down(client, "ask_for_table", cohort=MADE, **prompted)
        assert (
            said[1]
            == "A table has two different variables, and sex was given for its rows and for its columns."
        )
        assert (
            said[2] == said[3] == "The variable sex classifies the table, so it cannot be its filter as well."
        )
        assert said[4] == (
            f"The variable institution of the cohort {MADE} has no level 'dfci'. Its levels are DFCI, MSK, "
            "VICC."
        )
        # a filter names at least one level of its variable and not all of them, each once
        rule = "A filter names at least one level of its variable and not all of them."
        for chosen, words in (
            ([], f"The filter on institution names no level of the variable. {rule}"),
            (["VICC", "DFCI", "MSK"], f"The filter on institution names every level of the variable. {rule}"),
            (["MSK", "DFCI", "MSK"], "The filter on institution names its level MSK more than once."),
        ):
            told = await refusal(
                client, "request_table", cohort=MADE, rows="sex", filters={"institution": chosen}, **policy
            )
            assert told == f"Error executing tool request_table: {words}"
        # a cohort that the server does not serve, in the words of its other tools
        for name, words in (
            ("nothing", f"This server has no cohort 'nothing'. Its cohorts are {PUBLIC}, {MADE}."),
            (PUBLIC, f"The cohort {PUBLIC} is not served. {cohorts.NO_RELEASES}"),
        ):
            told = await refusal(client, "request_table", cohort=name, rows="sex", **policy)
            assert told == f"Error executing tool request_table: {words}"
            other = await refusal(client, "describe_cohort", cohort=name)
            assert other == f"Error executing tool describe_cohort: {words}"
        # a request without its policy, with a policy that the package does not have, or with levels that
        # are no list does not reach the tool
        for wrong in (
            {"rows": "sex"},
            {"rows": "sex", "policy": "primary"},
            {"rows": "sex", "policy": "audited-suppression", "filters": {"institution": "DFCI"}},
            {"policy": "audited-suppression"},
        ):
            result = await client.call_tool("request_table", {"cohort": MADE, **wrong})
            assert result.is_error is True and "request_tableArguments" in text_of(result)
        assert files(folder) == empty


@pytest.mark.anyio
async def test_another_threshold_than_that_of_the_ledger_is_refused_before_any_audit(tmp_path, monkeypatch):
    folder = make(tmp_path, MADE)
    asked = {"cohort": MADE, "rows": "sex", "policy": "audited-suppression"}
    async with serving(ledgers=tmp_path, limit=LIMIT) as client:
        # the threshold of the ledger, named or left out
        named = await answer(client, "request_table", **asked, threshold=5)
        left_out = await answer(client, "request_table", **asked)
        assert (named["threshold"], named["number"]) == (5, 1) and (
            left_out["threshold"],
            left_out["number"],
        ) == (5, 2)
        assert named["files"] == left_out["files"]
        held = files(folder)
        monkeypatch.setattr(model, "request", never)
        monkeypatch.setattr(ledger, "add", never)
        for other in (4, 6, 10, 0, -5):
            words = await refusal(client, "request_table", **asked, threshold=other)
            assert words == (
                f"Error executing tool request_table: The ledger of the cohort {MADE} has the threshold 5, "
                f"and the request names {other}. A request names the threshold of the ledger or leaves it "
                "out."
            )
        # a threshold that is no whole number does not reach the tool
        result = await client.call_tool("request_table", {**asked, "threshold": "five"})
        assert result.is_error is True and "the threshold of the ledger" not in text_of(result)
        assert files(folder) == held


@pytest.mark.anyio
async def test_an_argument_that_the_tool_does_not_declare_is_refused(tmp_path, monkeypatch):
    folder = make(tmp_path, MADE)
    empty = files(folder)
    # the SDK would leave the argument out, and the request would count the whole cohort
    monkeypatch.setattr(model, "request", never)
    monkeypatch.setattr(ledger, "add", never)
    asked = {"cohort": MADE, "rows": "sex", "policy": "audited-suppression"}
    async with serving(ledgers=tmp_path, limit=LIMIT) as client:
        declared = list((await client.list_tools()).tools[10].input_schema["properties"])
        assert declared == ARGUMENTS
        for name, value in (
            ("filtres", {"institution": ["DFCI"]}),
            ("filter", {"institution": ["DFCI"]}),
            ("Filters", {"institution": ["DFCI"]}),
            ("k", 5),
            ("zeros", "hideable"),
            ("ctx", "anything"),
        ):
            words = await refusal(client, "request_table", **asked, **{name: value})
            assert words == (
                f"Error executing tool request_table: The tool request_table takes no argument {name!r}. Its "
                f"arguments are {', '.join(ARGUMENTS)}."
            )
        # an argument that is not declared is refused before a cohort is looked at
        words = await refusal(client, "request_table", cohort="nothing", rows="sex", policy="primary", more=1)
        assert "request_tableArguments" in words
        words = await refusal(client, "request_table", **{**asked, "cohort": "nothing"}, more=1)
        assert words.endswith(
            f"The tool request_table takes no argument 'more'. Its arguments are {', '.join(ARGUMENTS)}."
        )
        assert files(folder) == empty


@pytest.mark.anyio
async def test_no_text_of_the_package_is_passed_on_where_a_ledger_cannot_take_a_request(
    tmp_path, monkeypatch
):
    make(tmp_path, MADE)
    asked = {"cohort": MADE, "rows": "sex", "policy": "audited-suppression"}
    raised = []

    def broken(*given, **options):
        raise raised[-1]

    monkeypatch.setattr(ledger, "add", broken)
    async with serving(ledgers=tmp_path, limit=LIMIT) as client:
        # a ledger that is no longer as its index records it is told in the words of the other tools
        for error in (ledger.LedgerError("release 000001: not the files of the index"), OSError("no file")):
            raised.append(error)
            words = await refusal(client, "request_table", **asked)
            assert words == (
                f"Error executing tool request_table: The cohort {MADE} is not served. {cohorts.NOT_MADE}"
            )
        # anything else that the package raises reaches a caller without its text
        raised.append(ValueError("the truth states another number of all patients than the ledger records"))
        assert await refusal(client, "request_table", **asked) == "Error executing tool request_table"


# ----------------------------------------------------------------------------- the prompt for a table
@pytest.mark.anyio
async def test_the_prompt_for_a_table_leads_on_to_the_request_where_a_server_has_a_limit(tmp_path):
    make(tmp_path, MADE)
    async with serving(ledgers=tmp_path) as plain:
        without = (await text(plain, "ask_for_table", cohort=MADE, **TABLE)).split("\n\n")
    async with serving(ledgers=tmp_path, limit=LIMIT) as client:
        tools = {tool.name for tool in (await client.list_tools()).tools}
        told = await text(client, "ask_for_table", cohort=MADE, **TABLE)
        paragraphs = told.split("\n\n")
        # by hand: the request, where the answer is to come from, and five steps, of which the first three
        # are those of a server without a limit
        assert len(paragraphs) == 7 and [part[:3] for part in paragraphs[2:]] == [
            "1. ",
            "2. ",
            "3. ",
            "4. ",
            "5. ",
        ]
        assert paragraphs[:5] == without[:5] and len(without) == 6
        assert paragraphs[5] == (
            "4. If no release of the ledger holds the table, ask for it. First ask me which policy is to "
            "make its release, audited-suppression or audited-rounding, unless I have named one. Then call "
            f"request_table for {MADE} with the rows sex, the columns stage_dx, the filter institution with "
            "the one level DFCI and that policy, and leave the threshold out."
        )
        assert paragraphs[6] == (
            "5. An answered request comes with the files of its release, which has entered the ledger: give "
            "the table as in the steps 2 and 3. A refused request comes with the kind of its refusal and "
            "with no count: say that the table was refused and of which kind, and give no count for it."
        )
        # a table of the whole cohort with rows alone names its rows and nothing else
        one_way = (await text(client, "ask_for_table", cohort=MADE, rows="sex")).split("\n\n")
        assert f"Then call request_table for {MADE} with the rows sex and that policy, and" in one_way[5]
        assert one_way[6] == paragraphs[6]
        # the prompt names the tool that the limit adds, and only tools that the server has
        named = set(TOOL.findall(told))
        assert named == {"list_audited_releases", "get_audited_release", "request_table"} <= tools
        assert not COUNTED.search(told)

"""Progress, and a caller that gives up: the two tools of a server whose work can take a while.

Everything is called through the client that the SDK connects to a server object in memory. A caller asks
for progress with a function that hears the reports, and it gives up by canceling its call. Where a test
needs a call that takes a while, a step of the work is held back until the test lets it go: the solver of the
package, where the ledger takes it, the counting of a table, or the step of the ledger. So no test waits for
a time to pass, and each wait for another thread has an end. The ledgers are made in a folder of the test with
``geniekit ledger make``, under the names of synthetic cohorts. No release of real patients is read.
"""

from __future__ import annotations

import logging
import re
import threading
import time

import pytest

from geniekit.aggregate import audit, ledger, model

from .test_audit_ledger import files
from .test_server_cohorts import COUNTED, MADE, answer, make, serving
from .test_server_requests import LIMIT, NOTHING, terms, texts
from .test_server_tables import SERVED, by_hand, first, holding

pytest.importorskip("mcp", reason="the server needs the SDK that the extra mcp brings")
pytest.importorskip("scipy.optimize", reason="the audit solves integer programs with SciPy")

import anyio

from geniekit.server import Settings, cohorts, tables

SHORT = 0.1  # seconds between two reports of progress where a test waits for some
TICK = 0.02  # seconds: more than the resolution of the clock by which an event loop wakes what sleeps
WAIT = 60  # seconds: the longest that a test waits for another thread

# a request whose audit puts questions to the solver, and one whose audit puts none
ASKED = {"cohort": MADE, "rows": "race_ethnicity", "policy": "audited-suppression"}
PLAIN = {"cohort": MADE, "rows": "sex", "policy": "audited-suppression"}

# what the audit of the two releases of the ledger tests gives when it is settled
AUDITED = {"cohort": SERVED, "verdict": "pass", "threshold": 5, "cohort_size": 720, "releases": 2}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def listening(enough: int = 3):
    """What a caller hears of the progress of its call, and an event for the report that a test waits for.

    Given back: the reports, each as its value, its total, its message and the time at which it came, the
    event, which is set at the report with the number ``enough``, and the function that a call takes to hear
    its reports.
    """
    reports: list[tuple[float, float | None, str | None, float]] = []
    heard = threading.Event()

    async def hear(progress: float, total: float | None, message: str | None) -> None:
        reports.append((progress, total, message, time.monotonic()))
        if len(reports) == enough:
            heard.set()

    return reports, heard, hear


def held_back(monkeypatch, go: threading.Event):
    """Put a solver in the place of that of the package which holds its first question back until ``go``.

    It stands where the ledger takes the solver for an audit that has a time. Given back: the time of every
    question that reached it, an event that is set when the first question has, and whether ``go`` came
    before the wait for it ended.
    """
    put: list[float | None] = []
    reached = threading.Event()
    in_time: list[bool] = []
    highs = audit.highs

    def solver(program, time_limit):
        put.append(time_limit)
        if len(put) == 1:
            reached.set()
            in_time.append(go.wait(WAIT))
        return highs(program, time_limit)

    monkeypatch.setattr(ledger, "highs", solver)
    return put, reached, in_time


def kept(monkeypatch, name: str) -> list:
    """Keep what the work of a tool gives back in its worker thread, also where it reaches no caller."""
    work = getattr(tables.Tables, name)
    given_back: list = []

    def watched(self, *given):
        given_back.append(work(self, *given))
        return given_back[-1]

    monkeypatch.setattr(tables.Tables, name, watched)
    return given_back


async def until(event: threading.Event) -> None:
    """Wait for what another thread does, without holding the server."""
    ends = time.monotonic() + WAIT
    while not event.is_set():
        assert time.monotonic() < ends, "what the test waits for did not happen in time"
        await anyio.sleep(0.01)


async def gives_up(client, tool: str, arguments: dict, at: threading.Event, go: threading.Event) -> bool:
    """Call a tool as a caller who gives up when ``at`` is set, and say whether the call ended as canceled.

    ``go`` is set once the caller has given up, so that the work goes on from where a test held it back.
    """

    async def give_up(scope: anyio.CancelScope) -> None:
        await until(at)
        scope.cancel()
        go.set()

    async with anyio.create_task_group() as group:
        with anyio.CancelScope() as scope:
            group.start_soon(give_up, scope)
            await client.call_tool(tool, arguments)
        group.cancel_scope.cancel()
    return scope.cancelled_caught


def told_the_time(reports: list, started: float) -> None:
    """Check the reports of a call that began at ``started``: the seconds since then, and nothing else."""
    values = [progress for progress, _, _, _ in reports]
    # the value of a report is its number times the interval: it grows with every report, and it holds
    # nothing that depends on the work
    assert values == [number * SHORT for number in range(1, len(values) + 1)]
    # no report runs ahead of the clock: as much time as its value says has passed when it comes
    assert all(came - started >= value - TICK for value, _, _, came in reports)
    assert {(total, message) for _, total, message, _ in reports} == {(None, tables.WORKING)}


# ----------------------------------------------------------------------------- progress
@pytest.mark.anyio
async def test_a_request_tells_its_caller_how_much_time_has_passed_and_nothing_else(tmp_path, monkeypatch):
    # the same request from a caller that asks for no progress, in a ledger that the test keeps
    make(tmp_path / "plain", MADE)
    async with serving(ledgers=tmp_path / "plain", limit=LIMIT) as client:
        plain = await answer(client, "request_table", **ASKED)
    assert (plain["verdict"], plain["number"]) == ("pass", 1)
    folder = make(tmp_path / "ledgers", MADE)
    monkeypatch.setattr(tables, "INTERVAL", SHORT)
    reports, enough, hear = listening()
    put, _, in_time = held_back(monkeypatch, enough)
    async with serving(ledgers=tmp_path / "ledgers", limit=LIMIT) as client:
        started = time.monotonic()
        result = await client.call_tool("request_table", ASKED, progress_callback=hear)
        # three reports came before the first question of the audit was answered: a report follows the
        # clock and no step of the work
        assert in_time == [True] and len(reports) >= 3 and len(put) > 1
        told_the_time(reports, started)
        # the answer is the one that a caller without progress gets, and the release has entered the ledger
        assert result.is_error is False and result.structured_content == plain
        assert texts(folder, 1) == plain["files"]
        # no report follows the answer
        heard = len(reports)
        await anyio.sleep(3 * SHORT)
        assert len(reports) == heard
    # the words of a report are fixed, and they hold no number at all
    assert tables.WORKING and not re.search(r"\d", tables.WORKING) and not COUNTED.search(tables.WORKING)


@pytest.mark.anyio
async def test_the_audit_of_a_cohort_tells_its_caller_how_much_time_has_passed_and_nothing_else(
    tmp_path, monkeypatch
):
    folder = holding(tmp_path, first(), by_hand())
    before = files(folder)
    monkeypatch.setattr(tables, "INTERVAL", SHORT)
    reports, enough, hear = listening()
    put, _, in_time = held_back(monkeypatch, enough)
    async with serving(ledgers=tmp_path) as client:
        started = time.monotonic()
        result = await client.call_tool("audit_cohort", {"cohort": SERVED}, progress_callback=hear)
        assert in_time == [True] and len(reports) >= 3 and len(put) > 1
        told_the_time(reports, started)
        # the verdict is the one of an audit that no one hears of, and nothing else of the audit is told
        assert result.is_error is False and result.structured_content == AUDITED
        assert await answer(client, "audit_cohort", cohort=SERVED) == AUDITED
        heard = len(reports)
        await anyio.sleep(3 * SHORT)
        assert len(reports) == heard
    # nothing is written
    assert files(folder) == before


@pytest.mark.anyio
async def test_a_call_that_is_answered_within_the_interval_sends_no_report(tmp_path, monkeypatch):
    make(tmp_path, MADE)
    holding(tmp_path, first(), by_hand())
    # a report comes every second, and the first one after as long
    assert tables.INTERVAL == 1.0
    monkeypatch.setattr(tables, "INTERVAL", WAIT)
    reports, _, hear = listening()
    async with serving(ledgers=tmp_path, limit=LIMIT) as client:
        for tool, arguments in (("request_table", ASKED), ("audit_cohort", {"cohort": SERVED})):
            result = await client.call_tool(tool, arguments, progress_callback=hear)
            assert result.is_error is False and result.structured_content["verdict"] == "pass"
    assert reports == []


@pytest.mark.anyio
async def test_the_server_answers_other_calls_while_a_request_is_in_work(tmp_path, monkeypatch):
    make(tmp_path, MADE)
    go = threading.Event()
    _, reached, in_time = held_back(monkeypatch, go)
    told = {}
    async with serving(ledgers=tmp_path, limit=LIMIT) as client:

        async def ask() -> None:
            told["table"] = await answer(client, "request_table", **ASKED)

        async with anyio.create_task_group() as group:
            group.start_soon(ask)
            await until(reached)
            # the first question of the request is with the solver, and a tool that needs no ledger answers
            told["releases"] = await answer(client, "list_public_releases")
            assert "table" not in told
            go.set()
    assert in_time == [True] and told["releases"]["releases"]
    assert (told["table"]["verdict"], told["table"]["number"]) == ("pass", 1)


# ----------------------------------------------------------------------------- a caller that gives up
@pytest.mark.anyio
async def test_a_request_whose_caller_gives_up_puts_no_further_question_and_enters_nothing(
    tmp_path, monkeypatch
):
    folder = make(tmp_path, MADE)
    empty = files(folder)
    go = threading.Event()
    put, reached, in_time = held_back(monkeypatch, go)
    given_back = kept(monkeypatch, "_request")
    async with serving(ledgers=tmp_path, limit=LIMIT) as client:
        # the caller gives up while the first question of the audit is with the solver
        assert await gives_up(client, "request_table", ASKED, reached, go) is True
        # that question was answered, and no further one reached the solver of the package
        assert in_time == [True] and len(put) == 1
        # the request was left open, which no one was told, and the ledger is as it was
        (left,) = given_back
        assert left.model_dump() == {
            **terms("race_ethnicity", "audited-suppression"),
            "verdict": "unsettled",
            "refusal": "unsettled",
            **NOTHING,
        }
        assert files(folder) == empty
        # the server answers the next call: the same request from a caller that waits is answered, and its
        # audit puts more than the one question
        told = await answer(client, "request_table", **ASKED)
        assert (told["verdict"], told["refusal"], told["number"]) == ("pass", None, 1) and len(put) > 2


@pytest.mark.anyio
async def test_an_audit_whose_caller_gives_up_puts_no_further_question(tmp_path, monkeypatch):
    folder = holding(tmp_path, first(), by_hand())
    before = files(folder)
    go = threading.Event()
    put, reached, in_time = held_back(monkeypatch, go)
    given_back = kept(monkeypatch, "_audit")
    async with serving(ledgers=tmp_path) as client:
        assert await gives_up(client, "audit_cohort", {"cohort": SERVED}, reached, go) is True
        assert in_time == [True] and len(put) == 1
        # the audit was left open, which no one was told
        (left,) = given_back
        assert left.model_dump() == {**AUDITED, "verdict": "unsettled"}
        # with its questions answered, the audit of a caller that waits is settled
        assert await answer(client, "audit_cohort", cohort=SERVED) == AUDITED
        assert len(put) > 2
    assert files(folder) == before


@pytest.mark.anyio
async def test_a_request_whose_caller_gave_up_while_it_was_counted_does_not_reach_the_ledger(
    tmp_path, monkeypatch
):
    folder = make(tmp_path, MADE)
    empty = files(folder)
    counting, go = threading.Event(), threading.Event()
    count, add = model.request, ledger.add
    reached = []

    def slow(*given, **options):
        counting.set()
        assert go.wait(WAIT)
        return count(*given, **options)

    def recorded(*given, **options):
        reached.append(options)
        return add(*given, **options)

    monkeypatch.setattr(model, "request", slow)
    monkeypatch.setattr(ledger, "add", recorded)
    given_back = kept(monkeypatch, "_request")
    async with serving(ledgers=tmp_path, limit=LIMIT) as client:
        # the audit of this request puts no question, so no solver would stop it once the ledger has it
        assert await gives_up(client, "request_table", PLAIN, counting, go) is True
        (left,) = given_back
        assert (left.verdict, left.refusal, left.number) == ("unsettled", "unsettled", None)
        assert reached == [] and files(folder) == empty
        # the same request from a caller that waits is answered
        told = await answer(client, "request_table", **PLAIN)
        assert (told["verdict"], told["number"]) == ("pass", 1) and len(reached) == 1


@pytest.mark.anyio
async def test_a_request_that_puts_no_further_question_enters_its_release_though_no_one_receives_it(
    tmp_path, monkeypatch
):
    folder = make(tmp_path, MADE)
    inside, go = threading.Event(), threading.Event()
    add = ledger.add
    put = []

    def late(*given, **options):
        inside.set()
        assert go.wait(WAIT)
        return add(*given, **options)

    def counted(program, time_limit):
        put.append(time_limit)
        return audit.highs(program, time_limit)

    monkeypatch.setattr(ledger, "add", late)
    monkeypatch.setattr(ledger, "highs", counted)
    given_back = kept(monkeypatch, "_request")
    async with serving(ledgers=tmp_path, limit=LIMIT) as client:
        # the caller gives up when the ledger has the request, whose audit puts no question to the solver
        assert await gives_up(client, "request_table", PLAIN, inside, go) is True
        assert put == []
        # nothing stopped the request: its release has entered the ledger, and no one received it
        (entered,) = given_back
        assert (entered.verdict, entered.refusal, entered.number) == ("pass", None, 1)
        assert ledger.read(folder).digests == (entered.sha256,) and texts(folder, 1) == entered.files
        # the ledger tells it as any other release, so a caller looks there before it asks again
        listed = await answer(client, "list_audited_releases", cohort=MADE)
        assert [(each["number"], each["sha256"]) for each in listed["releases"]] == [(1, entered.sha256)]
        again = await answer(client, "get_audited_release", cohort=MADE, number=1)
        assert again["files"] == entered.files


@pytest.mark.anyio
async def test_what_the_work_raises_is_logged_also_where_its_caller_has_given_up(
    tmp_path, monkeypatch, caplog
):
    folder = make(tmp_path, MADE)
    empty = files(folder)
    inside, go = threading.Event(), threading.Event()
    raised = ValueError("the ledger was given what it does not take")

    def broken(*given, **options):
        inside.set()
        assert go.wait(WAIT)
        raise raised

    monkeypatch.setattr(ledger, "add", broken)
    async with serving(ledgers=tmp_path, limit=LIMIT) as client:
        with caplog.at_level(logging.ERROR):
            await gives_up(client, "request_table", PLAIN, inside, go)
        # giving up does not hide a failure of the work from the log of the server
        logged = [record.exc_info[1] for record in caplog.records if record.exc_info]
        assert any(error is raised or getattr(error, "__cause__", None) is raised for error in logged)
    assert files(folder) == empty


# ----------------------------------------------------------------------------- a call from Python
@pytest.mark.anyio
async def test_the_two_tools_answer_a_call_from_python_which_has_no_context(tmp_path, monkeypatch):
    folder = make(tmp_path, MADE)
    holding(tmp_path, first(), by_hand())
    settings = Settings(ledgers=tmp_path, limit=LIMIT)
    held = tables.Tables(settings, cohorts.Cohorts(settings))
    # the audit takes longer than the interval of the reports, and there is no one to report to
    monkeypatch.setattr(tables, "INTERVAL", SHORT / 10)
    highs = audit.highs
    put = []

    def slow(program, time_limit):
        put.append(time_limit)
        if len(put) == 1:
            time.sleep(SHORT)
        return highs(program, time_limit)

    monkeypatch.setattr(ledger, "highs", slow)
    audited = await held.audit_cohort(SERVED)
    assert audited.model_dump() == AUDITED and len(put) > 1
    requested = await held.request_table(MADE, "sex", policy="audited-suppression")
    assert requested.model_dump() == {
        **terms("sex", "audited-suppression"),
        "verdict": "pass",
        "refusal": None,
        "number": 1,
        "sha256": ledger.digest(folder / "releases" / "000001"),
        "files": texts(folder, 1),
    }


# ----------------------------------------------------------------------------- the threads of the solver
def solvers() -> set[threading.Thread]:
    """The threads in which a server calls the solver, as far as any was started in this process."""
    return {thread for thread in threading.enumerate() if thread.name.startswith("geniekit solver")}


@pytest.mark.anyio
async def test_the_solver_is_called_in_threads_that_never_end_and_not_in_the_thread_of_a_call(
    tmp_path, monkeypatch
):
    make(tmp_path, MADE)
    holding(tmp_path, first(), by_hand())
    asked: list[threading.Thread] = []
    worked: list[threading.Thread] = []
    highs, request, audited = audit.highs, tables.Tables._request, tables.Tables._audit

    def solver(program, time_limit):
        asked.append(threading.current_thread())
        return highs(program, time_limit)

    def requesting(self, *given):
        worked.append(threading.current_thread())
        return request(self, *given)

    def auditing(self, *given):
        worked.append(threading.current_thread())
        return audited(self, *given)

    monkeypatch.setattr(ledger, "highs", solver)
    monkeypatch.setattr(tables.Tables, "_request", requesting)
    monkeypatch.setattr(tables.Tables, "_audit", auditing)
    async with serving(ledgers=tmp_path, limit=LIMIT) as client:
        assert (await answer(client, "request_table", **ASKED))["verdict"] == "pass"
        assert await answer(client, "audit_cohort", cohort=SERVED) == AUDITED
    # both audits put questions, and each tool did its work in a worker thread, as before
    assert len(asked) > 4 and len(worked) == 2
    assert threading.main_thread() not in worked and threading.main_thread() not in asked
    # no question reached the solver in the thread of a call, which ends sooner or later
    assert not set(asked) & set(worked)
    # every question reached it in a thread of the server that stays: a daemon thread that still lives
    assert set(asked) <= solvers()
    assert all(thread.daemon and thread.is_alive() for thread in asked)
    # a call from Python, which has no caller, is answered the same way
    del asked[:]
    rows = ((0, 1), (1, 1))  # the sum of two unknowns, each from 0 to 5
    settled = audit.Program(keys=("a", "b"), lower=(0, 0), upper=(5, 5), rows=((rows, 3, 3),))
    status, values = tables._solver(None)(settled, None)
    assert status == audit.FEASIBLE and round(sum(values)) == 3
    too_much = audit.Program(keys=("a", "b"), lower=(0, 0), upper=(5, 5), rows=((rows, 20, None),))
    assert tables._solver(None)(too_much, None) == (audit.INFEASIBLE, None)
    assert len(asked) == 2 and set(asked) <= solvers() and threading.current_thread() not in asked


def test_the_threads_of_the_solver_take_questions_at_once_and_stay_for_the_next():
    own = tables._Solvers()  # threads of its own, apart from those that the servers of the other tests share
    inside, go = threading.Event(), threading.Event()
    given: list = []

    def slow():
        inside.set()
        return go.wait(WAIT), threading.current_thread()

    asking = threading.Thread(target=lambda: given.append(own.ask(slow)), daemon=True)
    asking.start()
    assert inside.wait(WAIT)
    # a second question does not wait behind the first: it is answered while that one is held back
    quick = own.ask(threading.current_thread)
    assert given == [] and own._started == 2
    go.set()
    asking.join(WAIT)
    ((in_time, held),) = given
    assert in_time is True and quick is not held and threading.current_thread() not in (quick, held)
    assert {quick, held} <= solvers() and quick.daemon and held.daemon
    # the thread that asked has ended, and the threads that answered have not
    assert not asking.is_alive() and held.is_alive() and quick.is_alive()
    # a later question goes to a thread that is free, and no thread is started for it
    assert all(own.ask(threading.current_thread) in (quick, held) for _ in range(20))
    assert own._started == 2
    # what a question raises is raised for the one who asked, and its thread stays for the next question
    for _ in range(4):
        with pytest.raises(ZeroDivisionError):
            own.ask(lambda: 1 / 0)
    assert own.ask(lambda: 7) == 7
    assert own._started == 2 and held.is_alive() and quick.is_alive()

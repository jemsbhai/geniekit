"""The ledger of a cohort: the releases that were given out, held on disk and audited together.

A ledger is made for one cohort with its threshold and its number of patients. A request is answered in one
step under the lock of the ledger: the policy makes its release with every release of the ledger standing,
and the release enters only when the audit of all of them passes. A refused request leaves the ledger as it
was. The tests also change the files of a ledger by hand, stop a step between its writes, and let a second
thread and a second process ask while a step has the lock.

The truths and releases are written by hand, most of them in the tests of filtered populations and of
audited suppression. No real cohort is read, and one test counts a synthetic one. Every wait for another
thread or process has a time limit.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from geniekit import aggregate, harmonize, synthetic
from geniekit.aggregate import audit, ledger, model, policies, release

from .test_audit_filter import SEX, STAGE, by_sex_and_stage, everyone, stage_of_women, stage_truth
from .test_audit_policies import cell, one_way, true_for, twelve, two_way
from .test_audit_suppression import line

pytest.importorskip("scipy.optimize", reason="the audit solves integer programs with SciPy")

# seconds: the longest that a test waits for another thread or process, and the wait of a caller that gives up
WAIT = 120
SHORT = 0.3


# ----------------------------------------------------------------------------- constructed ledgers
def whole() -> model.Truth:
    """Sex by stage of 720 patients, of whom 3 women are at stage I: the truth of the filter tests."""
    table = two_way(
        "all",
        "sex",
        SEX,
        "stage",
        STAGE,
        [[3, 60, 51, 280, 394], [6, 18, 22, 280, 326], [9, 78, 73, 560, 720]],
    )
    return model.Truth("TEST v1", "patient", {"all": everyone()}, {"sex_by_stage": table})


def new(place: Path, size: int = 720, **settings) -> Path:
    """A new ledger of the test cohort at k = 5, in the folder ``ledger`` of a place."""
    folder = place / "ledger"
    ledger.make(folder, **({"cohort": "TEST v1", "k": 5, "cohort_size": size} | settings))
    return folder


def two_releases(place: Path) -> Path:
    """A ledger with the table of all patients, made beforehand, and the slice that the policy makes then."""
    folder = new(place)
    assert ledger.admit(folder, by_sex_and_stage()).number == 1
    assert ledger.add(folder, stage_truth(), "audited-suppression").number == 2
    return folder


def files(folder: Path) -> dict[str, bytes | None]:
    """Everything in a folder: the bytes of each file, and None for a folder."""
    return {
        path.relative_to(folder).as_posix(): path.read_bytes() if path.is_file() else None
        for path in sorted(folder.rglob("*"))
    }


def index(folder: Path) -> dict:
    return json.loads((folder / "ledger.json").read_text(encoding="utf-8"))


def edit(path: Path, old: str, new_text: str) -> None:
    """Replace a text in a file, which has to hold it."""
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new_text), encoding="utf-8", newline="\n")


def never(program, time_limit):
    raise AssertionError("nothing is to be audited here")


# ----------------------------------------------------------------------------- making a ledger
def test_a_ledger_is_made_in_a_new_or_empty_folder(tmp_path):
    folder = new(tmp_path)
    assert sorted(files(folder)) == ["ledger.json", "ledger.lock", "releases"]
    assert index(folder) == {
        "format": "geniekit-ledger/1",
        "cohort": "TEST v1",
        "unit": "patient",
        "k": 5,
        "cohort_size": 720,
        "releases": [],
    }
    assert ledger.read(folder) == ledger.Ledger("TEST v1", "patient", 5, 720)
    with pytest.raises(ValueError, match="nothing to audit"):
        ledger.read(folder).audit()
    # an empty folder will do, and the unit and the threshold are what the one who makes the ledger says
    (tmp_path / "empty").mkdir()
    ledger.make(tmp_path / "empty", cohort="TEST v1", k=11, cohort_size=720, unit="index cancer")
    assert ledger.read(tmp_path / "empty") == ledger.Ledger("TEST v1", "index cancer", 11, 720)


def test_a_ledger_is_not_made_over_something_or_with_settings_that_do_not_fit(tmp_path):
    settings = {"cohort": "TEST v1", "k": 5, "cohort_size": 720}
    folder = new(tmp_path)
    before = files(folder)
    with pytest.raises(FileExistsError):
        ledger.make(folder, **settings)
    (tmp_path / "file").write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError):
        ledger.make(tmp_path / "file", **settings)
    assert files(folder) == before
    for wrong in ({"k": 2}, {"cohort_size": 0}, {"cohort": ""}, {"unit": " patient"}):
        with pytest.raises(ValueError):
            ledger.make(tmp_path / "other", **(settings | wrong))
    for wrong in ({"k": 5.0}, {"k": True}, {"cohort_size": "720"}):
        with pytest.raises(TypeError):
            ledger.make(tmp_path / "other", **(settings | wrong))
    assert not (tmp_path / "other").exists()
    # a folder that is no ledger, and one that is not there
    (tmp_path / "plain").mkdir()
    for place in (tmp_path / "plain", tmp_path / "nowhere"):
        with pytest.raises(ledger.LedgerError, match="not a ledger"):
            ledger.read(place)
        with pytest.raises(ledger.LedgerError, match="not a ledger"):
            ledger.add(place, whole(), "audited-suppression", solver=never)
        with pytest.raises(ledger.LedgerError, match="not a ledger"):
            ledger.admit(place, by_sex_and_stage(), solver=never)
    assert not (tmp_path / "nowhere").exists() and not any((tmp_path / "plain").iterdir())


# ----------------------------------------------------------------------------- the step
def test_on_an_empty_ledger_the_release_is_the_one_that_the_policy_makes_alone(tmp_path):
    folder = new(tmp_path)
    alone, report = policies.audited_suppression(whole(), 5, cohort_size=720)
    answer = ledger.add(folder, whole(), "audited-suppression")
    assert answer.answered and answer.verdict == "pass" and answer.number == 1
    assert answer.release == alone and true_for(answer.release, whole(), 720)
    assert dict(answer.audit.result.findings) == dict(report.result.findings)
    # the release is on disk as it was answered, and the index records it
    entered = folder / "releases" / "000001"
    assert release.read(entered) == alone
    assert index(folder)["releases"] == [{"number": 1, "sha256": ledger.digest(entered)}]
    state = ledger.read(folder)
    assert state.releases == (alone,) and state.digests == (ledger.digest(entered),)
    assert sorted(entry.name for entry in folder.iterdir()) == ["ledger.json", "ledger.lock", "releases"]
    # the options of a policy are passed on to it
    other = new(tmp_path / "other")
    rounded = ledger.add(other, whole(), "audited-rounding", zeros="hideable", base=5)
    expected, _ = policies.audited_rounding(whole(), 5, base=5, cohort_size=720, zeros="hideable")
    assert rounded.release == expected and rounded.release.hidden == (0, None)


def test_a_release_enters_only_when_it_passes_with_those_that_stand(tmp_path):
    folder = new(tmp_path)
    first = by_sex_and_stage()  # made beforehand: four cells are hidden around the 3 women at stage I
    assert ledger.admit(folder, first).number == 1
    # the slice that the policy makes alone passes alone, and it shows the 60 that the first release hides
    alone, report = policies.audited_suppression(stage_truth(), 5, cohort_size=720)
    assert report.passes is True and release.audit(first, alone, cohort_size=720).passes is False
    before = files(folder)
    refused = ledger.admit(folder, alone)
    assert refused.verdict == "fail" and not refused.answered and refused.number is None
    assert refused.audit.releases == 2 and files(folder) == before
    # through the ledger the policy makes the slice with the first release standing
    answer = ledger.add(folder, stage_truth(), "audited-suppression")
    assert answer.verdict == "pass" and answer.number == 2
    assert answer.release.tables["stage_women"] == one_way(
        "women", "stage", STAGE, [None, None, None, 280, 394]
    )
    standing, _ = policies.audited_suppression(stage_truth(), 5, cohort_size=720, standing=[first])
    assert answer.release == standing and true_for(answer.release, stage_truth(), 720)
    # everything that the ledger holds passes together, as it is read back from disk
    state = ledger.read(folder)
    assert state.releases == (first, answer.release)
    again = state.audit()
    assert again.passes is True and again.releases == 2 and again.k == 5 and again.cohort_size == 720
    assert dict(again.result.findings) == dict(answer.audit.result.findings)


def test_a_refused_request_leaves_the_ledger_as_it_was(tmp_path):
    folder = new(tmp_path, 12)
    empty = files(folder)
    # with zeros shown the twelve patients cannot pass: every total of a stage is known to be at least 2
    refused = ledger.add(folder, twelve(), "audited-suppression")
    assert refused.verdict == "fail" and refused.release is None and refused.number is None
    assert refused.audit.passes is False and files(folder) == empty
    assert ledger.add(folder, twelve(), "audited-rounding").verdict == "fail" and files(folder) == empty

    def stuck(program, time_limit):
        return audit.LIMIT, None

    # a solver that settles nothing leaves the audit open, and the request is refused as unsettled
    refused = ledger.add(folder, twelve(), "audited-suppression", zeros="hideable", solver=stuck)
    assert refused.verdict == "unsettled" and not refused.answered and refused.audit.passes is None
    assert files(folder) == empty
    # the same request is answered once its questions are settled, and a later refusal changes nothing
    answer = ledger.add(folder, twelve(), "audited-suppression", zeros="hideable")
    assert answer.verdict == "pass" and answer.number == 1
    held = files(folder)
    assert ledger.add(folder, twelve(), "audited-suppression").verdict == "fail" and files(folder) == held
    assert ledger.admit(folder, policies.primary(twelve(), 5)).verdict == "fail" and files(folder) == held
    assert ledger.read(folder).releases == (answer.release,)


def test_a_request_is_refused_once_its_time_has_passed(tmp_path):
    folder = new(tmp_path, 87)
    limits = []

    def slow(program, time_limit):
        limits.append(time_limit)
        time.sleep(2.5)
        return audit.highs(program, time_limit)

    refused = ledger.add(folder, line(3, 17, 17, 50), "audited-suppression", within=2.0, solver=slow)
    # the first question took longer than the request has, so no further question reached the solver
    assert refused.verdict == "unsettled" and not refused.answered and refused.audit.passes is None
    assert len(limits) == 1 and 0 < limits[0] <= 2.0
    assert ledger.read(folder).releases == ()
    limits.clear()

    def quick(program, time_limit):
        limits.append(time_limit)
        return audit.highs(program, time_limit)

    # a question gets the time limit of one question while that is the shorter one
    answer = ledger.add(
        folder, line(3, 17, 17, 50), "audited-suppression", time_limit=1.5, within=WAIT, solver=quick
    )
    assert answer.verdict == "pass" and answer.number == 1 and set(limits) == {1.5}
    for within in (0, -1, True, "1"):
        with pytest.raises(ValueError, match="within"):
            ledger.add(folder, line(3, 17, 17, 50), "audited-suppression", within=within, solver=never)
        with pytest.raises(ValueError, match="within"):
            ledger.admit(folder, policies.primary(line(3, 17, 17, 50), 5), within=within, solver=never)
        with pytest.raises(ValueError, match="within"):
            ledger.read(folder, within=within)


def test_the_audit_of_a_ledger_is_left_open_once_its_time_has_passed(tmp_path):
    state = ledger.read(two_releases(tmp_path))
    settled = state.audit()
    assert settled.passes is True and settled.releases == 2
    limits = []

    def slow(program, time_limit):
        limits.append(time_limit)
        time.sleep(1.5)
        return audit.highs(program, time_limit)

    # the first question took longer than the audit has, so no further question reached the solver
    left_open = state.audit(within=1.0, solver=slow)
    assert left_open.verdict == "unsettled" and left_open.passes is None and left_open.releases == 2
    assert len(limits) == 1 and 0 < limits[0] <= 1.0
    limits.clear()

    def quick(program, time_limit):
        limits.append(time_limit)
        return audit.highs(program, time_limit)

    # with time enough the audit is the one that has no time, and a question gets the time limit of one
    # question while that is the shorter one
    in_time = state.audit(within=WAIT, time_limit=1.5, solver=quick)
    assert in_time.passes is True and dict(in_time.result.findings) == dict(settled.result.findings)
    assert len(limits) > 1 and set(limits) == {1.5}
    # the solver of the package is held to the time as well
    assert state.audit(within=WAIT).passes is True
    for within in (0, -1, True, "1"):
        with pytest.raises(ValueError, match="within"):
            state.audit(within=within, solver=never)
    # a ledger without a release has nothing to audit, with a time as without one
    with pytest.raises(ValueError, match="nothing to audit"):
        ledger.read(new(tmp_path / "empty")).audit(within=WAIT)


def test_both_audited_policies_share_one_ledger(tmp_path):
    folder = new(tmp_path)
    assert ledger.admit(folder, by_sex_and_stage()).number == 1
    rounded = ledger.add(folder, stage_truth(), "audited-rounding", zeros="hideable")
    assert rounded.verdict == "pass" and rounded.number == 2
    assert rounded.release.policy == "audited-rounding" and rounded.release.margins == release.SUMMED
    assert rounded.release.tables["stage_women"].counts[cell("women", stage="I")] is None
    state = ledger.read(folder)
    assert [made.policy for made in state.releases] == ["audited-suppression", "audited-rounding"]
    assert state.audit().passes is True


def test_what_is_not_of_the_ledger_is_refused_before_any_audit(tmp_path):
    folder = new(tmp_path)
    assert ledger.add(folder, whole(), "audited-suppression").number == 1
    held = files(folder)
    for changed in ({"cohort": "OTHER v1"}, {"unit": "index cancer"}):
        with pytest.raises(ValueError, match="another cohort or unit"):
            ledger.add(folder, dataclasses.replace(whole(), **changed), "audited-suppression", solver=never)
    # a truth that states another number of all patients than the ledger records
    fewer = model.Truth(
        "TEST v1",
        "patient",
        {"all": everyone(sex=SEX)},
        {"sex": one_way("all", "sex", SEX, [394, 325, 719])},
    )
    with pytest.raises(ValueError, match="number of all patients"):
        ledger.add(folder, fewer, "audited-suppression", solver=never)
    # there is no default policy, and the two audited ones go by their names
    for policy in ("primary", "round-summed", "", None, ["audited-suppression"]):
        with pytest.raises(ValueError, match="policy"):
            ledger.add(folder, whole(), policy, solver=never)
    with pytest.raises(TypeError):
        ledger.add(folder, whole())
    with pytest.raises(ValueError, match="no base"):
        ledger.add(folder, whole(), "audited-suppression", base=5, solver=never)
    with pytest.raises(ValueError, match="zeros"):
        ledger.add(folder, whole(), "audited-suppression", zeros="hidden", solver=never)
    with pytest.raises(ValueError, match="not a truth"):
        ledger.add(folder, policies.primary(whole(), 5), "audited-suppression", solver=never)
    # a release of another cohort, of another unit, and one that declares another threshold
    made = by_sex_and_stage()
    for changed in ({"cohort": "OTHER v1"}, {"unit": "index cancer"}):
        with pytest.raises(ValueError, match="another cohort or unit"):
            ledger.admit(folder, dataclasses.replace(made, **changed), solver=never)
    with pytest.raises(ValueError, match="threshold"):
        ledger.admit(folder, dataclasses.replace(made, k=11), solver=never)
    with pytest.raises(release.FormatError):
        ledger.admit(folder, tmp_path / "nowhere", solver=never)
    assert files(folder) == held


def test_a_release_that_was_made_beforehand_is_admitted_as_it_is(tmp_path):
    folder = new(tmp_path)
    first = by_sex_and_stage()
    release.write(first, tmp_path / "made")
    answer = ledger.admit(folder, tmp_path / "made")
    assert answer.verdict == "pass" and answer.number == 1 and answer.release == first
    assert answer.audit.releases == 1 and answer.audit.cohort_size == 720
    # the ledger holds the release as it was given: no count is changed, and here not a byte
    assert release.read(folder / "releases" / "000001") == first
    assert files(folder / "releases" / "000001") == files(tmp_path / "made")
    # whatever policy made it, it enters when it passes with the releases that stand
    second = dataclasses.replace(stage_of_women([None, None, None, 280, 394]), policy="made by hand")
    answer = ledger.admit(folder, second)
    assert answer.verdict == "pass" and answer.number == 2
    assert ledger.read(folder).releases == (first, second)
    # a folder that holds more than a release is malformed, and nothing is audited
    held = files(folder)
    (tmp_path / "made" / "notes.txt").write_text("x", encoding="utf-8")
    with pytest.raises(release.FormatError):
        ledger.admit(folder, tmp_path / "made", solver=never)
    assert files(folder) == held


def test_the_same_requests_leave_the_same_files(tmp_path):
    left = []
    for name in ("one", "two"):
        folder = two_releases(tmp_path / name)
        assert ledger.add(folder, whole(), "audited-rounding", zeros="hideable").number == 3
        left.append(files(folder))
    assert left[0] == left[1] and "releases/000003/tables/sex_by_stage.csv" in left[0]
    assert left[0]["ledger.lock"] == b""


# the SHA-256 of the folder that the next test writes, worked out once and kept
PINNED = "0cd878c4c552548083acd84a44e8ee772c5e27a2a4bb708f95f3b375f1d68ff8"


def test_the_sha256_of_a_release_is_taken_over_its_files(tmp_path):
    folder = tmp_path / "some"
    (folder / "tables").mkdir(parents=True)
    (folder / "release.json").write_bytes(b"{}\n")
    (folder / "tables" / "v.csv").write_bytes(b"v,count\n")
    # one line for each file: its path with / between the parts, a space and the SHA-256 of its bytes
    lines = [
        "release.json " + hashlib.sha256(b"{}\n").hexdigest() + "\n",
        "tables/v.csv " + hashlib.sha256(b"v,count\n").hexdigest() + "\n",
    ]
    expected = hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()
    assert ledger.digest(folder) == expected == PINNED
    # a changed byte and a further file change it
    (folder / "tables" / "v.csv").write_bytes(b"v,count \n")
    changed = ledger.digest(folder)
    (folder / "tables" / "w.csv").write_bytes(b"")
    assert len({expected, changed, ledger.digest(folder)}) == 3


def test_the_files_of_a_release_are_given_as_the_ledger_holds_them(tmp_path):
    folder = two_releases(tmp_path)
    before = files(folder)
    first = ledger.files(folder, 1)
    # each file under its path inside the release folder, with / between the parts, in the order of the paths
    assert list(first) == ["release.json", "tables/sex_by_stage.csv"]
    entered = folder / "releases" / "000001"
    assert first == {path: data for path, data in files(entered).items() if data is not None}
    # by hand: the table of all 720 patients, with four counts hidden around the 3 women at stage I
    assert first["tables/sex_by_stage.csv"] == (
        b"sex,I,II,III,IV,total\nFemale,[c],[c],51,280,394\nMale,[c],[c],22,280,326\ntotal,9,78,73,560,720\n"
    )
    # the SHA-256 of the index is taken over these paths and bytes
    state = ledger.read(folder)
    assert ledger.digest(first) == ledger.digest(entered) == state.digests[0]
    # the lines of that text are sorted, so the order in which the files are given does not matter
    assert ledger.digest(dict(reversed(first.items()))) == state.digests[0]
    second = ledger.files(folder, 2, within=WAIT)
    assert list(second) == ["release.json", "tables/stage_women.csv"]
    assert ledger.digest(second) == state.digests[1] != state.digests[0]
    # written to a folder, the files are the release that the ledger holds
    for path, data in second.items():
        target = tmp_path / "copy" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    assert release.read(tmp_path / "copy") == state.releases[1]
    # a number under which the ledger holds no release, and what is no number
    for number in (0, 3, -1):
        with pytest.raises(IndexError):
            ledger.files(folder, number)
    for number in (True, "1", 1.0, None):
        with pytest.raises(TypeError):
            ledger.files(folder, number)
    with pytest.raises(ValueError, match="within"):
        ledger.files(folder, 1, within=0)
    # reading changes nothing
    assert files(folder) == before
    # a folder that is no ledger, and a ledger that is not as its index records it: no release of it is given
    with pytest.raises(ledger.LedgerError, match="not a ledger"):
        ledger.files(tmp_path / "nowhere", 1)
    edit(folder / "releases" / "000002" / "tables" / "stage_women.csv", "280", "281")
    for number in (1, 2):
        with pytest.raises(ledger.LedgerError, match="not those that the index recorded"):
            ledger.files(folder, number)


def test_a_file_that_changes_while_the_ledger_is_read_is_not_given(tmp_path, monkeypatch):
    folder = two_releases(tmp_path)
    read = release.read

    def changed_after(source):
        made = read(source)
        if Path(source).name == "000002":
            # the last release was compared with the index and read: now a count of the first one changes
            edit(folder / "releases" / "000001" / "tables" / "sex_by_stage.csv", "51", "52")
        return made

    monkeypatch.setattr(release, "read", changed_after)
    with pytest.raises(ledger.LedgerError, match="not those that the index recorded"):
        ledger.files(folder, 1)


# ----------------------------------------------------------------------------- a ledger that was changed
def _swap(folder: Path) -> None:
    first, second = folder / "releases" / "000001", folder / "releases" / "000002"
    os.rename(first, folder / "releases" / "aside")
    os.rename(second, first)
    os.rename(folder / "releases" / "aside", second)


def _entries(folder: Path, change) -> None:
    log = index(folder)
    change(log["releases"])
    (folder / "ledger.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8", newline="\n")


DAMAGE = {
    "a count of a table is changed": lambda folder: edit(
        folder / "releases" / "000001" / "tables" / "sex_by_stage.csv", "51", "52"
    ),
    "the log of a release is changed": lambda folder: edit(
        folder / "releases" / "000002" / "release.json", '"Women"', '"Some women"'
    ),
    "a file is added to a release": lambda folder: (folder / "releases" / "000001" / "notes.txt").write_text(
        "x", encoding="utf-8"
    ),
    "an empty folder is added to a release": lambda folder: (folder / "releases" / "000001" / "more").mkdir(),
    "a table is removed": lambda folder: os.remove(
        folder / "releases" / "000002" / "tables" / "stage_women.csv"
    ),
    "a release is removed": lambda folder: shutil.rmtree(folder / "releases" / "000002"),
    "the first release is removed": lambda folder: shutil.rmtree(folder / "releases" / "000001"),
    "two releases change places": _swap,
    "the index records another SHA-256": lambda folder: _entries(
        folder, lambda entries: entries[0].update(sha256="0" * 64)
    ),
    "the index names one release fewer": lambda folder: _entries(folder, lambda entries: entries.pop()),
    "the index names one release more": lambda folder: _entries(
        folder, lambda entries: entries.append({"number": 3, "sha256": "0" * 64})
    ),
    "the folder of the releases is removed": lambda folder: shutil.rmtree(folder / "releases"),
}


@pytest.mark.parametrize("what", DAMAGE)
def test_a_ledger_that_is_not_as_its_index_records_it_is_refused(what, tmp_path):
    folder = two_releases(tmp_path)
    DAMAGE[what](folder)
    damaged = files(folder)
    with pytest.raises(ledger.LedgerError):
        ledger.read(folder)
    with pytest.raises(ledger.LedgerError):
        ledger.add(folder, whole(), "audited-suppression", solver=never)
    with pytest.raises(ledger.LedgerError):
        ledger.admit(folder, by_sex_and_stage(), solver=never)
    # nothing is repaired and nothing is written
    assert files(folder) == damaged


def test_a_folder_that_the_index_does_not_name_refuses_the_ledger(tmp_path):
    folder = two_releases(tmp_path)
    shutil.copytree(folder / "releases" / "000001", folder / "releases" / "000003")
    with pytest.raises(ledger.LedgerError, match="does not name"):
        ledger.read(folder)
    with pytest.raises(ledger.LedgerError, match="does not name"):
        ledger.add(folder, whole(), "audited-suppression", solver=never)
    # it is not removed: an index that was put back from an older copy would lack releases that were given out
    assert (folder / "releases" / "000003").is_dir()
    shutil.rmtree(folder / "releases" / "000003")
    assert len(ledger.read(folder).releases) == 2
    # a ledger folder holds nothing beside its three parts
    (folder / "notes.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ledger.LedgerError, match="nothing else"):
        ledger.read(folder)
    os.remove(folder / "notes.txt")
    # a mark fits a stopped step only when it names the last release of the index or the next one
    (folder / "writing-000005").write_text("", encoding="utf-8")
    with pytest.raises(ledger.LedgerError, match="mark"):
        ledger.read(folder)
    assert (folder / "writing-000005").exists()
    os.remove(folder / "writing-000005")
    assert len(ledger.read(folder).releases) == 2


MALFORMED = {
    "not JSON": "{",
    "a list": "[]",
    "a field is missing": lambda log: log.pop("unit"),
    "a further field": lambda log: log.update(made="2026"),
    "another format": lambda log: log.update(format="geniekit-ledger/2"),
    "a threshold below 3": lambda log: log.update(k=2),
    "a threshold that is no integer": lambda log: log.update(k=5.5),
    "no patients": lambda log: log.update(cohort_size=0),
    "an empty cohort": lambda log: log.update(cohort=""),
    "releases that are no list": lambda log: log.update(releases={}),
    "a release without its number": lambda log: log["releases"][0].pop("number"),
    "releases out of their order": lambda log: log["releases"].reverse(),
    "a SHA-256 that is none": lambda log: log["releases"][1].update(sha256="abc"),
    "a field twice": '{"format": "geniekit-ledger/1", "format": "geniekit-ledger/1"}',
}


@pytest.mark.parametrize("what", MALFORMED)
def test_a_malformed_index_refuses_the_ledger(what, tmp_path):
    folder = two_releases(tmp_path)
    change = MALFORMED[what]
    if isinstance(change, str):
        text = change
    else:
        log = index(folder)
        change(log)
        text = json.dumps(log, indent=2) + "\n"
    (folder / "ledger.json").write_text(text, encoding="utf-8", newline="\n")
    with pytest.raises(ledger.LedgerError, match=r"ledger\.json"):
        ledger.read(folder)
    with pytest.raises(ledger.LedgerError, match=r"ledger\.json"):
        ledger.add(folder, whole(), "audited-suppression", solver=never)


# ----------------------------------------------------------------------------- a step that is stopped
STOPS = {
    "while the release is written": 1,
    "before the index is moved onto its place": 1,
    "after the index is written": 2,
}


@pytest.mark.parametrize("where", STOPS)
def test_what_a_stopped_step_left_is_removed_by_the_next(where, tmp_path, monkeypatch):
    folder = new(tmp_path)
    assert ledger.admit(folder, by_sex_and_stage()).number == 1
    before = files(folder)
    write, remove = release.write, os.remove

    def half(made, target):
        write(made, target)
        remove(Path(target) / "release.json")
        raise RuntimeError("stopped")

    def no_move(source, target):
        raise RuntimeError("stopped")

    def no_mark_removed(path):
        if Path(path).name.startswith("writing-"):
            raise RuntimeError("stopped")
        remove(path)

    with monkeypatch.context() as patch:
        if where == "while the release is written":
            patch.setattr(release, "write", half)
        elif where == "before the index is moved onto its place":
            patch.setattr(os, "replace", no_move)
        else:
            patch.setattr(os, "remove", no_mark_removed)
        with pytest.raises(RuntimeError, match="stopped"):
            ledger.add(folder, stage_truth(), "audited-suppression")
    # the step left its mark, and the release folder that the mark names
    assert (folder / "writing-000002").is_file() and (folder / "releases" / "000002").is_dir()
    assert (folder / "ledger.json.new").exists() == (where == "before the index is moved onto its place")
    entered = STOPS[where]
    assert len(index(folder)["releases"]) == entered
    # the next step settles it: what the index does not name was given to no one and is removed
    state = ledger.read(folder)
    assert len(state.releases) == entered
    assert sorted(entry.name for entry in folder.iterdir()) == ["ledger.json", "ledger.lock", "releases"]
    if entered == 1:
        assert files(folder) == before
    else:
        # the index was written, so the release is entered, although its caller did not receive it
        assert state.releases[1].tables["stage_women"] == one_way(
            "women", "stage", STAGE, [None, None, None, 280, 394]
        )
    # and the ledger goes on from there
    answer = ledger.add(folder, stage_truth(), "audited-suppression")
    assert answer.verdict == "pass" and answer.number == entered + 1
    assert ledger.read(folder).audit().passes is True


def test_a_stopped_step_is_settled_by_the_request_that_follows(tmp_path, monkeypatch):
    folder = new(tmp_path)
    assert ledger.admit(folder, by_sex_and_stage()).number == 1

    def no_move(source, target):
        raise RuntimeError("stopped")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", no_move)
        with pytest.raises(RuntimeError, match="stopped"):
            ledger.admit(folder, stage_of_women([None, None, None, 280, 394]))
    assert (folder / "writing-000002").is_file()
    # no reading in between: the next request removes the leftover and takes its number
    answer = ledger.add(folder, stage_truth(), "audited-suppression")
    assert answer.verdict == "pass" and answer.number == 2
    assert sorted(entry.name for entry in folder.iterdir()) == ["ledger.json", "ledger.lock", "releases"]
    assert sorted(entry.name for entry in (folder / "releases").iterdir()) == ["000001", "000002"]


# ----------------------------------------------------------------------------- the lock
def test_a_step_has_the_lock_until_it_ends(tmp_path):
    folder = new(tmp_path, 87)
    held, go = threading.Event(), threading.Event()
    answers = []

    def slow(program, time_limit):
        held.set()
        go.wait(WAIT)
        return audit.highs(program, time_limit)

    def work():
        answers.append(ledger.add(folder, line(3, 17, 17, 50), "audited-suppression", solver=slow))

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    try:
        ends = time.monotonic() + WAIT
        while not held.wait(0.05):
            assert worker.is_alive(), "the step ended without a question to its solver"
            assert time.monotonic() < ends, "the step did not reach its solver in time"
        # while the step is at work, another caller waits for the lock and gives up at its time limit
        with pytest.raises(TimeoutError):
            ledger.read(folder, within=SHORT)
        refused = ledger.add(folder, line(3, 17, 17, 50), "audited-suppression", within=SHORT, solver=never)
        assert refused == ledger.Answer("unsettled") and refused.audit is None
        refused = ledger.admit(folder, policies.primary(line(40, 17, 17, 13), 5), within=SHORT, solver=never)
        assert refused == ledger.Answer("unsettled")
    finally:
        go.set()
        worker.join(WAIT)
    assert not worker.is_alive() and answers[0].verdict == "pass" and answers[0].number == 1
    assert ledger.read(folder, within=WAIT).releases == (answers[0].release,)


def test_the_files_of_a_release_are_read_under_the_lock(tmp_path):
    folder = new(tmp_path, 87)
    assert ledger.add(folder, line(3, 17, 17, 50), "audited-suppression").number == 1
    held, go = threading.Event(), threading.Event()
    answers = []

    def slow(program, time_limit):
        held.set()
        go.wait(WAIT)
        return audit.highs(program, time_limit)

    def work():
        # the same table once more: it is made with the first release standing, which takes the solver
        answers.append(ledger.add(folder, line(3, 17, 17, 50), "audited-suppression", solver=slow))

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    try:
        ends = time.monotonic() + WAIT
        while not held.wait(0.05):
            assert worker.is_alive(), "the step ended without a question to its solver"
            assert time.monotonic() < ends, "the step did not reach its solver in time"
        # while a step is at work, the files of a release that stands are not read
        with pytest.raises(TimeoutError):
            ledger.files(folder, 1, within=SHORT)
    finally:
        go.set()
        worker.join(WAIT)
    assert not worker.is_alive() and answers[0].verdict == "pass" and answers[0].number == 2
    for number in (1, 2):
        assert list(ledger.files(folder, number, within=WAIT)) == ["release.json", "tables/v.csv"]


CHILD = """
import sys
import time
from pathlib import Path

from geniekit.aggregate import audit, ledger, model, release

folder, signals = Path(sys.argv[1]), Path(sys.argv[2])
levels = ("a", "b", "c", "d")
counts = {"all|v=a": 3, "all|v=b": 17, "all|v=c": 17, "all|v=d": 50, "all": 87}
truth = model.Truth(
    "TEST v1",
    "patient",
    {"all": release.Population("All patients", {"v": levels})},
    {"v": release.Table("all", "v", None, counts)},
)


def slow(program, time_limit):
    if not (signals / "held").exists():
        (signals / "held").write_text("held", encoding="utf-8")
        ends = time.monotonic() + 120
        while not (signals / "go").exists() and time.monotonic() < ends:
            time.sleep(0.05)
    return audit.highs(program, time_limit)


answer = ledger.add(folder, truth, "audited-suppression", solver=slow)
sys.exit(0 if answer.verdict == "pass" and answer.number == 1 else 3)
"""


def test_two_processes_share_one_ledger(tmp_path):
    folder, signals = new(tmp_path, 87), tmp_path / "signals"
    signals.mkdir()
    child = subprocess.Popen([sys.executable, "-c", CHILD, str(folder), str(signals)])
    try:
        ends = time.monotonic() + WAIT
        while not (signals / "held").exists():
            assert child.poll() is None, "the second process ended before it had the lock"
            assert time.monotonic() < ends, "the second process did not take the lock in time"
            time.sleep(0.05)
        # the other process is in its step: this one waits for the lock and gives up at its time limit
        with pytest.raises(TimeoutError):
            ledger.read(folder, within=SHORT)
        refused = ledger.add(folder, line(3, 17, 17, 50), "audited-suppression", within=SHORT, solver=never)
        assert refused == ledger.Answer("unsettled")
        (signals / "go").write_text("go", encoding="utf-8")
        assert child.wait(timeout=WAIT) == 0
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=WAIT)
    # the release that the other process entered is there, and the next request is audited with it
    state = ledger.read(folder, within=WAIT)
    assert len(state.releases) == 1 and state.releases[0].tables["v"].counts[cell("all", v="a")] is None
    answer = ledger.add(folder, line(3, 17, 17, 50), "audited-suppression", within=WAIT)
    assert answer.verdict == "pass" and answer.number == 2 and answer.audit.releases == 2
    assert ledger.read(folder, within=WAIT).releases == (state.releases[0], answer.release)


# ----------------------------------------------------------------------------- a synthetic cohort
def test_tables_of_a_synthetic_cohort_go_through_a_ledger(tmp_path):
    data = harmonize.harmonize(synthetic.generate("CRC", n_patients=200, seed=3))
    table = aggregate.first_index_cancers(aggregate.analytic_table(data))
    size = len(table)
    layouts = {
        "stage_dx": release.Table("all", "stage_dx"),
        "sex_by_stage_dx": release.Table("all", "sex", "stage_dx"),
    }
    everyone_counted = model.tabulate(table, layouts, cohort="CRC synthetic")
    sites, _ = model.classify(table["institution"])
    smallest = model.smallest(table["institution"])
    outside = {"institution": [site for site in sites if site != smallest]}
    part = model.tabulate(
        table,
        {"stage_dx_rest": release.Table("rest", "stage_dx")},
        cohort="CRC synthetic",
        filtered={"rest": ("Patients outside the smallest institution", outside)},
    )
    folder = tmp_path / "ledger"
    ledger.make(folder, cohort="CRC synthetic", k=5, cohort_size=size)
    first = ledger.add(folder, everyone_counted, "audited-suppression", zeros="hideable")
    second = ledger.add(folder, part, "audited-suppression", zeros="hideable")
    assert (first.verdict, first.number, second.verdict, second.number) == ("pass", 1, "pass", 2)
    # the ledger gives what the policies give when the first release is handed to the second by hand
    alone, _ = policies.audited_suppression(everyone_counted, 5, cohort_size=size, zeros="hideable")
    standing, report = policies.audited_suppression(
        part, 5, cohort_size=size, zeros="hideable", standing=[alone]
    )
    assert (first.release, second.release) == (alone, standing)
    assert true_for(first.release, everyone_counted, size) and true_for(second.release, part, size)
    state = ledger.read(folder)
    assert state.releases == (alone, standing) and state.cohort_size == size
    assert dict(state.audit().result.findings) == dict(report.result.findings)


# ----------------------------------------------------------------------------- the names of cohorts
def test_the_name_of_a_cohort_names_one_folder_on_every_system():
    for name in ("a", "TEST_v1", "CRC_v2.0-public", "synthetic_CRC_200_3", "x.y-z_0"):
        assert ledger.COHORT_NAME.match(name), name
    for name in ("", ".", "..", "a/b", "a\\b", "../x", "x y", " x", "x.", "x_", "_x", "C:x", "x*", "\u00e9"):
        assert ledger.COHORT_NAME.match(name) is None, name
    # a line break after a name is not part of a name
    assert ledger.COHORT_NAME.match("x\n") is None


def test_the_name_of_a_cohort_settles_its_number_of_patients(monkeypatch):
    def never(*given, **options):
        raise AssertionError("the name is enough: no cohort is generated")

    monkeypatch.setattr(synthetic, "generate", never)
    assert ledger.published_size("synthetic_CRC_200_3") == (200, "from the name of the synthetic cohort")
    # by hand, from the registry: the colorectal release has 1485 patients
    assert ledger.published_size("CRC_v2.0-public") == (1485, "from the registry of the package")
    # any other cohort has its number from the operator
    for name in ("TEST_v1", "CRC", "CRC_v9.9-public", "CRC v2.0-public"):
        assert ledger.published_size(name) is None
    # a cohort has one name: another case of a public release, and what only starts as a synthetic name
    for name in ("crc_v2.0-public", "CRC_V2.0-PUBLIC", "synthetic_crc_200_3", "Synthetic_CRC_200_3"):
        with pytest.raises(ValueError):
            ledger.published_size(name)
    with pytest.raises(ValueError, match="synthetic_<COHORT>_<patients>_<seed>"):
        ledger.published_size("synthetic_CRC_200")

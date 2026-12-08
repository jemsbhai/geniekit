"""The subcommand ``geniekit ledger``, with its commands ``make`` and ``admit``.

An operator makes the ledger of a cohort in a subfolder of the folder of the ledgers, named as the cohort,
and takes a release that was made beforehand into it. The number of patients of a ledger comes from the name
of a synthetic cohort, from the registry of the package for a public release, and from the operator for any
other cohort.

The commands run through :func:`geniekit.cli.main`, and one test starts a process. The releases are those of
the ledger tests, under a cohort name that can name a folder. No cohort is read and none is generated: a
ledger is made from the name of its cohort alone.
"""

from __future__ import annotations

import dataclasses
import inspect
import os
import subprocess
import sys
from pathlib import Path

import pytest

import geniekit
from geniekit import cli, releases, synthetic
from geniekit.aggregate import ledger, policies, release

from .test_audit_filter import by_sex_and_stage, stage_of_women, stage_truth
from .test_audit_ledger import files

pytest.importorskip("scipy.optimize", reason="the audit solves integer programs with SciPy")

WAIT = 120  # seconds that the process of a test may take before the test gives up

# where the package under test is imported from, for the process that a test starts
SOURCE = str(Path(geniekit.__file__).resolve().parents[1])

# a cohort that is neither synthetic nor a public release, so the operator says how many patients it has
NAME = "TEST_v1"

REFUSED = ["verdict: fail", "the release was not entered, and the ledger is as it was"]


def ask(capsys, *words: object) -> tuple[int, str, str]:
    """Run ``geniekit ledger`` with these words: its exit code, and what it wrote to its two outputs."""
    code = cli.main(["ledger", *(str(word) for word in words)])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def made(capsys, ledgers: Path, name: str, *more: object) -> ledger.Ledger:
    """Make the ledger of a cohort at k = 5 through the command, and read it."""
    code, _, err = ask(capsys, "make", "--ledgers", ledgers, "--cohort", name, "--k", 5, *more)
    assert (code, err) == (0, ""), err
    return ledger.read(ledgers / name)


def first() -> release.Release:
    """The table of all 720 patients of the ledger tests, made beforehand, under the name of the cohort."""
    return dataclasses.replace(by_sex_and_stage(), cohort=NAME)


def slice_alone() -> release.Release:
    """The stages of the women as the policy makes them alone: this passes alone and not with ``first``."""
    truth = dataclasses.replace(stage_truth(), cohort=NAME)
    return policies.audited_suppression(truth, 5, cohort_size=720)[0]


def never(*given, **options):
    raise AssertionError("nothing of this kind is to happen here")


# ----------------------------------------------------------------------------- the command line
def test_the_command_line_has_the_subcommand_with_its_two_commands(capsys):
    parser = cli.build_parser()
    args = parser.parse_args(["ledger", "make", "--ledgers", "x", "--cohort", NAME, "--k", "5"])
    assert args.command == "ledger" and args.func is cli.cmd_ledger and args.ledger_command == "make"
    assert (args.ledgers, args.cohort, args.k, args.cohort_size) == ("x", NAME, 5, None)
    args = parser.parse_args(["ledger", "admit", "--ledgers", "x", "--cohort", NAME, "made"])
    assert args.func is cli.cmd_ledger and args.ledger_command == "admit" and args.release == "made"
    # the times of the audit are those of the package unless the operator gives others
    defaults = inspect.signature(ledger.admit).parameters
    assert (args.time_limit, args.within) == (defaults["time_limit"].default, defaults["within"].default)
    assert (args.time_limit, args.within) == (10.0, None)
    for words in (["ledger", "--help"], ["ledger", "make", "--help"], ["ledger", "admit", "--help"]):
        with pytest.raises(SystemExit) as stopped:
            cli.main(words)
        assert stopped.value.code == 0
    assert "synthetic_<COHORT>_<patients>_<seed>" in capsys.readouterr().out
    # a command has to be named, and with it the folder of the ledgers, the cohort and the threshold: none
    # of them has a default
    for words in (
        ["ledger"],
        ["ledger", "list"],
        ["ledger", "make", "--cohort", NAME, "--k", "5"],
        ["ledger", "make", "--ledgers", "x", "--k", "5"],
        ["ledger", "make", "--ledgers", "x", "--cohort", NAME],
        ["ledger", "make", "--ledgers", "x", "--cohort", NAME, "--k", "five"],
        ["ledger", "admit", "--ledgers", "x", "--cohort", NAME],
        ["ledger", "admit", "--ledgers", "x", "made"],
        ["ledger", "admit", "--cohort", NAME, "made"],
    ):
        with pytest.raises(SystemExit) as stopped:
            cli.main(words)
        assert stopped.value.code == 2, words


def test_the_commands_need_neither_the_server_nor_its_sdk(tmp_path):
    words = ["ledger", "make", "--ledgers", str(tmp_path), "--cohort", "synthetic_CRC_200_3", "--k", "5"]
    # the process writes the path of the ledger, whatever characters the folder of the test has
    listing = (
        "import sys; from geniekit import cli; "
        "sys.stdout.reconfigure(errors='backslashreplace'); "
        f"code = cli.main({words!r}); "
        "found = [name for name in sys.modules if name.split('.')[0] == 'mcp']; "
        "found += [name for name in sys.modules if name.startswith('geniekit.server')]; "
        "print(code, sorted(found))"
    )
    done = subprocess.run(
        [sys.executable, "-c", listing],
        capture_output=True,
        text=True,
        timeout=WAIT,
        env={**os.environ, "PYTHONPATH": SOURCE},
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines()[-1] == "0 []"
    assert ledger.read(tmp_path / "synthetic_CRC_200_3") == ledger.Ledger(
        "synthetic_CRC_200_3", "patient", 5, 200
    )


# ----------------------------------------------------------------------------- making a ledger
def test_a_ledger_is_made_in_the_subfolder_that_is_named_as_its_cohort(tmp_path, capsys):
    ledgers = tmp_path / "ledgers"  # the folder of the ledgers is made with its first ledger
    words = ("make", "--ledgers", ledgers, "--cohort", NAME)
    code, out, err = ask(capsys, *words, "--k", 7, "--cohort-size", 720)
    assert (code, err) == (0, "")
    folder = ledgers / NAME
    assert sorted(files(folder)) == ["ledger.json", "ledger.lock", "releases"]
    # the cohort of the ledger is the name, the unit is the patient, and nothing was given out yet
    assert ledger.read(folder) == ledger.Ledger(NAME, "patient", 7, 720)
    # the command says where the ledger is and what it fixes
    assert out.splitlines() == [
        f"ledger made: {folder}",
        f"cohort {NAME}, unit patient, threshold k = 7, published cohort size 720 (as given)",
    ]
    # a second ledger lies beside the first
    assert made(capsys, ledgers, "OTHER_v2", "--cohort-size", 12) == ledger.Ledger(
        "OTHER_v2", "patient", 5, 12
    )
    assert sorted(entry.name for entry in ledgers.iterdir()) == ["OTHER_v2", NAME]
    # a ledger is not made over one that is there, and the one that is there stays as it is
    before = files(ledgers)
    code, out, err = ask(capsys, *words, "--k", 5, "--cohort-size", 9)
    assert (code, out) == (2, "") and err.startswith("error: ") and files(ledgers) == before


def test_a_synthetic_cohort_has_the_number_of_patients_of_its_name(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(synthetic, "generate", never)  # the name is enough: no cohort is generated
    for name, patients in (
        ("synthetic_CRC_200_3", 200),
        ("synthetic_BrCa_1_0", 1),
        ("synthetic_NSCLC_25000_12", 25000),
    ):
        assert made(capsys, tmp_path, name) == ledger.Ledger(name, "patient", 5, patients)
    code, out, err = ask(capsys, "make", "--ledgers", tmp_path, "--cohort", "synthetic_PANC_40_7", "--k", 5)
    assert (code, err) == (0, "")
    assert out.splitlines()[1].endswith("published cohort size 40 (from the name of the synthetic cohort)")


def test_a_public_release_has_the_number_of_patients_of_the_registry(tmp_path, capsys):
    known = releases.list_releases()
    assert len(known) == 6
    for public in known:
        name = f"{public.cohort}_{public.version}"  # as geniekit download names the folder of the release
        assert made(capsys, tmp_path, name) == ledger.Ledger(name, "patient", 5, public.n_patients)
    # by hand, for one of them: the registry publishes 1485 patients for the colorectal cohort
    assert ledger.read(tmp_path / "CRC_v2.0-public").cohort_size == 1485
    code, out, err = ask(
        capsys, "make", "--ledgers", tmp_path / "more", "--cohort", "PANC_v1.0-public", "--k", 5
    )
    assert (code, err) == (0, "")
    assert out.splitlines()[1].endswith("published cohort size 1109 (from the registry of the package)")


def test_any_other_cohort_needs_its_number_of_patients_from_the_operator(tmp_path, capsys):
    code, out, err = ask(capsys, "make", "--ledgers", tmp_path, "--cohort", NAME, "--k", 5)
    assert (code, out) == (2, "") and "--cohort-size" in err and not (tmp_path / NAME).exists()
    assert made(capsys, tmp_path, NAME, "--cohort-size", 720).cohort_size == 720
    # where the name or the registry gives the number, the operator gives none, not even the same one
    for name, known in (("synthetic_CRC_200_3", 200), ("CRC_v2.0-public", 1485)):
        for size in (known, 7):
            words = ("make", "--ledgers", tmp_path, "--cohort", name, "--k", 5, "--cohort-size", size)
            code, out, err = ask(capsys, *words)
            assert (code, out) == (2, "") and "--cohort-size" in err and str(known) in err
        assert not (tmp_path / name).exists()


def test_a_name_that_could_be_taken_for_another_cohort_is_refused(tmp_path, capsys):
    # a synthetic cohort and a public release have one name each
    for name in (
        "synthetic_crc_200_3",  # the cohort is not written as the registry writes it
        "synthetic_LUNG_200_3",  # not one of the six cohorts
        "synthetic_CRC_0200_3",  # a leading zero
        "synthetic_CRC_200_03",
        "synthetic_CRC_0_3",  # no patient
        "synthetic_CRC_200",  # no seed
        "synthetic_CRC_200_3_1",
        "Synthetic_CRC_200_3",  # the prefix in another case
        "SYNTHETIC_CRC_200_3",
        "crc_v2.0-public",  # a public release in another case
        "CRC_V2.0-PUBLIC",
    ):
        for more in ((), ("--cohort-size", 200)):
            code, out, err = ask(capsys, "make", "--ledgers", tmp_path, "--cohort", name, "--k", 5, *more)
            assert (code, out) == (2, "") and err.startswith("error: "), name
    # the name of a cohort is the name of one folder, and it is one on every system
    for name in ("", ".", "..", "a/b", "a\\b", "../x", "x y", " x", "x.", "x_", "_x", "C:x", "x*", "\u00e9"):
        for words in (("make", "--k", 5, "--cohort-size", 9), ("admit", tmp_path / "made")):
            code, out, err = ask(capsys, words[0], "--ledgers", tmp_path, "--cohort", name, *words[1:])
            assert (code, out) == (2, "") and "ledger folder" in err, name
    assert list(tmp_path.iterdir()) == []


def test_a_ledger_takes_the_threshold_and_the_number_that_the_audit_takes(tmp_path, capsys):
    for more in (
        ("--k", 2, "--cohort-size", 720),  # a threshold below 3
        ("--k", -5, "--cohort-size", 720),
        ("--k", 5, "--cohort-size", 0),  # a cohort without a patient
    ):
        code, out, err = ask(capsys, "make", "--ledgers", tmp_path, "--cohort", NAME, *more)
        assert (code, out) == (2, "") and err.startswith("error: ")
    assert list(tmp_path.iterdir()) == []


# ----------------------------------------------------------------------------- taking a release in
def test_a_release_that_was_made_beforehand_is_taken_into_the_ledger(tmp_path, capsys):
    ledgers = tmp_path / "ledgers"
    made(capsys, ledgers, NAME, "--cohort-size", 720)
    folder = ledgers / NAME
    words = ("admit", "--ledgers", ledgers, "--cohort", NAME)
    release.write(first(), tmp_path / "first")
    code, out, err = ask(capsys, *words, tmp_path / "first")
    assert (code, err) == (0, "")
    entered = folder / "releases" / "000001"
    assert out.splitlines() == ["verdict: pass", f"entered as release 1 of the ledger of {NAME}: {entered}"]
    # the ledger holds the release as it was given: not a byte is changed
    assert ledger.read(folder).releases == (first(),) and files(entered) == files(tmp_path / "first")
    # the slice passes alone, as geniekit audit says, and it does not pass with the release that stands. So
    # it is refused, the ledger is as it was, and of the audit the command tells the verdict and no count
    release.write(slice_alone(), tmp_path / "slice")
    assert cli.main(["audit", str(tmp_path / "slice"), "--cohort-size", "720"]) == 0
    assert "verdict: pass" in capsys.readouterr().out
    before = files(folder)
    code, out, err = ask(capsys, *words, tmp_path / "slice")
    assert (code, err) == (1, "") and out.splitlines() == REFUSED and files(folder) == before
    # a slice that was made by hand to pass with the release that stands is entered as the second release
    by_hand = dataclasses.replace(stage_of_women([None, None, None, 280, 394]), cohort=NAME, policy="by hand")
    release.write(by_hand, tmp_path / "by_hand")
    code, out, err = ask(capsys, *words, tmp_path / "by_hand")
    assert (code, err) == (0, "") and out.splitlines()[0] == "verdict: pass"
    assert (
        out.splitlines()[1]
        == f"entered as release 2 of the ledger of {NAME}: {folder / 'releases' / '000002'}"
    )
    assert ledger.read(folder).releases == (first(), by_hand)


def test_the_times_of_the_operator_reach_the_audit(tmp_path, capsys, monkeypatch):
    made(capsys, tmp_path, NAME, "--cohort-size", 720)
    release.write(first(), tmp_path / "first")
    words = ("admit", "--ledgers", tmp_path, "--cohort", NAME, tmp_path / "first")
    seen = []
    admit = ledger.admit

    def watched(folder, source, **options):
        seen.append((Path(folder), Path(source), options))
        return admit(folder, source, **options)

    monkeypatch.setattr(ledger, "admit", watched)
    assert ask(capsys, *words, "--time-limit", 2.5, "--within", 30)[0] == 0
    assert ask(capsys, *words)[0] == 0
    assert seen == [
        (tmp_path / NAME, tmp_path / "first", {"time_limit": 2.5, "within": 30.0}),
        (tmp_path / NAME, tmp_path / "first", {"time_limit": 10.0, "within": None}),
    ]
    # a time that the ledger does not take
    before = files(tmp_path / NAME)
    for within in (0, -1):
        code, out, err = ask(capsys, *words, "--within", within)
        assert (code, out) == (2, "") and err.startswith("error: ") and "within" in err
    # an audit that is not settled in time refuses the release, with an exit code of its own
    monkeypatch.setattr(ledger, "admit", lambda *given, **options: ledger.Answer("unsettled"))
    code, out, err = ask(capsys, *words, "--within", 30)
    assert (code, err) == (2, "") and files(tmp_path / NAME) == before
    assert out.splitlines() == ["verdict: unsettled", REFUSED[1]]


def test_without_scipy_a_ledger_is_made_and_the_audit_says_what_to_install(tmp_path, capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "scipy.optimize", None)
    assert made(capsys, tmp_path, NAME, "--cohort-size", 720) == ledger.Ledger(NAME, "patient", 5, 720)
    release.write(first(), tmp_path / "first")
    before = files(tmp_path / NAME)
    code, out, err = ask(capsys, "admit", "--ledgers", tmp_path, "--cohort", NAME, tmp_path / "first")
    assert (code, out) == (2, "") and err.startswith("error: ") and "geniekit[audit]" in err
    assert files(tmp_path / NAME) == before


def test_what_is_not_of_the_ledger_is_refused_before_any_audit(tmp_path, capsys, monkeypatch):
    ledgers = tmp_path / "ledgers"
    made(capsys, ledgers, NAME, "--cohort-size", 720)
    release.write(first(), tmp_path / "first")
    release.write(by_sex_and_stage(), tmp_path / "elsewhere")  # the same table under another cohort name
    release.write(dataclasses.replace(first(), unit="index cancer"), tmp_path / "cancers")
    release.write(dataclasses.replace(first(), k=11), tmp_path / "eleven")
    (tmp_path / "empty").mkdir()
    before = files(ledgers)
    monkeypatch.setattr(release, "audit", never)
    words = ("admit", "--ledgers", ledgers, "--cohort")
    # a cohort that has no ledger
    code, out, err = ask(capsys, *words, "OTHER_v2", tmp_path / "first")
    assert (code, out) == (2, "") and err.startswith("error: ") and "not a ledger" in err
    # a release of another cohort, of another unit, and one that declares another threshold
    for source, told in (
        ("elsewhere", "another cohort"),
        ("cancers", "another cohort"),
        ("eleven", "threshold"),
    ):
        code, out, err = ask(capsys, *words, NAME, tmp_path / source)
        assert (code, out) == (2, "") and err.startswith("error: ") and told in err, source
    # a folder that holds no release, and one that is not there
    for source in ("empty", "nowhere"):
        code, out, err = ask(capsys, *words, NAME, tmp_path / source)
        assert (code, out) == (2, "") and err.startswith("malformed: "), source
    assert files(ledgers) == before and not (ledgers / "OTHER_v2").exists()

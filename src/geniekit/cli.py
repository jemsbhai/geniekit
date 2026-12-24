"""Command line interface: ``geniekit <command> [options]``.

Commands: ``releases``, ``dictionary``, ``access``, ``download``, ``inspect``,
``crosswalk``, ``harmonize``. ``lot``, ``aggregate`` and ``audit`` are added with their modules.
``ledger`` makes the ledger of a cohort and takes a release that was made beforehand into it.
``mcp`` starts the server of :mod:`geniekit.server`, which needs the extra ``mcp`` and is imported
by that command alone.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

import pandas as pd

from . import aggregate, dictionary, harmonize, io, lot, releases
from ._version import __version__
from .aggregate import ledger
from .aggregate import release as audit_release


def _print_frame(frame: pd.DataFrame, max_rows: int | None = None) -> None:
    with pd.option_context("display.max_rows", max_rows, "display.max_columns", None, "display.width", 200):
        print(frame.to_string(index=False) if not frame.empty else "(no rows)")


def cmd_releases(args: argparse.Namespace) -> int:
    rels = releases.list_releases(args.cohort)
    rows = [
        {
            "cohort": r.cohort,
            "version": r.version,
            "patients": r.n_patients,
            "institutions": "/".join(r.institutions),
            "schema_gen": r.schema_generation,
            "release_folder": r.release_folder,
            "clinical_files": len(r.clinical),
            "genomic_files": len(r.genomic),
        }
        for r in rels
    ]
    _print_frame(pd.DataFrame(rows))
    if args.files:
        frame = releases.to_frame()
        if args.cohort:
            frame = frame[frame["cohort"] == releases.normalize_cohort(args.cohort)]
        print()
        _print_frame(frame[frame["group"].isin(["clinical", "genomic", "documentation"])])
    print(f"\nregistry generated on {releases.registry_generated_on()}")
    return 0


def cmd_dictionary(args: argparse.Namespace) -> int:
    dd = dictionary.load()
    if args.dict_command == "lookup":
        rows = dd.lookup(args.variable, args.table)
        if rows.empty:
            print(f"{args.variable!r} is not declared in any cohort", file=sys.stderr)
            return 1
        out = rows[["cohort", "table", "dtype", "n_values", "label"]]
        _print_frame(out)
        if args.values:
            for c, vals in zip(rows["cohort"], rows["values"], strict=True):
                print(f"\n{c}:")
                for v in vals:
                    print(f"  - {v}")
        return 0
    if args.dict_command == "diff":
        kinds = args.kind or None
        diff = dd.differences(args.table, kinds)
        _print_frame(diff, max_rows=None)
        print(f"\n{len(diff)} rows")
        return 0
    if args.dict_command == "presence":
        mat = dd.presence(args.table)
        if args.only_partial:
            mat = mat[~mat.all(axis=1)]
        with pd.option_context("display.max_rows", None, "display.width", 200):
            print(mat.replace({True: "x", False: "."}).to_string())
        return 0
    return 2


def cmd_access(args: argparse.Namespace) -> int:
    try:
        session = io.SynapseSession(args.token)
        who = session.whoami()
        status = session.access_status()
    except io.SynapseError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"Synapse user: {who.get('userName')} (owner id {who.get('ownerId')})")
    print(status.describe())
    return 0 if status.approved else 2


def cmd_download(args: argparse.Namespace) -> int:
    try:
        session = io.SynapseSession(args.token)
        folder = session.download_release(
            args.cohort,
            version=args.version,
            dest=args.dest,
            groups=args.groups,
            names=args.tables or None,
            overwrite=args.overwrite,
            progress=print,
        )
    except (io.SynapseError, KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"release folder: {folder}")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    try:
        data = io.load_release(
            args.path, cohort=args.cohort, version=args.version, genomic=not args.no_genomic
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(data)
    _print_frame(data.summary())
    report = data.validation.get("columns") or {}
    if report:
        print("\ncolumn differences versus the packaged dictionary:")
        for table, r in report.items():
            not_released = r.get("not_released") or []
            print(
                f"  {table}: missing {len(r['missing'])}, unexpected {len(r['extra'])}, "
                f"declared but not released {len(not_released)}"
            )
            if r["extra"]:
                print("    unexpected: " + ", ".join(r["extra"][:15]))
    return 0


def cmd_crosswalk(args: argparse.Namespace) -> int:
    cw = harmonize.load_crosswalk(args.file)
    frame = cw.to_frame()
    if args.kind:
        frame = frame[frame["kind"].isin(args.kind)]
    if not args.basis:
        frame = frame.drop(columns=["basis"])
    _print_frame(frame, max_rows=None)
    print(f"\n{cw}")
    if args.validate:
        problems = cw.validate()
        if problems:
            print("validation problems:")
            for problem in problems:
                print(f"  - {problem}")
            return 1
        print("validation: clean")
    return 0


def cmd_harmonize(args: argparse.Namespace) -> int:
    from pathlib import Path

    loaded = []
    for path in args.paths:
        try:
            loaded.append(io.load_release(path, genomic=not args.no_genomic))
        except (FileNotFoundError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = ".csv.gz" if args.compress else ".csv"
    if len(loaded) == 1:
        h = harmonize.harmonize(loaded[0], keep_original=args.keep_original)
        print(h)
        for name, frame in h.tables.items():
            frame.to_csv(out_dir / f"{name}{suffix}", index=False)
        report = h.report
    else:
        stacked = harmonize.stack(loaded)
        print(stacked)
        _print_frame(stacked.summary())
        for name, frame in stacked.tables.items():
            frame.to_csv(out_dir / f"{name}{suffix}", index=False)
            stacked.availability(name).to_csv(out_dir / f"availability_{name}.csv")
        report = stacked.report
    report.to_frame().to_csv(out_dir / "harmonization_report.csv", index=False)
    _print_frame(report.summary())
    unmapped = report.unmapped()
    if len(unmapped):
        print(f"\n{len(unmapped)} variable(s) had values the crosswalk does not know:")
        _print_frame(unmapped[["cohort", "table", "source", "detail"]])
    print(f"\nwritten to {out_dir}")
    return 0


def cmd_lot(args: argparse.Namespace) -> int:
    tables = ["patient", "cancer_index", "cancer_non_index", "regimen", "imaging", "med_onc"]
    loaded = []
    for path in args.paths:
        try:
            loaded.append(io.load_release(path, tables=tables, genomic=False))
        except (FileNotFoundError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    index: object = args.index
    if args.index_table:
        index = pd.read_csv(args.index_table)
    try:
        rules = lot.PRESETS[args.rules]
    except KeyError:
        print(
            f"error: unknown rules preset {args.rules!r}; expected one of {sorted(lot.PRESETS)}",
            file=sys.stderr,
        )
        return 1
    changes = {}
    if args.combination_window is not None:
        changes["combination_window_days"] = args.combination_window
    if args.restart_gap is not None:
        changes["restart_gap_days"] = args.restart_gap
    if args.progression_aware:
        changes["progression_aware"] = True
    if args.pre_index:
        changes["pre_index"] = args.pre_index
    if changes:
        rules = rules.with_(**changes, name=f"{rules.name}+custom")
    try:
        result = lot.derive_all(loaded, index=index, rules=rules, cancers=args.cancers)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(result)
    _print_frame(result.summary())
    if result.unknown_labels:
        print(f"\ndrug labels not in the packaged vocabulary: {', '.join(result.unknown_labels)}")
    folder = result.to_dir(args.out, compress=args.compress)
    print(f"\nwritten to {folder}")
    return 0


def cmd_aggregate(args: argparse.Namespace) -> int:
    try:
        data = io.load_release(args.path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    control = aggregate.DisclosureControl(min_count=args.min_count, complementary=not args.no_complementary)
    try:
        rules = lot.PRESETS[args.rules]
    except KeyError:
        print(
            f"error: unknown rules preset {args.rules!r}; expected one of {sorted(lot.PRESETS)}",
            file=sys.stderr,
        )
        return 1
    genes = args.genes or list(aggregate.CRC_GENES)
    report = aggregate.liver_metastasis_report(
        data, control=control, index=args.index, rules=rules, months=args.months, genes=genes
    )
    print(report)
    _print_frame(report.summary())
    for note in report.notes:
        print(f"note: {note}")
    folder = report.to_dir(args.out)
    print(f"\nwritten to {folder}")
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    if len(args.folders) > 2:
        print("error: the audit takes one or two release folders", file=sys.stderr)
        return 2
    try:
        report = audit_release.audit(*args.folders, k=args.k, cohort_size=args.cohort_size)
    except audit_release.FormatError as exc:
        print(f"malformed: {exc}", file=sys.stderr)
        return 2
    except (ValueError, TypeError, ImportError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(report.summary())
    return report.exit_code


def cmd_ledger(args: argparse.Namespace) -> int:
    from pathlib import Path

    name = args.cohort
    if ledger.COHORT_NAME.match(name) is None:
        print(
            "error: the name of a cohort is also the name of its ledger folder: letters, digits and the "
            "characters _ . - are taken, with a letter or a digit at both ends",
            file=sys.stderr,
        )
        return 2
    folder = Path(args.ledgers) / name
    if args.ledger_command == "make":
        try:
            known = ledger.published_size(name)
            if known is None and args.cohort_size is None:
                raise ValueError(
                    f"{name} is neither a synthetic cohort nor a public release of the registry, so its "
                    "number of patients has to be given with --cohort-size"
                )
            if known is not None and args.cohort_size is not None:
                raise ValueError(
                    "--cohort-size is for a cohort whose number of patients neither its name nor the "
                    f"registry gives; {name} has {known[0]}, {known[1]}"
                )
            size, source = (args.cohort_size, "as given") if known is None else known
            ledger.make(folder, cohort=name, k=args.k, cohort_size=size)
            made = ledger.read(folder)
        except (ValueError, TypeError, OSError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"ledger made: {folder}")
        print(
            f"cohort {made.cohort}, unit {made.unit}, threshold k = {made.k}, "
            f"published cohort size {made.cohort_size} ({source})"
        )
        return 0
    try:
        answer = ledger.admit(folder, args.release, time_limit=args.time_limit, within=args.within)
    except audit_release.FormatError as exc:
        print(f"malformed: {exc}", file=sys.stderr)
        return 2
    except (ValueError, TypeError, ImportError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"verdict: {answer.verdict}")
    if answer.number is None:
        print("the release was not entered, and the ledger is as it was")
        return 1 if answer.verdict == "fail" else 2
    entered = folder / ledger.RELEASES / f"{answer.number:06d}"
    print(f"entered as release {answer.number} of the ledger of {name}: {entered}")
    return 0


def cmd_mcp(args: argparse.Namespace) -> int:
    from importlib.util import find_spec

    if find_spec("mcp") is None:
        print(
            "error: the server speaks the Model Context Protocol through its Python SDK, which is not "
            "installed; install it with: pip install geniekit[mcp]",
            file=sys.stderr,
        )
        return 2
    from .server import app, settings

    try:
        chosen = settings.Settings(
            ledgers=args.ledgers,
            releases=args.releases,
            within=args.within,
            time_limit=args.time_limit,
            limit=args.limit,
            out=args.out,
            issuer=args.issuer,
            resource=args.resource,
            keys=args.keys,
            transport=args.transport,
            host=args.host,
            port=args.port,
            allowed_hosts=tuple(args.allowed_hosts or ()),
            allowed_origins=tuple(args.allowed_origins or ()),
            tasks=args.tasks,
        )
        # a key set that cannot stand is found when the server is made, before anything is served
        return app.run(chosen)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="geniekit", description=__doc__.splitlines()[0])
    p.add_argument("--version", action="version", version=f"geniekit {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    pr = sub.add_parser("releases", help="list the known public BPC releases")
    pr.add_argument("--cohort", help="restrict to one cohort")
    pr.add_argument(
        "--files", action="store_true", help="also list clinical, genomic and documentation files"
    )
    pr.set_defaults(func=cmd_releases)

    pdict = sub.add_parser("dictionary", help="query the compiled variable synopses")
    dsub = pdict.add_subparsers(dest="dict_command", required=True)
    lk = dsub.add_parser("lookup", help="show how a variable is declared in each cohort")
    lk.add_argument("variable")
    lk.add_argument("--table", choices=dictionary.TABLES)
    lk.add_argument("--values", action="store_true", help="print permitted values per cohort")
    df = dsub.add_parser("diff", help="list variables not declared identically across cohorts")
    df.add_argument("--table", choices=dictionary.TABLES)
    df.add_argument(
        "--kind",
        action="append",
        choices=["missing_in_some", "dtype", "value_set", "value_text", "label"],
        help="restrict to one or more kinds of difference (repeatable)",
    )
    pres = dsub.add_parser("presence", help="presence matrix of variables by cohort")
    pres.add_argument("--table", choices=dictionary.TABLES)
    pres.add_argument("--only-partial", action="store_true", help="hide variables present in every cohort")
    pdict.set_defaults(func=cmd_dictionary)

    pa = sub.add_parser("access", help="check the Synapse token and GENIE access status")
    pa.add_argument("--token", help="Synapse personal access token (default: SYNAPSE_AUTH_TOKEN)")
    pa.set_defaults(func=cmd_access)

    pdl = sub.add_parser("download", help="download a public BPC release from Synapse")
    pdl.add_argument("cohort")
    pdl.add_argument("--version", help="release version, e.g. v2.0-public (default: latest public)")
    pdl.add_argument("--dest", help="destination directory (default: $GENIEKIT_DATA_DIR or ./data/genie_bpc)")
    pdl.add_argument(
        "--groups",
        nargs="+",
        default=["clinical", "genomic"],
        choices=list(releases.FILE_GROUPS),
        help="file groups to download",
    )
    pdl.add_argument("--tables", nargs="+", help="restrict to these logical table names")
    pdl.add_argument("--overwrite", action="store_true", help="re-download files that already exist")
    pdl.add_argument("--token", help="Synapse personal access token (default: SYNAPSE_AUTH_TOKEN)")
    pdl.set_defaults(func=cmd_download)

    pi = sub.add_parser("inspect", help="load a release folder and summarise its tables")
    pi.add_argument("path")
    pi.add_argument("--cohort")
    pi.add_argument("--version")
    pi.add_argument("--no-genomic", action="store_true", help="skip genomic files")
    pi.set_defaults(func=cmd_inspect)

    pc = sub.add_parser("crosswalk", help="list the harmonisation rules")
    pc.add_argument("--file", help="a custom crosswalk YAML (default: the packaged one)")
    pc.add_argument(
        "--kind", action="append", choices=list(harmonize.crosswalk.RULE_KINDS), help="restrict to rule kinds"
    )
    pc.add_argument("--basis", action="store_true", help="include the basis text")
    pc.add_argument("--validate", action="store_true", help="check the rules against the dictionary")
    pc.set_defaults(func=cmd_crosswalk)

    ph = sub.add_parser("harmonize", help="harmonise one or more release folders and write the result")
    ph.add_argument("paths", nargs="+", help="release folders (one per cohort)")
    ph.add_argument("--out", required=True, help="output directory")
    ph.add_argument("--compress", action="store_true", help="write .csv.gz")
    ph.add_argument("--keep-original", action="store_true", help="keep renamed columns as <name>_orig")
    ph.add_argument("--no-genomic", action="store_true", help="skip genomic files")
    ph.set_defaults(func=cmd_harmonize)

    pl = sub.add_parser("lot", help="derive lines of therapy from an index event the user chooses")
    pl.add_argument("paths", nargs="+", help="release folders (one per cohort)")
    pl.add_argument("--out", required=True, help="output directory")
    pl.add_argument(
        "--index",
        default="advanced",
        choices=list(lot.INDEX_EVENTS),
        help="built-in index event (default: advanced disease)",
    )
    pl.add_argument(
        "--index-table",
        help="CSV with record_id, ca_seq and index_days (and optionally index_source); overrides --index",
    )
    pl.add_argument("--rules", default="default", help=f"rules preset: {', '.join(sorted(lot.PRESETS))}")
    pl.add_argument("--combination-window", type=int, help="days within which added drugs join the line")
    pl.add_argument("--restart-gap", type=int, help="same agents after a longer gap (days) start a new line")
    pl.add_argument("--progression-aware", action="store_true", help="require a documented progression")
    pl.add_argument("--pre-index", choices=["exclude", "line_zero"], help="handling of pre-index regimens")
    pl.add_argument("--cancers", default="index", choices=["index", "non_index", "all"])
    pl.add_argument("--compress", action="store_true", help="write .csv.gz")
    pl.set_defaults(func=cmd_lot)

    pa2 = sub.add_parser("aggregate", help="aggregate-only liver-metastasis report with disclosure control")
    pa2.add_argument("path", help="release folder (CRC for the challenge example; any cohort works)")
    pa2.add_argument("--out", required=True, help="output directory (one CSV per table plus report.json)")
    pa2.add_argument(
        "--min-count", type=int, default=aggregate.DisclosureControl().min_count, help="minimum cell size"
    )
    pa2.add_argument("--no-complementary", action="store_true", help="primary suppression only")
    pa2.add_argument("--index", default="advanced", choices=list(lot.INDEX_EVENTS), help="index event")
    pa2.add_argument(
        "--rules", default="default", help=f"line rules preset: {', '.join(sorted(lot.PRESETS))}"
    )
    pa2.add_argument(
        "--months", type=float, nargs="+", default=[6, 9], help="early-failure horizons in months"
    )
    pa2.add_argument("--genes", nargs="+", help="genes for the alteration table (default: the CRC list)")
    pa2.set_defaults(func=cmd_aggregate)

    pau = sub.add_parser(
        "audit", help="audit aggregate release folders: can a reader work out a small count?"
    )
    pau.add_argument(
        "folders", nargs="+", metavar="folder", help="a release folder; two are audited together"
    )
    pau.add_argument("--k", type=int, help="threshold of the audit (default: the one the release declares)")
    pau.add_argument("--cohort-size", type=int, help="the published number of patients in the cohort")
    pau.set_defaults(func=cmd_audit)

    pg = sub.add_parser(
        "ledger",
        help="make the ledger of a cohort, or take a release that was made beforehand into it",
        description="The ledger of a cohort holds every release that was given out for it, and a release "
        "enters it only when the audit of all of them, held together, passes. The ledgers lie in one folder, "
        "each in a subfolder that is named as its cohort.",
    )
    gsub = pg.add_subparsers(dest="ledger_command", required=True)
    gm = gsub.add_parser(
        "make",
        help="make the ledger of a cohort and fix its threshold and its number of patients",
        description="Make the ledger of a cohort in the subfolder of its name, which does not exist yet or "
        "is empty. The threshold and the number of patients are fixed here, and a ledger offers no way to "
        "change them. A cohort named synthetic_<COHORT>_<patients>_<seed> has the number of patients of its "
        "name. A cohort named as the folder of a public release, <COHORT>_<version>, has the number that "
        "the registry of the package publishes. Any other cohort needs --cohort-size.",
    )
    ga = gsub.add_parser(
        "admit",
        help="audit a release folder together with the ledger of its cohort, and enter it if that passes",
        description="Audit a release folder that was made beforehand together with every release of the "
        "ledger, at the threshold of the ledger and with its number of patients, and enter it as it is "
        "when that audit passes. The verdict is printed, and nothing else of the audit. The exit code is 0 "
        "for a release that was entered, 1 when the audit fails, and 2 when the audit is not settled or "
        "the command cannot run.",
    )
    for part in (gm, ga):
        part.add_argument(
            "--ledgers",
            required=True,
            metavar="FOLDER",
            help="the folder of the ledgers, which holds one subfolder for each cohort",
        )
        part.add_argument(
            "--cohort",
            required=True,
            metavar="NAME",
            help="the name of the cohort, which is also the name of its ledger folder",
        )
    gm.add_argument(
        "--k", type=int, required=True, help="the threshold at which everything in the ledger is audited"
    )
    gm.add_argument(
        "--cohort-size",
        type=int,
        help="the published number of patients, for a cohort that is neither synthetic nor a public release",
    )
    ga.add_argument("release", metavar="folder", help="the release folder that is taken into the ledger")
    ga.add_argument(
        "--time-limit", type=float, default=10.0, help="seconds for one question of the audit (default: 10)"
    )
    ga.add_argument(
        "--within",
        type=float,
        help="seconds for the whole step, the wait for the lock of the ledger included (default: no limit)",
    )
    pg.set_defaults(func=cmd_ledger)

    pm = sub.add_parser(
        "mcp",
        help="serve the package over the Model Context Protocol (needs the extra mcp)",
        description="Serve the package over the Model Context Protocol. Where nothing else is said, the "
        "server speaks on standard input and output: a client starts this command as a subprocess, and it "
        "ends when the client closes its input. With --transport http it listens at an address until it is "
        "stopped, and it takes no request without an access token that it can check. Every setting of the "
        "server is an argument of this command, and none is read from the environment.",
    )
    pm.add_argument(
        "--transport",
        choices=("stdio", "http"),
        default="stdio",
        help="how the server is served: stdio, on standard input and output, or http, over Streamable HTTP "
        "at --host and --port; http needs --issuer, --resource and --keys (default: stdio)",
    )
    pm.add_argument(
        "--host",
        default="127.0.0.1",
        metavar="ADDRESS",
        help="the address of this machine on which the server listens over HTTP (default: 127.0.0.1, which "
        "only this machine reaches)",
    )
    pm.add_argument(
        "--port",
        type=int,
        default=8000,
        metavar="PORT",
        help="the port on which the server listens over HTTP, from 1 to 65535 (default: 8000)",
    )
    pm.add_argument(
        "--allowed-host",
        action="append",
        dest="allowed_hosts",
        metavar="HOST",
        help="a further host that a request over HTTP may name, beside that of --resource and, on a "
        "--host that only this machine reaches, the names of this machine; written as a request names "
        "it, such as genie.example.org or 10.0.0.5:8000, or with :* for any port; can be given more "
        "than once",
    )
    pm.add_argument(
        "--allowed-origin",
        action="append",
        dest="allowed_origins",
        metavar="ORIGIN",
        help="a further origin from which a page in a browser may send requests over HTTP, beside that "
        "of --resource, such as https://app.example.org; can be given more than once",
    )
    pm.add_argument(
        "--ledgers",
        metavar="FOLDER",
        help="the folder of the ledgers, which holds one subfolder for each cohort, made with geniekit "
        "ledger make; without it the server serves no cohort",
    )
    pm.add_argument(
        "--releases",
        metavar="FOLDER",
        help="the folder that holds the release folders, each named <COHORT>_<version>; it is the setting "
        "of the holder of access, and without it the server reads no release",
    )
    pm.add_argument(
        "--out",
        metavar="FOLDER",
        help="the folder below which the tools of the server write files, each after a confirmation; "
        "without it the server offers no tool that writes",
    )
    pm.add_argument(
        "--limit",
        type=int,
        metavar="CELLS",
        help="the largest number of cells of a cohort that one request for a table may bring in; it has no "
        "default, and without it the server gives no table on demand",
    )
    pm.add_argument(
        "--tasks",
        type=int,
        metavar="NUMBER",
        help="the most tasks that the server holds at one time; with it the server may answer a long call "
        "of a client that supports the Tasks extension of the protocol with a handle, which that client "
        "polls; this part is experimental, it has no default, and without it every call is answered "
        "inside its request; it needs --ledgers",
    )
    pm.add_argument(
        "--within",
        type=float,
        default=60.0,
        metavar="SECONDS",
        help="seconds in which an audit of the server has to be settled; an audit that is not settled in "
        "time is left open (default: 60)",
    )
    pm.add_argument(
        "--time-limit",
        type=float,
        default=10.0,
        metavar="SECONDS",
        help="seconds for one question of an audit (default: 10)",
    )
    pm.add_argument(
        "--issuer",
        metavar="ADDRESS",
        help="the address of the authorization server whose tokens the server takes over HTTP; a token has "
        "to name it as its issuer",
    )
    pm.add_argument(
        "--resource",
        metavar="ADDRESS",
        help="the address under which clients reach the server over HTTP; a token has to be issued for it",
    )
    pm.add_argument(
        "--keys",
        metavar="KEYS",
        help="the key set of the issuer, a JSON Web Key Set as a file or at an https address; tokens are "
        "signed with asymmetric keys alone, so the server holds no secret; --issuer, --resource and --keys "
        "are given together, and over standard input and output no token is checked",
    )
    pm.set_defaults(func=cmd_mcp)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

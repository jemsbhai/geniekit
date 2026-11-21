"""The GENIE BPC CRC liver-metastasis example as an aggregate-only report.

:func:`liver_metastasis_report` reproduces the analysis the challenge
describes for the CRC cohort, with every output under disclosure control:

a. patients stratified by liver metastasis (ever, and relative to the index
   event), with demographics, stage, institution and treatment;
b. early treatment failure at 6 and 9 months after the start of first-line
   systemic therapy for advanced disease, by liver metastasis status;
c. frequencies of APC, TP53, KRAS, NRAS (and KRAS or NRAS), BRAF V600E,
   SMAD4 alterations and MSI-H or dMMR status, overall and by liver
   metastasis status;
d. comparisons of early failure between liver and non-liver metastasis and
   between genomic subgroups (RAS, BRAF V600E, MSI-H or dMMR).

The same function runs on any cohort that releases a liver metastasis flag
(all six do); the gene list is the CRC default and can be changed.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import numpy as np
import pandas as pd

from geniekit.io.cohort import CohortData
from geniekit.lot import LineRules, LinesOfTherapy, derive
from geniekit.lot.index import IndexSpec

from . import model
from .cohort import DAYS_PER_MONTH, analytic_table, first_index_cancers
from .disclosure import DisclosureControl
from .release import Statistics, Table, key
from .stats import kaplan_meier
from .summaries import (
    AggregateReport,
    early_failure_table,
    flag_frequency_table,
    frequency_table,
    km_table,
    numeric_summary,
)

__all__ = [
    "CRC_COMBINED",
    "CRC_GENES",
    "CRC_VARIANTS",
    "liver_metastasis_report",
    "liver_metastasis_truth",
]

CRC_GENES: tuple[str, ...] = ("APC", "TP53", "KRAS", "NRAS", "BRAF", "SMAD4")
CRC_VARIANTS: dict[str, str] = {"BRAF_V600E": "BRAF p.V600E"}
CRC_COMBINED: dict[str, tuple[str, ...]] = {"RAS_mut": ("KRAS", "NRAS")}
LIVER_LABELS = {True: "Liver metastasis", False: "No liver metastasis"}
TOTAL = "total"


def _lines_bucket(n: int) -> str:
    return "3 or more" if n >= 3 else str(n)


def _patients(table: pd.DataFrame) -> pd.DataFrame:
    """One row per patient from a table with one row per index cancer.

    A patient with more than one index cancer is represented by the first one (lowest sequence number).
    ``index_cancers`` says whether the patient has one index cancer or more than one, and ``liver_status``
    is the liver metastasis flag in words, with Unknown for a patient without the flag.
    """
    cancers = table.groupby("record_id", sort=False)["record_id"].transform("size")
    table = table.assign(index_cancers=["One" if n == 1 else "More than one" for n in cancers])
    table = first_index_cancers(table)
    table["liver_status"] = table["liver_mets"].map(LIVER_LABELS).astype(object)
    table["liver_status"] = table["liver_status"].where(table["liver_mets"].notna(), "Unknown")
    return table


def _words(flag: pd.Series) -> pd.Series:
    """A flag in words: Yes or No, and no value where the flag has none."""
    return flag.map({True: "Yes", False: "No"}).astype(object)


def _horizons(months: Iterable[float], what: str) -> list[float]:
    """Horizons in months, in ascending order. They are numbers above zero, and no two are the same."""
    horizons = sorted(float(month) for month in months)
    if not horizons or horizons[0] <= 0 or len(set(horizons)) != len(horizons):
        raise ValueError(f"{what}: distinct numbers of months above zero are needed")
    return horizons


def _course(table: pd.DataFrame, months: list[float]) -> list[str | None]:
    """Where each patient with a time to treatment failure stands at the horizons, in disjoint classes.

    A patient has failed by a horizon when the failure came on or before it, and is followed to a horizon
    when the time to failure, or to the end of follow-up without failure, reaches it. With the horizons 6
    and 9 the classes are: failed by 6 months; failed by 9 months, after 6; no failure by 9 months, followed
    9 or more; no failure, followed 6 to 9 months; no failure, followed under 6 months. The counts that the
    report prints are sums of these classes: the patients evaluable at a horizon are those who failed by it
    or were followed to it. A patient without a time to failure has no class.
    """
    time = pd.to_numeric(table["failure_days"], errors="coerce").tolist()
    event = pd.to_numeric(table["failure_event"], errors="coerce").fillna(0).astype(int).tolist()
    last = months[-1]
    course: list[str | None] = []
    for days, failed in zip(time, event, strict=True):
        if math.isnan(days):
            course.append(None)
            continue
        by = [month for month in months if days <= month * DAYS_PER_MONTH]
        to = [month for month in months if days >= month * DAYS_PER_MONTH]
        if failed == 1 and by:
            before = months.index(by[0]) - 1
            after = f", after {months[before]:g}" if before >= 0 else ""
            course.append(f"Failed by {by[0]:g} months{after}")
        elif len(to) == len(months):
            course.append(f"No failure by {last:g} months, followed {last:g} or more")
        elif to:
            course.append(f"No failure, followed {to[-1]:g} to {months[len(to)]:g} months")
        else:
            course.append(f"No failure, followed under {months[0]:g} months")
    return course


def _follow_up(table: pd.DataFrame, months: list[float]) -> list[str | None]:
    """How long each patient was followed from the index event, in classes cut at the horizons.

    The number of patients at risk at a horizon, as the report counts it, is the number followed for longer
    than the horizon, so it is a sum of these classes. A patient without a follow-up time has no class.
    """
    classes: list[str | None] = []
    for days in pd.to_numeric(table["os_from_index_days"], errors="coerce").tolist():
        if math.isnan(days):
            classes.append(None)
            continue
        beyond = sum(days > month * DAYS_PER_MONTH for month in months)
        if beyond == 0:
            classes.append(f"Up to {months[0]:g} months")
        elif beyond == len(months):
            classes.append(f"More than {months[-1]:g} months")
        else:
            classes.append(f"More than {months[beyond - 1]:g} months, up to {months[beyond]:g}")
    return classes


def _number(value: float) -> str:
    """A statistic as it is printed: a decimal number with one decimal place."""
    return f"{round(float(value), 1) + 0.0:.1f}"


def _quartiles(rows: pd.DataFrame) -> tuple[str | None, ...]:
    """The median and the quartiles of the age at diagnosis; no values where no patient has an age."""
    ages = pd.to_numeric(rows["age_dx_years"], errors="coerce").dropna()
    if ages.empty:
        return (None, None, None)
    q1, median, q3 = (float(value) for value in ages.quantile([0.25, 0.5, 0.75]))
    return (_number(median), _number(q1), _number(q3))


def _curve(
    days: pd.Series, events: pd.Series, months: list[float], *, failure: bool = False, median: bool = False
) -> tuple[str | None, ...]:
    """Kaplan-Meier estimates in percent at the horizons, each followed by its lower and its upper limit.

    With ``failure`` the estimates are of the cumulative probability of the event, and otherwise of
    survival. With ``median`` the median time in months comes last, and it has no value when it is not
    reached. Where there is no patient, no estimate has a value.
    """
    if len(days) == 0:
        return (None,) * (3 * len(months) + int(median))
    km = kaplan_meier(days, events)
    out: list[str | None] = []
    for month in months:
        estimate, low, high = km.at(month * DAYS_PER_MONTH)
        if failure:
            estimate, low, high = 1 - estimate, 1 - high, 1 - low
        out += [_number(100 * estimate), _number(100 * low), _number(100 * high)]
    if median:
        out.append(None if math.isnan(km.median) else _number(km.median / DAYS_PER_MONTH))
    return tuple(out)


def _by_group(
    table: pd.DataFrame,
    truth: model.Truth,
    members: Any,
    layout: Table,
    classes: Iterable[str] | None,
    label: str,
    columns: Iterable[str],
    values: Callable[[pd.DataFrame], tuple[str | None, ...]],
) -> Statistics | None:
    """Statistics of each group of a two-way table of the truth, and of all groups together.

    The groups are the levels of the column variable of ``layout``. The values of a group are taken over
    the patients of the population who are in one of ``classes``, which are levels of the row variable,
    and the line of the group rests on the cells of these classes in the group. Left out, the classes are
    all levels but the one of the patients without a value. The line of all groups rests on the cells of
    every group. There are no statistics when the truth lists none of the classes.
    """
    population, variable, by = layout.population, layout.rows, layout.columns
    variables = truth.populations[population].variables
    wanted = set(variables[variable]) - {model.MISSING} if classes is None else set(classes)
    kept = [level for level in variables[variable] if level in wanted]
    if not kept:
        return None
    if TOTAL in variables[by]:
        raise ValueError(f"variable {by}: a level reads {TOTAL}, the label of the line of all groups")
    of_class = np.array(model.classify(table[variable])[1], dtype=object)
    of_group = np.array(model.classify(table[by])[1], dtype=object)
    among = np.asarray(members, dtype=bool) & np.isin(of_class, kept)
    rests_on: dict[str, tuple[str, ...]] = {}
    lines: dict[str, tuple[str | None, ...]] = {}
    for group in variables[by]:
        rests_on[group] = tuple(key(population, **{variable: level, by: group}) for level in kept)
        rows = table[among & (of_group == group)]
        if len(rows) != sum(truth.counts[count] for count in rests_on[group]):
            raise ValueError(f"statistics by {by}: a line is not taken over the patients of its cells")
        lines[group] = values(rows)
    rests_on[TOTAL] = tuple(count for group in variables[by] for count in rests_on[group])
    lines[TOTAL] = values(table[among])
    return Statistics(label, tuple(columns), rests_on, lines)


def _statistics(
    table: pd.DataFrame,
    truth: model.Truth,
    layouts: Mapping[str, Table],
    members: Mapping[str, Any],
    failure_months: list[float],
    follow_up_months: list[float],
) -> dict[str, Statistics]:
    """The statistics of the report that are not functions of counts, under the names of their tables.

    Age rests on the cell of the patients with a recorded age, survival on the cells of those who died and
    of those who did not, and failure on the classes of the course.
    """
    estimate = "Kaplan-Meier estimate"
    limits = "in percent, with log-log 95% limits"

    def at(what: str, months: list[float]) -> list[str]:
        names = (what, "lower limit", "upper limit")
        return [f"{name} at {month:g} months" for month in months for name in names]

    def survival(rows: pd.DataFrame) -> tuple[str | None, ...]:
        return _curve(rows["os_from_index_days"], rows["died"].eq("Yes"), follow_up_months, median=True)

    def failure(rows: pd.DataFrame) -> tuple[str | None, ...]:
        return _curve(rows["failure_days"], rows["failure_event"], failure_months, failure=True)

    plans: dict[str, tuple[Any, ...]] = {
        "age_by_liver_mets": (
            ("Yes",),
            "Age at diagnosis in years, of the patients with a recorded age: median and quartiles",
            ("median", "q1", "q3"),
            _quartiles,
        ),
        "overall_survival_by_liver_mets": (
            ("Yes", "No"),
            f"Survival from the index event: {estimate} {limits}, and the median time in months of "
            f"{DAYS_PER_MONTH:g} days",
            (*at("survival %", follow_up_months), "median months"),
            survival,
        ),
    }
    for name in layouts:
        if name.startswith("early_failure_by_"):
            plans[name] = (
                None,
                f"Treatment failure after the start of the first line: {estimate} of the cumulative "
                f"probability {limits}",
                at("failure %", failure_months),
                failure,
            )
    out: dict[str, Statistics] = {}
    for name, (classes, label, columns, values) in plans.items():
        layout = layouts[name]
        lines = _by_group(table, truth, members[layout.population], layout, classes, label, columns, values)
        if lines is not None:
            out[name] = lines
    return out


def liver_metastasis_truth(
    data: CohortData,
    index: IndexSpec = "advanced",
    rules: LineRules | str | None = None,
    lines: LinesOfTherapy | None = None,
    *,
    whole: bool = False,
    months: Iterable[float] = (6, 9),
    genes: Iterable[str] = CRC_GENES,
    variants: Mapping[str, str] | None = None,
    combined: Mapping[str, Iterable[str]] | None = None,
    survival_months: Iterable[float] = (12, 24),
) -> model.Truth:
    """The true tables of the report, for a release policy to protect.

    Every count is a count of patients. Without ``whole`` the tables are those that classify all patients:
    by number of index cancers (one, or more than one), by liver metastasis status (with the patients whose
    status is unknown as a level of their own) and by the timing of liver metastasis relative to the index
    event. These are the counts that the notes of the report do not print.

    With ``whole=True`` the truth holds every count of the report, each as a cell or a margin of a one-way
    or two-way classification of a declared population, and the arguments after it are those of
    :func:`liver_metastasis_report`. The populations are parts of the cohort: the patients with a known
    liver metastasis status; among them those with an index event, those who started a first line and have
    a time to treatment failure, those with a follow-up time from the index event, and those with a
    sequenced sample; and, for the comparisons of genomic groups, the patients with an index event, a first
    line and a sequenced sample or a microsatellite or mismatch repair result. A patient without a value of
    a variable is counted in a level of its own. The tables of early failure and of survival are stated in
    disjoint classes, of which the counts of the report are sums: the course of each patient at the horizons
    in ``months``, whether the patient died, and the follow-up time in classes cut at ``survival_months``.
    The age table counts the patients with a recorded age, and each alteration has a table of its own.

    The whole truth also holds the statistics of the report that are not functions of counts, under the
    names of the tables that they belong to: the median and the quartiles of age, the Kaplan-Meier
    estimates of survival at ``survival_months`` with their limits and the median time, and the
    Kaplan-Meier estimates of failure at ``months`` with their limits. Each has a line for every group and
    one for all groups. The line of a group rests on the cells that classify the patients over whom its
    values are taken: the patients with a recorded age, those who died and those who did not, and the
    classes of the course. The line of all groups rests on the cells of every group. Percentages, intervals
    of proportions, risk differences and p-values are functions of the counts and are left to whoever
    reads them.

    The result is patient-derived and unprotected: it is held in memory, and a policy of
    :mod:`geniekit.aggregate.policies` turns it into a release.
    """
    lines = lines if lines is not None else derive(data, index=index, rules=rules)
    layouts = {
        "patients_by_index_cancers": Table("all", "index_cancers"),
        "patients_by_liver_mets": Table("all", "liver_status"),
        "liver_mets_timing": Table("all", "liver_mets_timing"),
    }
    if not whole:
        return model.tabulate(_patients(analytic_table(data, lines=lines)), layouts, cohort=data.label)
    failure_months = _horizons(months, "months")
    follow_up_months = _horizons(survival_months, "survival_months")
    genes = list(genes)
    variants = dict(CRC_VARIANTS if variants is None else variants)
    combined = dict(CRC_COMBINED if combined is None else combined)
    genomic = "mutations" in data and "cpt" in data
    table = _patients(
        analytic_table(
            data,
            lines=lines,
            genes=genes if genomic else (),
            variants=variants if genomic else None,
            combined=combined if genomic else None,
            msi="pathology" in data,
        )
    )
    known = table["liver_mets"].notna().to_numpy()
    with_index = table["index_days"].notna().to_numpy()
    timed = with_index & pd.to_numeric(table["failure_days"], errors="coerce").notna().to_numpy()
    followed = with_index & pd.to_numeric(table["os_from_index_days"], errors="coerce").notna().to_numpy()
    table = table.assign(
        age_recorded=_words(table["age_dx_years"].notna()),
        first_line=_words(table["first_line"]),
        lines_group=table["n_lines"].map(_lines_bucket),
        failure_course=_course(table, failure_months),
        died=_words(table["died"]),
        follow_up=_follow_up(table, follow_up_months),
    )
    status = "a known liver metastasis status"
    parts: dict[str, tuple[Any, ...]] = {
        "known": (f"Patients with {status}", known),
        "with_index": (f"Patients with {status} and an index event", known & with_index, "known"),
        "started": (
            f"Patients with {status} who started a first line and have a time to treatment failure",
            known & timed,
            "with_index",
        ),
        "followed": (
            f"Patients with {status} and a follow-up time from the index event",
            known & followed,
            "with_index",
        ),
    }
    # a. patients by liver metastasis status
    layouts["liver_mets_by_stage"] = Table("known", "liver_status", "stage_dx")
    layouts["sex_by_liver_mets"] = Table("known", "sex", "liver_status")
    layouts["age_by_liver_mets"] = Table("known", "age_recorded", "liver_status")
    layouts["institution_by_liver_mets"] = Table("known", "institution", "liver_status")
    if table["race_ethnicity"].notna().any():
        layouts["race_ethnicity_by_liver_mets"] = Table("known", "race_ethnicity", "liver_status")
    layouts["first_line_by_liver_mets"] = Table("with_index", "first_line", "liver_status")
    layouts["lines_by_liver_mets"] = Table("with_index", "lines_group", "liver_status")
    # b. early treatment failure after the first line, and survival from the index event
    layouts["early_failure_by_liver_mets"] = Table("started", "failure_course", "liver_status")
    layouts["overall_survival_by_liver_mets"] = Table("followed", "died", "liver_status")
    layouts["follow_up_by_liver_mets"] = Table("followed", "follow_up", "liver_status")
    # c. alterations, each in a table of its own, and d. early failure by genomic group
    if genomic:
        sequenced = table["sequenced"].to_numpy(dtype=bool)
        parts["sequenced"] = (f"Patients with {status} and a sequenced sample", known & sequenced, "known")
        flags = [f"{gene}_mut" for gene in genes] + list(combined) + list(variants)
        table = table.assign(**{flag: _words(table[flag]) for flag in flags})
        for flag in flags:
            layouts[f"{flag.lower()}_by_liver_mets"] = Table("sequenced", flag, "liver_status")
    if "msi_mmr" in table.columns:
        layouts["msi_mmr_by_liver_mets"] = Table("known", "msi_mmr", "liver_status")
    if genomic:
        for flag, name in (("RAS_mut", "ras"), ("BRAF_V600E", "braf_v600e")):
            if flag in flags:
                parts["sequenced_started"] = (
                    "Patients with an index event and a sequenced sample who started a first line and have "
                    "a time to treatment failure",
                    sequenced & timed,
                )
                layouts[f"early_failure_by_{name}"] = Table("sequenced_started", "failure_course", flag)
    if "msi_mmr" in table.columns:
        tested = table["msi_mmr"].isin(["MSI-H or dMMR", "MSS or pMMR"]).to_numpy()
        if (tested & with_index).any():
            parts["tested_started"] = (
                "Patients with an index event and a microsatellite or mismatch repair result who started a "
                "first line and have a time to treatment failure",
                tested & timed,
            )
            layouts["early_failure_by_msi_mmr"] = Table("tested_started", "failure_course", "msi_mmr")
    truth = model.tabulate(table, layouts, cohort=data.label, parts=parts)
    members = {"all": np.ones(len(table), dtype=bool), **{name: part[1] for name, part in parts.items()}}
    statistics = _statistics(table, truth, layouts, members, failure_months, follow_up_months)
    truth = dataclasses.replace(truth, statistics=statistics)
    model.check(truth)
    return truth


def liver_metastasis_report(
    data: CohortData,
    control: DisclosureControl | None = None,
    index: IndexSpec = "advanced",
    rules: LineRules | str | None = None,
    lines: LinesOfTherapy | None = None,
    months: Iterable[float] = (6, 9),
    genes: Iterable[str] = CRC_GENES,
    variants: Mapping[str, str] | None = None,
    combined: Mapping[str, Iterable[str]] | None = None,
    survival_months: Iterable[float] = (12, 24),
) -> AggregateReport:
    """Build the liver-metastasis report; returns only disclosure-controlled tables.

    ``index`` and ``rules`` are passed to :func:`geniekit.lot.derive` (or give
    a ready ``lines`` result); ``months`` are the early-failure horizons.
    """
    ctl = control if control is not None else DisclosureControl()
    variants = dict(CRC_VARIANTS if variants is None else variants)
    combined = dict(CRC_COMBINED if combined is None else combined)
    lines = lines if lines is not None else derive(data, index=index, rules=rules)
    genomic = "mutations" in data and "cpt" in data
    # one row per patient: every table below counts patients, each once
    table = _patients(
        analytic_table(
            data,
            lines=lines,
            genes=genes if genomic else (),
            variants=variants if genomic else None,
            combined=combined if genomic else None,
            msi="pathology" in data,
        )
    )
    months = list(months)
    report = AggregateReport(
        name=f"{data.label} liver metastasis report",
        settings={
            "cohort": data.label,
            "unit": "patient",
            "index_event": lines.index_event,
            "rules": lines.rules.describe(),
            "disclosure": ctl.describe(),
            "months": months,
            "genes": list(genes),
            "variants": variants,
            "combined": {k: list(v) for k, v in combined.items()},
        },
        notes=[
            "All tables are aggregate: counts below the minimum cell size and statistics derived from them "
            "are "
            "suppressed; complementary suppression protects suppressed counts against table margins.",
            "Liver metastasis: the released flag (metastasis to the liver at diagnosis for stage IV cancers, "
            "or post-diagnosis), populated for the patient's first BPC Project Cancer.",
            f"Index event: {lines.index_event}; lines of therapy by geniekit.lot with the rules in settings.",
            "Unit: every count is a count of patients. A patient with more than one index cancer is counted "
            "once, by the first one (lowest sequence number).",
            "Patients with an unknown liver metastasis status are counted in patients_by_liver_mets only.",
        ],
    )
    # labels for stratification: patients with an unknown liver status appear in the first table only
    table["liver"] = table["liver_status"].where(table["liver_mets"].notna(), None)
    adv = table[table["index_days"].notna()].copy()
    adv["lines_group"] = adv["n_lines"].map(_lines_bucket)

    # a. patients stratified by liver metastasis
    report.add(
        frequency_table(table, "liver_status", control=ctl, name="patients_by_liver_mets"),
        "patients_by_liver_mets",
    )
    report.add(
        frequency_table(table, "liver_mets_timing", control=ctl, name="liver_mets_timing"),
        "liver_mets_timing",
    )
    report.add(
        frequency_table(table, "liver", by="stage_dx", control=ctl, name="liver_mets_by_stage", dropna=True),
        "liver_mets_by_stage",
    )
    report.add(frequency_table(table, "sex", by="liver", control=ctl, dropna=True), "sex_by_liver_mets")
    report.add(numeric_summary(table, "age_dx_years", by="liver", control=ctl), "age_by_liver_mets")
    report.add(
        frequency_table(table, "institution", by="liver", control=ctl, dropna=True),
        "institution_by_liver_mets",
    )
    if table["race_ethnicity"].notna().any():
        report.add(
            frequency_table(table, "race_ethnicity", by="liver", control=ctl, dropna=True),
            "race_ethnicity_by_liver_mets",
        )
    report.add(
        frequency_table(
            adv, "first_line", by="liver", control=ctl, name="first line after index by liver", dropna=True
        ),
        "first_line_by_liver_mets",
    )
    report.add(
        frequency_table(
            adv, "lines_group", by="liver", control=ctl, name="lines of therapy by liver", dropna=True
        ),
        "lines_by_liver_mets",
    )
    # b. early treatment failure after first-line therapy
    report.add(
        early_failure_table(adv, months=months, by="liver", control=ctl, reference="No liver metastasis"),
        "early_failure_by_liver_mets",
    )
    report.add(
        km_table(
            adv,
            "os_from_index_days",
            "died",
            by="liver",
            at_months=survival_months,
            control=ctl,
            name="overall survival from index by liver",
        ),
        "overall_survival_by_liver_mets",
    )
    # c. genomic frequencies
    if genomic:
        flags = [f"{g}_mut" for g in genes] + list(combined) + list(variants)
        report.add(
            flag_frequency_table(
                table,
                flags,
                by="liver",
                control=ctl,
                subset="sequenced",
                name="alterations by liver",
            ),
            "alterations_by_liver_mets",
        )
    if "msi_mmr" in table.columns:
        report.add(
            frequency_table(table, "msi_mmr", by="liver", control=ctl, dropna=True), "msi_mmr_by_liver_mets"
        )
    # d. comparisons between genomic subgroups
    if genomic:
        seq = adv[adv["sequenced"]].copy()
        for col, label in [("RAS_mut", "ras"), ("BRAF_V600E", "braf_v600e")]:
            if col in seq.columns:
                seq[label] = seq[col].map({True: f"{col}: yes", False: f"{col}: no"}).astype(object)
                report.add(
                    early_failure_table(seq, months=months, by=label, control=ctl, reference=f"{col}: no"),
                    f"early_failure_by_{label}",
                )
    if "msi_mmr" in adv.columns and adv["msi_mmr"].isin(["MSI-H or dMMR", "MSS or pMMR"]).any():
        tested = adv[adv["msi_mmr"].isin(["MSI-H or dMMR", "MSS or pMMR"])]
        report.add(
            early_failure_table(tested, months=months, by="msi_mmr", control=ctl, reference="MSS or pMMR"),
            "early_failure_by_msi_mmr",
        )
    return report

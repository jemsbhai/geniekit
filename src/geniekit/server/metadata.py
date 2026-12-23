"""Tools and resources on the metadata that the package ships.

They answer from three things: the registry of the public releases, the data dictionary that was compiled
from the Variable Synopses of the six cohorts, and the crosswalk of harmonization rules. No cohort is
generated or read for them, so they need no setting and every server offers them.

A tool is called by a model and takes arguments. A resource is read by the application under an address
that starts with ``geniekit://``, and gives the same metadata in larger pieces.

A tool takes the arguments that it declares and refuses any other in the words of the server. The SDK would
leave such an argument out, and a misspelled argument would be answered as if it had not been given. Every
tool of the server does so through :func:`_declared_only`, with the context of its call, which is no
argument of the tool and is left out by a call from Python.
"""

from __future__ import annotations

import difflib
import inspect
from collections import Counter
from collections.abc import Callable
from functools import lru_cache
from typing import Annotated, Any, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ResourceNotFoundError, ToolError
from mcp.server.mcpserver.resolve import find_resolved_parameters
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from .. import dictionary, harmonize, releases

__all__ = [
    "ANNOTATIONS",
    "CROSSWALK",
    "DICTIONARY",
    "DICTIONARY_TABLE",
    "DIFFERENCES",
    "REGISTRY",
    "CrosswalkRule",
    "CrosswalkRules",
    "Declaration",
    "DeclaredInTable",
    "DeclaredVariable",
    "DictionaryCohort",
    "DictionaryOverview",
    "DictionaryPart",
    "DictionaryTable",
    "Difference",
    "PublicRelease",
    "PublicReleases",
    "VariableDifferences",
    "VariableLookup",
    "crosswalk",
    "dictionary_overview",
    "dictionary_table",
    "list_crosswalk_rules",
    "list_public_releases",
    "list_variable_differences",
    "lookup_variable",
    "register",
    "registry",
]

#: What the tools of this module declare about themselves: they change nothing, and they answer from the
#: files of the package alone.
ANNOTATIONS = ToolAnnotations(read_only_hint=True, open_world_hint=False)

#: The addresses of the resources. The last one is a template: a cohort and a table fill it in.
REGISTRY = "geniekit://registry"
DICTIONARY = "geniekit://dictionary"
CROSSWALK = "geniekit://crosswalk"
DICTIONARY_TABLE = "geniekit://dictionary/{cohort}/{table}"

#: The kinds of difference between the declarations of a variable, as the data dictionary tells them.
DIFFERENCES = ("missing_in_some", "dtype", "value_set", "value_text", "label")

_LABELS = f"{', '.join(releases.COHORTS[:-1])} or {releases.COHORTS[-1]}"

#: The argument that restricts an answer to one cohort.
Cohort = Annotated[
    str | None,
    Field(
        description=(
            f"One cohort: {_LABELS}; upper and lower case are the same. "
            "Left out, the answer covers all cohorts."
        )
    ),
]

#: The argument that restricts an answer to one table of the data dictionary.
Table = Annotated[
    Literal[dictionary.TABLES] | None,
    Field(description="One table of the data dictionary. Left out, the answer covers all tables."),
]


# ----------------------------------------------------------------------------- what the tools give
class PublicRelease(BaseModel):
    """One public release, as the registry of the package records it."""

    cohort: str = Field(description="Label of the cohort.")
    version: str = Field(description="Version of the release.")
    label: str = Field(description="Cohort and version as one text.")
    full_name: str = Field(description="Name of the cancer type of the cohort.")
    n_patients: int = Field(description="Published number of patients in the release.")
    institutions: list[str] = Field(description="Contributing institutions.")
    schema_generation: int = Field(description="Generation of the release schema, 1 or 2.")
    release_folder: str = Field(description="Synapse id of the folder of the release.")
    synapse_url: str = Field(description="Address of that folder on Synapse.")
    cbioportal_study_id: str = Field(description="Id of the study on the cBioPortal of GENIE.")
    cbioportal_url: str = Field(description="Address of that study.")
    clinical_tables: list[str] = Field(description="Names of its clinical tables in geniekit.")
    genomic_tables: list[str] = Field(description="Names of its genomic files in geniekit.")
    sources: dict[str, str] = Field(description="Public pages and documents on the release.")


class PublicReleases(BaseModel):
    """The public releases that the registry of the package holds."""

    registry_generated_on: str = Field(description="Date on which the registry was generated.")
    releases: list[PublicRelease] = Field(
        description="The releases, in the order in which GENIE released the cohorts."
    )


class Declaration(BaseModel):
    """How one cohort declares a variable."""

    cohort: str = Field(description="Label of the cohort.")
    label: str = Field(description="Label of the variable in the Variable Synopsis of the cohort.")
    dtype: str = Field(description="Declared type: Character or Numeric.")
    values: list[str] = Field(description="Permitted values, as the synopsis writes them.")
    released: bool = Field(description="False where the released file does not hold the declared variable.")


class DeclaredInTable(BaseModel):
    """The declarations of a variable in one table of the data dictionary."""

    table: str = Field(description="Table of the data dictionary.")
    present_in: list[str] = Field(description="Cohorts that declare the variable in this table.")
    missing_in: list[str] = Field(description="Cohorts that do not.")
    differences: list[str] = Field(
        description=f"How the declarations differ between the cohorts: any of {', '.join(DIFFERENCES)}."
    )
    declarations: list[Declaration] = Field(description="One declaration for each cohort that has one.")


class VariableLookup(BaseModel):
    """How the cohorts declare one variable."""

    variable: str = Field(description="Name of the variable.")
    tables: list[DeclaredInTable] = Field(description="The tables that declare it, each with its cohorts.")


class Difference(BaseModel):
    """One way in which the cohorts do not declare a variable alike."""

    table: str = Field(description="Table of the data dictionary.")
    variable: str = Field(description="Name of the variable.")
    kind: str = Field(description=f"Kind of difference: one of {', '.join(DIFFERENCES)}.")
    present_in: list[str] = Field(description="Cohorts that declare the variable in this table.")
    detail: str = Field(description="What differs, in words.")


class VariableDifferences(BaseModel):
    """Differences between the cohorts in what they declare, a part of the list at a time."""

    total: int = Field(description="Number of differences that the request selects.")
    offset: int = Field(description="Place of the first difference given here among those selected.")
    by_table: dict[str, int] = Field(description="Number of the selected differences in each table.")
    by_kind: dict[str, int] = Field(description="Number of the selected differences of each kind.")
    differences: list[Difference] = Field(description="The differences from the offset on, up to the limit.")


class CrosswalkRule(BaseModel):
    """One rule of the crosswalk."""

    id: str = Field(description="Name of the rule.")
    kind: str = Field(description=f"Kind of rule: one of {', '.join(harmonize.crosswalk.RULE_KINDS)}.")
    table: str = Field(description="Table of the data dictionary that the rule works on, or * for all.")
    cohorts: list[str] = Field(description="Cohorts that the rule applies to.")
    variables: list[str] = Field(
        description=(
            "Variables that the rule works on, under the names that they have when it is applied. "
            "It can be empty, as for a rule that derives a variable."
        )
    )
    caveat: str | None = Field(
        description="Mark of a reservation about the rule, which the report of a harmonization repeats."
    )
    basis: str = Field(description="Why the rule holds, from the data guides and the synopses.")
    params: dict[str, Any] = Field(description="What the rule does: its names, its map or its method.")


class CrosswalkRules(BaseModel):
    """Rules of the crosswalk, in the order in which they are applied."""

    version: int = Field(description="Version of the crosswalk.")
    generated: str = Field(description="Date of the crosswalk.")
    generations: dict[str, list[str]] = Field(description="The cohorts of each schema generation.")
    rules: list[CrosswalkRule] = Field(description="The rules that the request selects.")


# ----------------------------------------------------------------------------- what the resources give
class DeclaredVariable(BaseModel):
    """One variable of one table of one cohort."""

    variable: str
    label: str
    dtype: str
    values: list[str]
    released: bool


class DictionaryTable(BaseModel):
    """The variables that one cohort declares for one table."""

    cohort: str
    version: str
    table: str
    variables: list[DeclaredVariable]


class DictionaryPart(BaseModel):
    """One table of one cohort in the data dictionary: how many variables it declares, and its address."""

    table: str
    variables: int
    address: str


class DictionaryCohort(BaseModel):
    """What the data dictionary holds for one cohort, and the Variable Synopsis that it was compiled from."""

    cohort: str
    version: str
    schema_generation: int
    variable_synopsis: str | None
    tables: list[DictionaryPart]


class DictionaryOverview(BaseModel):
    """What the data dictionary holds, and where its parts are read."""

    tables: list[str]
    template: str
    cohorts: list[DictionaryCohort]


# ----------------------------------------------------------------------------- helpers
def _described(function: Callable[..., object]) -> str:
    """The description of a tool or a resource: its docstring, with each paragraph on one line."""
    paragraphs = inspect.cleandoc(function.__doc__ or "").split("\n\n")
    return "\n\n".join(" ".join(paragraph.split()) for paragraph in paragraphs)


def _declared_only(ctx: Context | None, tool: Callable[..., object]) -> None:
    """Refuse a call that gives ``tool`` an argument which it does not declare.

    The SDK leaves such an argument out and calls the tool without it, so a misspelled argument would be
    answered as if it had not been given. ``ctx`` is the context of the call, which holds the arguments as
    they were sent. A call from Python has none, and Python itself refuses an argument that a function does
    not take. The refusal is a ToolError in the words of the server, which name the argument and the
    arguments that the tool declares.

    A parameter that the SDK fills in before the tool runs (``Annotated[..., Resolve(...)]``) is no argument
    of the tool: like the context, it is missing from the input schema, and the SDK leaves a value out that
    a caller sends under its name. So such a name is refused as any other that the tool does not declare.
    """
    if ctx is None:
        return
    filled = find_resolved_parameters(tool)
    declared = [name for name in inspect.signature(tool).parameters if name != "ctx" and name not in filled]
    sent = (ctx.request_context.params or {}).get("arguments") or {}
    for name in sent:
        if name not in declared:
            known = f"Its arguments are {', '.join(declared)}." if declared else "It takes no argument."
            raise ToolError(f"The tool {tool.__name__} takes no argument {name!r}. {known}")


def _label(cohort: str) -> str | None:
    """The label of a cohort as the package takes its name, or None for a name that it does not know."""
    try:
        return releases.normalize_cohort(cohort)
    except ValueError:
        return None


def _unknown_cohort(name: str) -> str:
    """The words of the server for a cohort that the registry does not hold."""
    return f"Unknown cohort {name!r}. The cohorts are {', '.join(releases.COHORTS)}."


def _chosen_cohort(cohort: str | None) -> str | None:
    """The label of the cohort that a tool was given, or None where it was given none."""
    if cohort is None:
        return None
    label = _label(cohort)
    if label is None:
        raise ToolError(_unknown_cohort(cohort))
    return label


def _public(release: releases.Release) -> PublicRelease:
    """A release of the registry as the tool gives it."""
    return PublicRelease(
        cohort=release.cohort,
        version=release.version,
        label=release.label,
        full_name=release.full_name,
        n_patients=release.n_patients,
        institutions=list(release.institutions),
        schema_generation=release.schema_generation,
        release_folder=release.release_folder,
        synapse_url=release.synapse_url,
        cbioportal_study_id=release.cbioportal_study_id,
        cbioportal_url=release.cbioportal_url,
        clinical_tables=sorted(release.clinical),
        genomic_tables=sorted(release.genomic),
        sources=dict(release.sources),
    )


def _kinds(compared: dictionary.VariableComparison) -> list[str]:
    """The kinds of difference that a comparison shows, named as the data dictionary names them."""
    shown = (
        compared.missing_in,
        compared.dtype_conflict,
        compared.value_set_conflict,
        compared.value_text_conflict,
        compared.label_conflict,
    )
    return [kind for kind, there in zip(DIFFERENCES, shown, strict=True) if there]


def _declared_in(declared: dictionary.DataDictionary, variable: str, table: str) -> DeclaredInTable:
    """The declarations of a variable in one table, cohort by cohort."""
    compared = declared.compare(variable, table)
    rows = declared.lookup(variable, table).to_dict("records")
    return DeclaredInTable(
        table=table,
        present_in=list(compared.present_in),
        missing_in=list(compared.missing_in),
        differences=_kinds(compared),
        declarations=[
            Declaration(
                cohort=row["cohort"],
                label=row["label"],
                dtype=row["dtype"],
                values=list(row["values"]),
                released=bool(row["released"]),
            )
            for row in rows
        ],
    )


@lru_cache(maxsize=1)
def _differences() -> tuple[Difference, ...]:
    """Every difference that the data dictionary tells, worked out once."""
    rows = dictionary.load().differences().to_dict("records")
    return tuple(
        Difference(
            table=row["table"],
            variable=row["variable"],
            kind=row["kind"],
            present_in=row["present_in"].split(","),
            detail=row["detail"],
        )
        for row in rows
    )


def _rule(rule: harmonize.Rule) -> CrosswalkRule:
    """A rule of the crosswalk as the tool gives it."""
    return CrosswalkRule(
        id=rule.id,
        kind=rule.kind,
        table=rule.table,
        cohorts=list(rule.cohorts),
        variables=list(rule.variables),
        caveat=rule.caveat,
        basis=rule.basis,
        params=dict(rule.params),
    )


# ----------------------------------------------------------------------------- the tools
def list_public_releases(cohort: Cohort = None, ctx: Context | None = None) -> PublicReleases:
    """List the public AACR Project GENIE BPC releases that the package knows.

    For each release: its cohort and version, the published number of patients, the contributing
    institutions, its folder on Synapse, its study on cBioPortal, and the names of its clinical and
    genomic tables. The answer comes from the registry that the package ships. No release is read for it,
    and it needs no access to the data. Downloading a release needs an approved GENIE access request on
    Synapse.
    """
    _declared_only(ctx, list_public_releases)
    label = _chosen_cohort(cohort)
    return PublicReleases(
        registry_generated_on=releases.registry_generated_on(),
        releases=[_public(release) for release in releases.list_releases(label)],
    )


def lookup_variable(
    variable: Annotated[str, Field(description="Name of the variable, as the Variable Synopses write it.")],
    table: Table = None,
    ctx: Context | None = None,
) -> VariableLookup:
    """Show how each cohort declares one variable.

    For every table of the data dictionary that holds the variable: the cohorts that declare it and
    those that do not, how the declarations differ, and for each cohort the label, the type and the
    permitted values. The data dictionary was compiled from the Variable Synopsis of each public release.
    It describes the data and holds none.
    """
    _declared_only(ctx, lookup_variable)
    declared = dictionary.load()
    name = variable.strip().lower()
    held = set(declared.lookup(name)["table"])
    if not held:
        close = difflib.get_close_matches(name, declared.frame["variable"].unique(), n=5, cutoff=0.6)
        hint = f" Close names: {', '.join(close)}." if close else ""
        raise ToolError(f"No cohort declares a variable {variable!r}.{hint}")
    tables = [known for known in dictionary.TABLES if known in held]
    if table is not None and table not in held:
        raise ToolError(
            f"The table {table!r} declares no variable {name!r}. It is declared in: {', '.join(tables)}."
        )
    chosen = tables if table is None else [table]
    return VariableLookup(variable=name, tables=[_declared_in(declared, name, each) for each in chosen])


def list_variable_differences(
    table: Table = None,
    kinds: Annotated[
        list[Literal[DIFFERENCES]] | None,
        Field(description="Kinds of difference to list. Left out, all kinds are listed."),
    ] = None,
    limit: Annotated[int, Field(ge=1, le=500, description="Largest number of differences to give.")] = 50,
    offset: Annotated[int, Field(ge=0, description="Number of selected differences to pass over.")] = 0,
    ctx: Context | None = None,
) -> VariableDifferences:
    """List the variables that the cohorts do not declare alike.

    A difference is one of five kinds: missing_in_some (not every cohort declares the variable), dtype
    (the declared types differ), value_set (the permitted values differ), value_text (the same values in
    another spelling) and label (the labels differ). The answer counts the selected differences by table
    and by kind and gives them a part at a time: ask again with a higher offset for the next part.
    """
    _declared_only(ctx, list_variable_differences)
    wanted = set(kinds or DIFFERENCES)
    chosen = [
        difference
        for difference in _differences()
        if (table is None or difference.table == table) and difference.kind in wanted
    ]
    tables = Counter(difference.table for difference in chosen)
    found = Counter(difference.kind for difference in chosen)
    return VariableDifferences(
        total=len(chosen),
        offset=offset,
        by_table={name: tables[name] for name in dictionary.TABLES if tables[name]},
        by_kind={name: found[name] for name in DIFFERENCES if found[name]},
        differences=chosen[offset : offset + limit],
    )


def list_crosswalk_rules(
    cohort: Cohort = None,
    table: Table = None,
    kinds: Annotated[
        list[Literal[harmonize.crosswalk.RULE_KINDS]] | None,
        Field(description="Kinds of rule to list. Left out, all kinds are listed."),
    ] = None,
    ctx: Context | None = None,
) -> CrosswalkRules:
    """List the rules by which the package harmonizes the cohorts.

    A rule is one of six kinds: rename (a variable gets the name that the later releases use), recode
    (values are mapped one to one), collapse (values are mapped onto a coarser list, and the original
    value is kept), coerce (a type is converted), derive (a new variable is computed) and note (nothing
    changes: a known difference is left as it is). Every rule names its cohorts, its variables and the
    basis for it. The rules are given in the order in which they are applied.
    """
    _declared_only(ctx, list_crosswalk_rules)
    crosswalk = harmonize.load_crosswalk()
    label = _chosen_cohort(cohort)
    wanted = set(kinds or harmonize.crosswalk.RULE_KINDS)
    return CrosswalkRules(
        version=crosswalk.version,
        generated=crosswalk.generated,
        generations={str(number): list(cohorts) for number, cohorts in crosswalk.generations.items()},
        rules=[
            _rule(rule)
            for rule in crosswalk.rules
            if (label is None or label in rule.cohorts)
            and (table is None or rule.table in (table, "*"))
            and rule.kind in wanted
        ],
    )


# ----------------------------------------------------------------------------- the resources
def registry() -> dict[str, Any]:
    """The registry of the public releases as the package ships it.

    For each of the six releases: the cohort, its published number of patients, its institutions, and
    the Synapse id of every clinical, genomic, cBioPortal and documentation file.
    """
    return releases.load_registry()


def dictionary_overview() -> DictionaryOverview:
    """What the data dictionary holds: for each cohort its tables and how many variables each declares.

    The tables of a cohort are read one at a time, under the address that the overview gives for each.
    """
    declared = dictionary.load()
    cohorts = []
    for cohort in declared.cohorts:
        rows = declared.variables(cohort)
        numbers = Counter(rows["table"])
        cohorts.append(
            DictionaryCohort(
                cohort=cohort,
                version=rows["version"].iloc[0],
                schema_generation=declared.schema_generation(cohort),
                variable_synopsis=releases.get_release(cohort).sources.get("variable_synopsis_url"),
                tables=[
                    DictionaryPart(
                        table=table,
                        variables=numbers[table],
                        address=DICTIONARY_TABLE.format(cohort=cohort, table=table),
                    )
                    for table in dictionary.TABLES
                    if numbers[table]
                ],
            )
        )
    return DictionaryOverview(tables=list(dictionary.TABLES), template=DICTIONARY_TABLE, cohorts=cohorts)


def dictionary_table(cohort: str, table: str) -> DictionaryTable:
    """The variables that one cohort declares for one table, in the order of its Variable Synopsis.

    For each variable: its label, its type, its permitted values, and whether the released file holds it.
    """
    declared = dictionary.load()
    label = _label(cohort)
    if label is None:
        raise ResourceNotFoundError(_unknown_cohort(cohort))
    if table not in dictionary.TABLES:
        raise ResourceNotFoundError(
            f"Unknown table {table!r}. The tables are {', '.join(dictionary.TABLES)}."
        )
    rows = declared.variables(label, table)
    if rows.empty:
        raise ResourceNotFoundError(f"The cohort {label} has no table {table!r}.")
    return DictionaryTable(
        cohort=label,
        version=rows["version"].iloc[0],
        table=table,
        variables=[
            DeclaredVariable(
                variable=row["variable"],
                label=row["label"],
                dtype=row["dtype"],
                values=list(row["values"]),
                released=bool(row["released"]),
            )
            for row in rows.to_dict("records")
        ],
    )


def crosswalk() -> CrosswalkRules:
    """The crosswalk of the package: every rule by which it harmonizes the cohorts.

    The rules are given in the order in which they are applied, each with its kind, its cohorts, its
    variables and the basis for it.
    """
    return list_crosswalk_rules()


# ----------------------------------------------------------------------------- registration
_TOOLS = (
    (list_public_releases, "List the public releases"),
    (lookup_variable, "Look up a variable"),
    (list_variable_differences, "List the differences between the cohorts"),
    (list_crosswalk_rules, "List the harmonization rules"),
)

_RESOURCES = (
    (registry, REGISTRY, "registry", "Registry of the public releases"),
    (dictionary_overview, DICTIONARY, "dictionary", "Data dictionary: overview"),
    (crosswalk, CROSSWALK, "crosswalk", "Crosswalk of harmonization rules"),
    (dictionary_table, DICTIONARY_TABLE, "dictionary_table", "Data dictionary: one table of a cohort"),
)


def register(server: MCPServer) -> None:
    """Add the tools and the resources of this module to ``server``, in a fixed order."""
    for tool, title in _TOOLS:
        server.add_tool(tool, title=title, description=_described(tool), annotations=ANNOTATIONS)
    for function, address, name, title in _RESOURCES:
        server.resource(
            address,
            name=name,
            title=title,
            description=_described(function),
            mime_type="application/json",
        )(function)

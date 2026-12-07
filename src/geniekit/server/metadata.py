"""Tools on the metadata that the package ships.

They answer from the registry of the public releases. No cohort is generated or read for them, so they
need no setting and every server offers them.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Annotated

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from .. import releases

__all__ = ["PublicRelease", "PublicReleases", "list_public_releases", "register"]

#: What the tools of this module declare about themselves: they change nothing, and they answer from the
#: files of the package alone.
ANNOTATIONS = ToolAnnotations(read_only_hint=True, open_world_hint=False)

#: The argument that restricts an answer to one cohort.
Cohort = Annotated[
    str | None,
    Field(
        description=(
            f"One cohort: {', '.join(releases.COHORTS[:-1])} or {releases.COHORTS[-1]}; upper and lower "
            "case are the same. Left out, the answer covers all cohorts."
        )
    ),
]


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


def _described(tool: Callable[..., object]) -> str:
    """The description of a tool for a client: its docstring, with each paragraph on one line."""
    paragraphs = inspect.cleandoc(tool.__doc__ or "").split("\n\n")
    return "\n\n".join(" ".join(paragraph.split()) for paragraph in paragraphs)


def _unknown_cohort(name: str) -> str:
    """The words of the server for a cohort that the registry does not hold."""
    return f"Unknown cohort {name!r}. The cohorts are {', '.join(releases.COHORTS)}."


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


def list_public_releases(cohort: Cohort = None) -> PublicReleases:
    """List the public AACR Project GENIE BPC releases that the package knows.

    For each release: its cohort and version, the published number of patients, the contributing
    institutions, its folder on Synapse, its study on cBioPortal, and the names of its clinical and
    genomic tables. The answer comes from the registry that the package ships. No release is read for it,
    and it needs no access to the data. Downloading a release needs an approved GENIE access request on
    Synapse.
    """
    label = None
    if cohort is not None:
        try:
            label = releases.normalize_cohort(cohort)
        except ValueError:
            raise ToolError(_unknown_cohort(cohort)) from None
    return PublicReleases(
        registry_generated_on=releases.registry_generated_on(),
        releases=[_public(release) for release in releases.list_releases(label)],
    )


def register(server: MCPServer) -> None:
    """Add the tools of this module to ``server``."""
    server.add_tool(
        list_public_releases,
        title="List the public releases",
        description=_described(list_public_releases),
        annotations=ANNOTATIONS,
    )

"""Helpers for exposing configured skill directories to DeepAgents."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from deepagents.backends.composite import CompositeBackend
from deepagents.backends.filesystem import FilesystemBackend
from deepagents.backends.protocol import (
    PERMISSION_DENIED,
    BackendFactory,
    BackendProtocol,
    EditResult,
    FileUploadResponse,
    WriteResult,
)
from deepagents.backends.state import StateBackend


@dataclass(frozen=True, slots=True)
class SkillSourceSpec:
    """One configured skill source exposed through a DeepAgents backend route."""

    path: str
    label: str
    filesystem_path: Path


class ReadOnlySkillFilesystemBackend(FilesystemBackend):
    """Expose a skill directory as a read-only DeepAgents filesystem backend."""

    def __init__(self, root_dir: str | Path) -> None:
        """Create a virtual filesystem backend rooted at one skill directory."""

        super().__init__(root_dir=root_dir, virtual_mode=True)

    def write(self, file_path: str, content: str) -> WriteResult:
        """Reject write attempts against read-only skill content."""

        return WriteResult(error=PERMISSION_DENIED)

    async def awrite(self, file_path: str, content: str) -> WriteResult:
        """Reject async write attempts against read-only skill content."""

        return self.write(file_path, content)

    def edit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,  # noqa: FBT001, FBT002
    ) -> EditResult:
        """Reject edit attempts against read-only skill content."""

        return EditResult(error=PERMISSION_DENIED)

    async def aedit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,  # noqa: FBT001, FBT002
    ) -> EditResult:
        """Reject async edit attempts against read-only skill content."""

        return self.edit(file_path, old_string, new_string, replace_all=replace_all)

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        """Reject bulk upload attempts against read-only skill content."""

        return [FileUploadResponse(path=path, error=PERMISSION_DENIED) for path, _content in files]


def build_skill_source_specs(skill_paths: Sequence[Path]) -> list[SkillSourceSpec]:
    """Map configured skill directories to stable DeepAgents source identifiers."""

    specs: list[SkillSourceSpec] = []
    used_names: set[str] = set()
    for skill_path in skill_paths:
        source_name = _unique_skill_source_name(skill_path, used_names)
        used_names.add(source_name)
        specs.append(
            SkillSourceSpec(
                path=f"/skills/{source_name}/",
                label=source_name,
                filesystem_path=skill_path,
            )
        )
    return specs


def build_skill_source_paths(skill_sources: Sequence[SkillSourceSpec]) -> list[str]:
    """Return DeepAgents skill source paths in their declared order."""

    return [source.path for source in skill_sources]


def build_skill_backend(
    default_backend: BackendProtocol | BackendFactory | None,
    skill_sources: Sequence[SkillSourceSpec],
) -> BackendProtocol | BackendFactory | None:
    """Wrap the runtime backend with read-only skill routes when skills are configured."""

    if not skill_sources:
        return default_backend

    routes = {
        source.path: ReadOnlySkillFilesystemBackend(source.filesystem_path)
        for source in skill_sources
    }
    if callable(default_backend):

        def backend_for_runtime(runtime: Any) -> CompositeBackend:
            """Create a per-runtime composite backend with skill routes attached."""

            default_runtime_backend = default_backend(runtime)
            return CompositeBackend(default=default_runtime_backend, routes=routes)

        return backend_for_runtime

    resolved_default_backend = default_backend if default_backend is not None else StateBackend()
    return CompositeBackend(default=resolved_default_backend, routes=routes)


def match_skill_sources(
    requested_skills: Sequence[str],
    skill_sources: Sequence[SkillSourceSpec],
) -> list[str]:
    """Resolve requested skill names against configured DeepAgents skill sources."""

    source_index = _skill_source_index(skill_sources)
    selected: list[str] = []
    missing: list[str] = []
    for requested in requested_skills:
        source = source_index.get(requested)
        if source is None:
            missing.append(requested)
            continue
        selected.append(source.path)
    if missing:
        available = ", ".join(sorted(source_index))
        raise ValueError(
            "agent.subagents.definitions.skills references unavailable skill sources: "
            + ", ".join(missing)
            + (f". Available skill source names: {available}" if available else "")
        )
    return selected


def _skill_source_index(skill_sources: Sequence[SkillSourceSpec]) -> dict[str, SkillSourceSpec]:
    """Index skill sources by route path, label, and original filesystem path."""

    indexed: dict[str, SkillSourceSpec] = {}
    for source in skill_sources:
        indexed.setdefault(source.path, source)
        indexed.setdefault(source.label, source)
        indexed.setdefault(source.filesystem_path.as_posix(), source)
        indexed.setdefault(str(source.filesystem_path), source)
    return indexed


def _unique_skill_source_name(skill_path: Path, used_names: set[str]) -> str:
    """Derive a stable, unique DeepAgents source name from one filesystem path."""

    base_name = _normalize_skill_source_name(skill_path.name or "skill")
    candidate = base_name
    suffix = 2
    while candidate in used_names:
        candidate = f"{base_name}-{suffix}"
        suffix += 1
    return candidate


def _normalize_skill_source_name(raw_name: str) -> str:
    """Normalize a skill source label into a safe lowercase route component."""

    cleaned = re.sub(r"[^A-Za-z0-9_.@-]+", "-", raw_name.strip().lower())
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip("-._")
    return cleaned or "skill"

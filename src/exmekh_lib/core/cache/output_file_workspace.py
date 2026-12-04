"""Resolve and authorize output files through the public node-scoped cache API."""

import logging
from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

from exmekh_lib.config.cache_text import CACHE_TEXT
from exmekh_lib.config.tool_output import TOOL_OUTPUT_TEXT, ToolOutputSettings
from exmekh_lib.core.cache.node_cache import NodeCache
from exmekh_lib.core.cache.output_archive import OutputArchive
from exmekh_lib.core.cache.output_file_store import (
    OutputFileSession,
    OutputFilesUnavailableError,
)
from exmekh_lib.core.models.external_tool_output import ExternalToolOutput

logger = logging.getLogger(__name__)


class OutputFileWorkspace:
    def __init__(
        self,
        cache_provider: Callable[[], NodeCache],
        work_root: Path,
        settings: ToolOutputSettings | None = None,
    ) -> None:
        self._cache_provider = cache_provider
        self._work_root = work_root.resolve()
        self._archive: OutputArchive | None = None
        self.settings = settings or ToolOutputSettings.from_environment()
        self.root = self._work_root / self.settings.directory
        if self.root.resolve() != self.root:
            raise ValueError(
                CACHE_TEXT.output_root_must_not_redirect_to_another_location
            )
        OutputFileSession.clean_abandoned(self.root)

    def write(self, key: str, parts: tuple[str, ...]) -> tuple[str, ...]:
        paths = self._cache_provider().write_output_files(self.root, key, parts)
        return tuple(path.relative_to(self._work_root).as_posix() for path in paths)

    def set_archive(self, namespace: str) -> None:
        self._archive = OutputArchive(self.root, namespace)

    def archive_parts(self, parts: tuple[str, ...]) -> str | None:
        if self._archive is None:
            return None
        try:
            return self._archive.save(parts)
        except (OSError, ValueError):
            logger.warning(TOOL_OUTPUT_TEXT.archive_failed_log, exc_info=True)
            return None

    def restore(self, reference: ExternalToolOutput) -> ExternalToolOutput:
        """Keep readable paths or re-export their snapshot into this file session."""
        if self.has_files(reference):
            return reference.with_availability(True)
        key = reference.archive_id
        if self._archive is not None and key is not None:
            try:
                parts = self._archive.read(key)
                if len(parts) != len(reference.files):
                    raise ValueError(TOOL_OUTPUT_TEXT.invalid_archive)
                try:
                    paths = self.write(key, parts)
                except OutputFilesUnavailableError:
                    paths = self.write(f"{key}-{uuid4().hex}", parts)
                return reference.with_paths(paths)
            except FileNotFoundError:
                pass
            except (OSError, ValueError):
                logger.warning(TOOL_OUTPUT_TEXT.archive_failed_log, exc_info=True)
        return reference.with_availability(False)

    def has_files(self, reference: ExternalToolOutput) -> bool:
        cache = self._cache_provider()
        return all(
            cache.owns_output_file(self.root, self._work_root / item.path)
            for item in reference.files
        )

    def read_text(self, reference: ExternalToolOutput) -> str:
        """Read registered, unchanged output parts in their original order."""
        if not reference.files_available:
            raise ValueError(TOOL_OUTPUT_TEXT.access_denied)
        cache = self._cache_provider()
        return "".join(
            cache.read_output_file(self.root, self._work_root / item.path)
            for item in reference.files
        )

    def read_limit(self, path: Path, default: int) -> int:
        if not path.is_relative_to(self.root):
            return default
        return self._cache_provider().output_file_read_limit(self.root, path, default)

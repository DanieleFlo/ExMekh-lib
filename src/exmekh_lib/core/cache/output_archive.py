"""Persist and verify snapshots independently of their runtime file paths."""

import json
import re
from hashlib import sha256
from pathlib import Path

from exmekh_lib.config.tool_output import TOOL_OUTPUT_TEXT
from exmekh_lib.core.cache.paths import cache_component
from exmekh_lib.utils.file import write_json_atomically


class OutputArchive:
    def __init__(self, root: Path, namespace: str) -> None:
        self._directory = root / "archives" / cache_component(namespace)

    def save(self, parts: tuple[str, ...]) -> str:
        key = self._snapshot_id(parts)
        path = self._path(key)
        try:
            self._read_parts(path, key)
        except (FileNotFoundError, ValueError):
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            write_json_atomically(path, parts)
        return key

    def read(self, key: str) -> tuple[str, ...]:
        return self._read_parts(self._path(key), key)

    @classmethod
    def _read_parts(cls, path: Path, key: str) -> tuple[str, ...]:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list) or not all(
            isinstance(part, str) for part in payload
        ):
            raise ValueError(TOOL_OUTPUT_TEXT.invalid_archive)
        parts = tuple(payload)
        if cls._snapshot_id(parts) != key:
            raise ValueError(TOOL_OUTPUT_TEXT.invalid_archive)
        return parts

    def _path(self, key: str) -> Path:
        if re.fullmatch(r"[0-9a-f]{64}", key) is None:
            raise ValueError(TOOL_OUTPUT_TEXT.access_denied)
        path = self._directory / f"{key}.json"
        if path.resolve() != path:
            raise ValueError(TOOL_OUTPUT_TEXT.access_denied)
        return path

    @staticmethod
    def _snapshot_id(parts: tuple[str, ...]) -> str:
        return sha256(json.dumps(parts, ensure_ascii=True).encode("ascii")).hexdigest()

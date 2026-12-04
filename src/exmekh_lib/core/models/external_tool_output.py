"""Structured references to temporary text, without keeping the original output."""

from dataclasses import dataclass, replace
from typing import Any, Self
from xml.etree import ElementTree as ET

from exmekh_lib.config.model_text import MODEL_TEXT
from exmekh_lib.config.tool_output import TOOL_OUTPUT_TEXT
from exmekh_lib.utils.xml import read_text_element, stringify_tool_result


@dataclass(frozen=True, slots=True)
class OutputTextFile:
    path: str
    token_count: int
    line_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.path, str) or not self.path:
            raise ValueError(MODEL_TEXT.output_file_path_must_be_non_empty)
        for value in (self.token_count, self.line_count):
            if type(value) is not int or value < 0:
                raise ValueError(
                    MODEL_TEXT.output_file_counts_must_be_non_negative_integers
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "token_count": self.token_count,
            "line_count": self.line_count,
        }


@dataclass(frozen=True, slots=True)
class ExternalToolOutput:
    token_count: int
    line_count: int
    limit: int
    files: tuple[OutputTextFile, ...]
    archive_id: str | None = None
    files_available: bool = True

    def __post_init__(self) -> None:
        if type(self.limit) is not int or self.limit < 1:
            raise ValueError(MODEL_TEXT.output_limit_must_be_positive)
        for value in (self.token_count, self.line_count):
            if type(value) is not int or value < 0:
                raise ValueError(MODEL_TEXT.output_counts_must_be_non_negative_integers)
        if (
            not isinstance(self.files, tuple)
            or not self.files
            or not all(isinstance(item, OutputTextFile) for item in self.files)
        ):
            raise ValueError(MODEL_TEXT.external_output_must_contain_output_text_files)
        if self.archive_id is not None and (
            not isinstance(self.archive_id, str) or not self.archive_id.strip()
        ):
            raise ValueError(MODEL_TEXT.invalid_output_archive_id)
        if type(self.files_available) is not bool:
            raise ValueError(MODEL_TEXT.invalid_output_files_availability)

    def with_paths(self, paths: tuple[str, ...]) -> Self:
        """Publish the same file parts from a new runtime session."""
        files = tuple(
            replace(item, path=path)
            for item, path in zip(self.files, paths, strict=True)
        )
        return replace(self, files=files, files_available=True)

    def with_availability(self, available: bool) -> Self:
        return (
            self
            if available == self.files_available
            else replace(self, files_available=available)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "message": (
                TOOL_OUTPUT_TEXT.exported.format(limit=self.limit)
                if self.files_available
                else TOOL_OUTPUT_TEXT.archived_files_missing
            ),
            "token_count": self.token_count,
            "line_count": self.line_count,
            "limit": self.limit,
            "files": [item.to_dict() for item in self.files],
            **({"archive_id": self.archive_id} if self.archive_id is not None else {}),
            **({"files_available": False} if not self.files_available else {}),
        }

    def render(self) -> str:
        return stringify_tool_result(self.to_dict())

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Self:
        return cls(
            token_count=value["token_count"],
            line_count=value["line_count"],
            limit=value["limit"],
            files=tuple(OutputTextFile(**item) for item in value["files"]),
            archive_id=value.get("archive_id"),
            files_available=value.get("files_available", True),
        )

    @classmethod
    def parse_manifest(cls, body: str) -> Self | None:
        """Restore the SDK's own manifest, including legacy references."""
        if "<files" not in body:
            return None
        try:
            root = ET.fromstring(body)

            def field(element: ET.Element, name: str) -> str:
                value = element.find(name)
                return "" if value is None else read_text_element(value)

            limit = field(root, "limit")
            message = field(root, "message")
            availability = field(root, "files_available")
            if root.tag != "tool-result" or message not in (
                TOOL_OUTPUT_TEXT.exported.format(limit=limit),
                TOOL_OUTPUT_TEXT.archived_files_missing,
            ):
                return None
            if availability not in ("", "true", "false"):
                return None
            return cls(
                token_count=int(field(root, "token_count")),
                line_count=int(field(root, "line_count")),
                limit=int(limit),
                files=tuple(
                    OutputTextFile(
                        field(item, "path"),
                        int(field(item, "token_count")),
                        int(field(item, "line_count")),
                    )
                    for item in root.findall("files/item")
                ),
                archive_id=field(root, "archive_id") or None,
                files_available=availability != "false",
            )
        except (ET.ParseError, ValueError):
            return None

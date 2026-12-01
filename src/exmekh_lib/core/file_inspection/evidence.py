"""Private proof of the exact bytes and report produced by an inspection."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from exmekh_lib.utils.xml import stringify_tool_result

from .lines import format_numbered_lines, selected_line_text
from .workspace import FileSnapshot


def hash_content(content: bytes) -> bytes:
    """Load the fast hash dependency at execution, like the inspection parsers."""
    from xxhash import xxh3_128_digest

    return xxh3_128_digest(content)


@dataclass(frozen=True, slots=True)
class InspectionEvidence:
    path: Path
    digest: bytes
    report_content: str
    readable: bool
    successful: bool
    source: str = "inspect"
    format: str = ""

    def matches(self, path: Path, digest: bytes) -> bool:
        return self.successful and self.path == path and self.digest == digest


class InspectionReport(dict[str, object]):
    """A normal structured report; proof is never serialized to the model/cache."""

    def __init__(self, report: dict[str, object], snapshot: FileSnapshot) -> None:
        super().__init__(report)
        assert snapshot.content is not None
        self._evidence = InspectionEvidence(
            snapshot.path,
            hash_content(snapshot.content),
            stringify_tool_result(report),
            report.get("family") == "text",
            report.get("analysis_status") in {"complete", "unsupported"},
            format=str(report.get("format", "")),
        )

    @property
    def evidence(self) -> InspectionEvidence:
        return self._evidence


class ReadReport(InspectionReport):
    """Successful text reading, with proof of the snapshot actually delivered."""

    def __init__(
        self,
        report: dict[str, object],
        snapshot: FileSnapshot,
        *,
        selected_text: str | None = None,
    ) -> None:
        super().__init__(report, snapshot)
        self._selected_text = selected_text
        self._evidence = replace(
            self._evidence, source="read", readable=True, successful=True
        )

    @staticmethod
    def text_payload(
        path: str,
        encoding: str,
        lines: Sequence[str],
        start_index: int,
        end_index: int,
        total_lines: int,
    ) -> dict[str, object]:
        """Build the exact structured payload serialized by read-file for a line range."""
        return {
            "ok": True,
            "path": path,
            "encoding": encoding,
            "start_index": start_index,
            "end_index": end_index,
            "total_lines": total_lines,
            "content": format_numbered_lines(lines, start_index) if lines else "",
        }

    @classmethod
    def for_lines(
        cls,
        snapshot: FileSnapshot,
        encoding: str,
        lines: Sequence[str],
        start_index: int,
        end_index: int,
        total_lines: int,
    ) -> "ReadReport":
        """Construct a text read report together with its unlabelled selected text."""
        return cls(
            cls.text_payload(
                snapshot.relative_path,
                encoding,
                lines,
                start_index,
                end_index,
                total_lines,
            ),
            snapshot,
            selected_text=selected_line_text(lines) if lines else "",
        )

    def selected_text(self) -> str | None:
        """Text delivered by the read, without presentation metadata or line labels."""
        return self._selected_text

    def output_budget_text(self) -> str | None:
        """Use raw line text only for single-line reads so exact exported chunks stay readable."""
        return self._selected_text if self._is_single_line() else None

    def _is_single_line(self) -> bool:
        start = self.get("start_index")
        end = self.get("end_index")
        return type(start) is int and type(end) is int and start == end

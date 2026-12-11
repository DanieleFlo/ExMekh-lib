"""Private proof of the exact bytes and report produced by an inspection."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from exmekh_lib.utils.xml import stringify_tool_result

from .lines import format_numbered_lines, selected_line_text
from .models import Analysis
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

    @classmethod
    def capture(
        cls,
        report: dict[str, object],
        snapshot: FileSnapshot,
        *,
        readable: bool,
        successful: bool,
        source: str,
        format_name: str = "",
    ) -> Self | None:
        if snapshot.content is None:
            return None
        return cls(
            snapshot.path,
            hash_content(snapshot.content),
            stringify_tool_result(report),
            readable=readable,
            successful=successful,
            source=source,
            format=format_name,
        )


class FileReport(dict[str, object]):
    """Keep proof tied to the report without serializing it in the payload."""

    def __init__(
        self, report: dict[str, object], evidence: InspectionEvidence | None
    ) -> None:
        super().__init__(report)
        self._evidence = evidence

    @property
    def evidence(self) -> InspectionEvidence | None:
        return self._evidence

    def delivered_evidence(self, reply: str) -> InspectionEvidence | None:
        """Require the original, unmodified report in the delivered message."""
        evidence = self._evidence
        if (
            evidence is not None
            and evidence.successful
            and stringify_tool_result(self) == evidence.report_content
            and reply.endswith(evidence.report_content)
        ):
            return evidence
        return None


class InspectionReport(FileReport):
    """Carry a bounded analysis, including metadata-only results."""

    def __init__(
        self, report: dict[str, object], snapshot: FileSnapshot, analysis: Analysis
    ) -> None:
        readable = analysis.lines is not None
        evidence = InspectionEvidence.capture(
            report,
            snapshot,
            readable=readable,
            successful=readable or analysis.status in {"complete", "unsupported"},
            source="inspect",
            format_name=analysis.format,
        )
        super().__init__(report, evidence)


class ReadReport(FileReport):
    """Successful text reading, with proof of the snapshot actually delivered."""

    def __init__(
        self,
        report: dict[str, object],
        snapshot: FileSnapshot,
        *,
        selected_text: str | None = None,
    ) -> None:
        evidence = InspectionEvidence.capture(
            report, snapshot, source="read", readable=True, successful=True
        )
        assert evidence is not None
        super().__init__(report, evidence)
        self._selected_text = selected_text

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

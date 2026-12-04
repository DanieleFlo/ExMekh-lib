from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Any, Literal
from uuid import uuid4

from exmekh_lib.config.runtime import RUNTIME
from exmekh_lib.config.runtime_text import RUNTIME_TEXT
from exmekh_lib.config.tool_errors import ERROR_HINTS
from exmekh_lib.core.models.client import Client
from exmekh_lib.core.models.external_tool_output import ExternalToolOutput
from exmekh_lib.core.models.tool import PreformattedToolResult
from exmekh_lib.core.models.tool_output_reference import ToolOutputReference
from exmekh_lib.core.models.tool_result import ToolResult
from exmekh_lib.core.models.xml_header import XmlHeader
from exmekh_lib.core.tool_calls.execution_manager import ExecutionSnapshot
from exmekh_lib.utils.json import serialize_json, to_json_value
from exmekh_lib.utils.xml import stringify_tool_result

logger = logging.getLogger(__name__)


class ToolOutputFormatter:
    """Render tool outputs and skill returns without changing execution state."""

    def __init__(
        self,
        client: Client,
        *,
        read_files: Callable[[ExternalToolOutput], str] | None = None,
    ) -> None:
        self._client = client
        self._read_files = read_files

    def generate_output_id(self) -> str:
        try:
            output_id = self._client.generate_id()
            if not isinstance(output_id, str) or not output_id.strip():
                raise ValueError(RUNTIME_TEXT.provider_generated_an_invalid_output_id)
            return output_id.strip()
        except Exception as error:
            logger.warning(RUNTIME_TEXT.output_id_unavailable_using_a_uuid, error)
            return uuid4().hex

    def preview(self, body: str | None) -> str | None:
        """Keep the content at both ends of a result without carrying its metadata."""
        if body is None or not body.strip():
            return None
        edge = RUNTIME.skill_output_preview_edge_tokens
        try:
            tokenizer = self._client.get_tokenizer()
            if tokenizer.count_tokens(body) <= 2 * edge:
                return body
            start = tokenizer.truncate_text(body, edge)
            end = tokenizer.truncate_text(body, 0, end_tokens=edge)
        except Exception as error:
            logger.warning(RUNTIME_TEXT.cannot_preview_skill_output, error)
            return None
        return f"{start}{RUNTIME.preview_truncation_suffix}{end}"

    def preview_result(
        self, value: object, rendered: str, reference: ExternalToolOutput | None
    ) -> str | None:
        try:
            if reference is not None:
                return (
                    self.preview(self._read_files(reference))
                    if self._read_files is not None and reference.files_available
                    else None
                )
            if not isinstance(value, str):
                # Most of the XML edges would otherwise contain container tags.
                return self.preview(serialize_json(to_json_value(value)))
            body = XmlHeader.body_from_content(rendered)
            return self.preview(rendered if body is None else body)
        except Exception as error:
            logger.warning(RUNTIME_TEXT.cannot_preview_skill_output, error)
            return None

    def format_tool_result(
        self,
        name: str,
        result: Any,
        *,
        execution: ExecutionSnapshot | None = None,
        elapsed_seconds: float | None = None,
        annotation_provider: Callable[[], str | None] | None = None,
        failed: bool = False,
    ) -> tuple[str, str | None]:
        if (
            isinstance(result, PreformattedToolResult)
            and execution is None
            and not failed
        ):
            content = XmlHeader.refresh_metadata_in_content(
                result.content,
                fields_provider=lambda: {
                    "thinking": self._thinking_annotation(None, annotation_provider)
                },
            )
            return content, None
        content = stringify_tool_result(ToolResult(result).value())
        header = (
            self._new_header("Tool", name)
            if execution is None
            else self._execution_header(
                execution.output_id or self.generate_output_id(), execution
            )
        )
        if execution is None:
            header.add_field("elapsed-seconds", elapsed_seconds)
        header.add_field(
            "response-type",
            ("failed" if failed else "final")
            if execution is None
            else execution.response_type,
        )
        return self._format_output(header, content, None, annotation_provider)

    @classmethod
    def format_execution_output(
        cls,
        output_id: str,
        execution: ExecutionSnapshot,
        partial: tuple[str, int] | None,
        *,
        partial_error: str | None = None,
    ) -> str:
        """Render a read with the same execution metadata as its immediate reply."""
        header = cls._execution_header(output_id, execution)
        if partial_error is not None:
            header.add_field("partial-output-error", partial_error)
            header.add_field(
                "partial-output-hint", ERROR_HINTS["partial_output_failed"]
            )
        if partial is None:
            content = execution.output_content()
            response_type = execution.response_type
        else:
            content, next_cursor = partial
            header.add_field("next-cursor", next_cursor)
            response_type = "partial" if content else "running"
            if execution.is_finished:
                response_type = execution.response_type
                final = execution.output_content()
                content = f"{content}\n{final}" if content else final
        header.add_field("response-type", response_type)
        return header.prepend_to(content)

    @staticmethod
    def _execution_header(output_id: str, execution: ExecutionSnapshot) -> XmlHeader:
        header = XmlHeader(
            source="Tool",
            name=execution.name,
            id=output_id,
            args=execution.tool_call().get_arguments(),
        )
        for name, value in execution.status_info().items():
            if name != "output_id":
                header.add_field(name.replace("_", "-"), value)
        return header

    def format_skill_return(
        self,
        name: str,
        content: str,
        *,
        thinking: str | None = None,
        elapsed_seconds: float | None = None,
        annotation_provider: Callable[[], str | None] | None = None,
        background_tools: Sequence[ExecutionSnapshot] = (),
        used_tools: Sequence[ToolOutputReference] = (),
    ) -> tuple[str, str]:
        header = self._new_header("DeepSkill", name)
        header.add_field("elapsed-seconds", elapsed_seconds)
        header.add_field("response-type", "final")
        header.add_field(
            "used-tools", [reference.to_dict() for reference in used_tools]
        )
        if background_tools:
            header.add_field(
                "background-tools",
                [
                    {
                        "name": snapshot.name,
                        "tool-call-id": snapshot.call_id,
                        "output-id": snapshot.output_id,
                        "skill-path": snapshot.skill_path,
                        "status": snapshot.status,
                    }
                    for snapshot in background_tools
                ],
            )
        return self._format_output(header, content, thinking, annotation_provider)

    def _new_header(self, source: Literal["Tool", "DeepSkill"], name: str) -> XmlHeader:
        return XmlHeader(
            source=source,
            name=name,
            id=self.generate_output_id(),
        )

    def _format_output(
        self,
        header: XmlHeader,
        content: str,
        thinking: str | None,
        annotation_provider: Callable[[], str | None] | None,
    ) -> tuple[str, str]:
        annotation = self._thinking_annotation(thinking, annotation_provider)
        if annotation:
            header.add_field("thinking", annotation)
        return header.prepend_to(content), header.id

    def _thinking_annotation(
        self,
        thinking: str | None,
        annotation_provider: Callable[[], str | None] | None,
    ) -> str | None:
        try:
            if annotation_provider is not None:
                annotation = annotation_provider()
            elif thinking and thinking.strip():
                annotation = self._client.get_tokenizer().truncate_text(thinking, 100)
            else:
                return None
            return annotation if annotation and annotation.strip() else None
        except Exception as error:
            logger.warning(RUNTIME_TEXT.thinking_annotation_unavailable, error)
            return None

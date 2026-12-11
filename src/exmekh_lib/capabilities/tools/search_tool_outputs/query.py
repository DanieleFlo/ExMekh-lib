"""Validated filters and pagination for a node's output search."""

import json
from dataclasses import dataclass, field

from exmekh_lib.config.runtime import RUNTIME
from exmekh_lib.core.agents.deep_skill.paths import SkillPathFilter, split_skill_path
from exmekh_lib.core.cache.tool_call_record import ToolCallRecord
from exmekh_lib.utils.tool_errors import ToolInputError, ToolTypeError


@dataclass(frozen=True, slots=True)
class ToolOutputQuery:
    query: str = ""
    tool_name: str | None = None
    skill_path: str | None = None
    offset: int = 0
    limit: int = RUNTIME.memory_default_page_limit
    _terms: tuple[str, ...] = field(init=False, repr=False)
    _scope: SkillPathFilter = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.query, str):
            raise ToolTypeError(
                RUNTIME.output_query_required, code="invalid_output_filter"
            )
        object.__setattr__(self, "_terms", tuple(self.query.casefold().split()))
        if self.tool_name is not None and not isinstance(self.tool_name, str):
            raise ToolInputError(
                RUNTIME.output_tool_name_required, code="invalid_output_filter"
            )
        if self.skill_path is not None and not isinstance(self.skill_path, str):
            raise ToolInputError(
                RUNTIME.output_skill_path_required, code="invalid_output_filter"
            )
        tool = self._normalize_filter(self.tool_name)
        object.__setattr__(self, "tool_name", tool)
        scope = SkillPathFilter.parse(self.skill_path)
        object.__setattr__(self, "skill_path", scope.text)
        object.__setattr__(self, "_scope", scope)
        if type(self.offset) is not int or self.offset < 0:
            raise ToolInputError(
                RUNTIME.output_offset_required, code="invalid_output_filter"
            )
        if (
            type(self.limit) is not int
            or not 1 <= self.limit <= RUNTIME.memory_max_page_limit
        ):
            raise ToolInputError(
                RUNTIME.output_limit_required.format(
                    limit=RUNTIME.memory_max_page_limit
                ),
                code="invalid_output_filter",
            )

    @staticmethod
    def _normalize_filter(value: str | None) -> str | None:
        value = value.strip() if value is not None else ""
        return value if value and value.casefold() != "null" else None

    def matches_scope(self, record: ToolCallRecord) -> bool:
        return (self.tool_name is None or record.name == self.tool_name) and (
            self._scope.matches(split_skill_path(record.skill_path))
        )

    def missing_terms(self, record: ToolCallRecord) -> tuple[str, ...]:
        """Return query terms that need to be checked against exported text."""
        if not self._terms:
            return ()
        metadata = json.dumps(record.to_dict(), ensure_ascii=False).casefold()
        return tuple(term for term in self._terms if term not in metadata)

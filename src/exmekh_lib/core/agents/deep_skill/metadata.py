from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, cast

from exmekh_lib.config.agent_text import AGENT_TEXT
from exmekh_lib.config.capabilities import CAPABILITY_FORMAT
from exmekh_lib.core.agents.capability.metadata import (
    CapabilityMetadata,
    CapabilityMetadataParser,
    MetadataFieldSpec,
)


@dataclass(frozen=True, slots=True)
class DeepSkillMetadata(CapabilityMetadata):
    inherits_parent_tools: bool | tuple[str, ...]

    def get_inherits_parent_tools(self) -> bool:
        return bool(self.inherits_parent_tools)


def select_inherited_tools(
    parent_tools: Iterable[str], rule: bool | tuple[str, ...]
) -> tuple[str, ...]:
    if rule is True:
        return tuple(parent_tools)
    if rule is False:
        return ()
    return tuple(name for name in parent_tools if name in rule)


class DeepSkillMetadataParser(CapabilityMetadataParser):
    INHERITS_PARENT_TOOLS_FIELD = MetadataFieldSpec(
        CAPABILITY_FORMAT.inherits_parent_tools_field
    )

    @property
    def field_specs(self) -> tuple[MetadataFieldSpec, ...]:
        return (
            *super().field_specs,
            self.INHERITS_PARENT_TOOLS_FIELD,
        )

    def parse(self, data: dict[str, Any]) -> DeepSkillMetadata:
        return cast(DeepSkillMetadata, super().parse(data))

    def _build_metadata(self, data: dict[str, Any]) -> DeepSkillMetadata:
        common = super()._build_metadata(data)
        return DeepSkillMetadata(
            description=common.get_description(),
            sub_skills=common.get_sub_skill_names(),
            sub_tools=common.get_sub_tool_names(),
            optional_sub_tools=common.get_optional_sub_tool_names(),
            optional_sub_skills=common.get_optional_sub_skill_names(),
            inherits_parent_tools=self.parse_parent_tools(data),
        )

    def parse_parent_tools(self, data: dict[str, Any]) -> bool | tuple[str, ...]:
        field = self.INHERITS_PARENT_TOOLS_FIELD
        value = data.get(field.key, False)
        if isinstance(value, bool):
            return value
        if isinstance(value, list):
            return self._normalize_string_collection(field, value)
        raise TypeError(
            AGENT_TEXT.metadata_field_must_be_a_boolean_or_a_list.format(
                field_key=field.key
            )
        )

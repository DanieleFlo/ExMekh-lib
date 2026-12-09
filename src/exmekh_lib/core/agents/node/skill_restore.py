"""Reconstruct skill executions from saved conversation data before publishing them."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from exmekh_lib.config.runtime_text import RUNTIME_TEXT
from exmekh_lib.core.agents.capabilities.data import CapabilitiesData
from exmekh_lib.core.agents.deep_skill.execution import DeepSkillExecution
from exmekh_lib.core.agents.hds.hds import HDS
from exmekh_lib.core.models.assistant_message import AssistantMessage, ToolCall
from exmekh_lib.core.models.tool_message import ToolMessage
from exmekh_lib.core.models.tool_output_reference import ToolOutputReference
from exmekh_lib.interfaces.message import Message

from .types import RestoredSkillExecution, RestoredSkillFrame


@dataclass(frozen=True, slots=True)
class SkillRestorePlan:
    completed: tuple[DeepSkillExecution, ...]
    active: tuple[DeepSkillExecution, ...]

    @classmethod
    def build(
        cls,
        messages: Sequence[Message[object]],
        *,
        active_skills: Sequence[RestoredSkillFrame],
        completed_skills: Sequence[RestoredSkillExecution],
        capabilities: CapabilitiesData,
        hds: HDS,
    ) -> SkillRestorePlan:
        completed = tuple(_completed(item, capabilities) for item in completed_skills)
        active: list[DeepSkillExecution] = []
        previous_index = -1
        allowed_skills = hds.get_sub_skill_names()
        for frame in active_skills:
            if not isinstance(frame, RestoredSkillFrame):
                raise TypeError(
                    RUNTIME_TEXT.active_skills_must_contain_only_restored_skill_frames
                )
            execution = _active(frame, messages, previous_index, capabilities)
            if execution.name not in allowed_skills:
                scope = "/" + "/".join(skill.name for skill in active)
                raise ValueError(
                    RUNTIME_TEXT.restored_skill_not_allowed_in_scope.format(
                        name=execution.name, scope=scope
                    )
                )
            active.append(execution)
            previous_index = frame.start_index
            allowed_skills = execution.skill.get_sub_skill_names()
        return cls(completed, tuple(active))


def _is_index(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _completed(
    item: RestoredSkillExecution, capabilities: CapabilitiesData
) -> DeepSkillExecution:
    if not isinstance(item, RestoredSkillExecution):
        raise TypeError(
            RUNTIME_TEXT.completed_skills_must_contain_only_restored_skill_executions
        )
    if not isinstance(item.output, str):
        raise TypeError(RUNTIME_TEXT.restored_skill_output_must_be_a_string)
    if (
        not _is_index(item.start_index)
        or not _is_index(item.end_index)
        or not 0 <= item.start_index <= item.end_index
    ):
        raise ValueError(
            RUNTIME_TEXT.restored_skill_bounds_must_be_non_negative_integers
        )
    if not all(isinstance(message, Message) for message in item.history):
        raise TypeError(RUNTIME_TEXT.restored_skill_history_must_contain_only_messages)
    return DeepSkillExecution.from_completed(
        capabilities.get_deep_skill(item.name),
        item.opening_tool_call_id,
        output=item.output,
        start_index=item.start_index,
        end_index=item.end_index,
        history=item.history,
        children=tuple(_completed(child, capabilities) for child in item.children),
    )


def _active(
    frame: RestoredSkillFrame,
    messages: Sequence[Message[object]],
    previous_index: int,
    capabilities: CapabilitiesData,
) -> DeepSkillExecution:
    index = frame.start_index
    if not _is_index(index):
        raise TypeError(RUNTIME_TEXT.restored_skill_start_index_must_be_an_integer)
    if not 0 <= index < len(messages):
        raise IndexError(
            RUNTIME_TEXT.restored_skill_start_index_out_of_range.format(
                name=frame.name, start_index=index
            )
        )
    if index <= previous_index:
        raise ValueError(
            RUNTIME_TEXT.restored_skill_start_indices_must_be_strictly_increasing
        )
    skill = capabilities.get_deep_skill(frame.name)
    opening, preceding_replies = _opening_batch(frame, messages)
    execution = DeepSkillExecution.open(
        skill,
        frame.opening_tool_call_id,
        index + 1,  # The client prepends the system message.
        opening_arguments=opening.get_arguments(),
        preceding_tool_responses=preceding_replies,
        has_caller_checkpoint=False,
    )
    for child in frame.children:
        execution.add_child(_completed(child, capabilities))
    for reference in frame.used_tools:
        if not isinstance(reference, ToolOutputReference):
            raise TypeError(
                RUNTIME_TEXT.restored_skill_used_tools_must_contain_only_references
            )
        execution.record_tool_output(reference)
    return execution


def _opening_batch(
    frame: RestoredSkillFrame, messages: Sequence[Message[object]]
) -> tuple[ToolCall, tuple[ToolMessage, ...]]:
    assistant = messages[frame.start_index]
    if not isinstance(assistant, AssistantMessage):
        raise ValueError(
            RUNTIME_TEXT.restored_skill_opening_message_must_be_assistant.format(
                name=frame.name, start_index=frame.start_index
            )
        )
    earlier_ids: set[str] = set()
    for call in assistant.get_tool_calls() or ():
        if (
            call.get_id() == frame.opening_tool_call_id
            and call.get_name() == frame.name
        ):
            break
        earlier_ids.add(call.get_id())
    else:
        raise ValueError(
            RUNTIME_TEXT.restored_skill_opening_call_not_found.format(
                name=frame.name,
                call_id=frame.opening_tool_call_id,
                start_index=frame.start_index,
            )
        )
    earlier_replies = []
    for message in messages[frame.start_index + 1 :]:
        if not isinstance(message, ToolMessage):
            break
        if message.get_tool_call_id() == frame.opening_tool_call_id:
            return call, tuple(earlier_replies)
        if message.get_tool_call_id() in earlier_ids:
            earlier_replies.append(message)
    raise ValueError(
        RUNTIME_TEXT.restored_skill_opening_reply_missing.format(name=frame.name)
    )

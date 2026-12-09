import os
from xml.etree import ElementTree as ET

import pytest

from exmekh_lib.config.runtime import RUNTIME
from exmekh_lib.core.agents.node import RestoredSkillExecution, RestoredSkillFrame
from exmekh_lib.core.cache.tool_call_record import ToolCallRecord
from exmekh_lib.core.models.assistant_message import AssistantMessage
from exmekh_lib.core.models.reasoning_effort import ReasoningEffortLMH
from exmekh_lib.core.models.tool_message import ToolMessage
from exmekh_lib.core.models.tool_output_reference import ToolOutputReference
from exmekh_lib.core.models.user_message import UserMessage
from exmekh_lib.core.tool_calls.execution_history import ExecutionHistory
from exmekh_lib.providers.local import LocalProvider
from tests.core.agents.node.steering_support import call, tool_reply
from tests.core.agents.node.test_node import SequenceProvider
from tests.core.agents.node.test_steering_history import assert_complete_tool_batches
from tests.event_handler import as_agent_handler
from tests.live.model_support import CacheTestTokenizer


def _header_of(content: str) -> ET.Element:
    header, separator, _ = content.partition("</header>")
    assert separator, "Expected XML header in tool/skill output"
    return ET.fromstring(header + separator)


def test_restore_active_skill_preserves_preceding_batch_items_and_steering(make_agent):
    events = []
    provider = SequenceProvider(
        [
            tool_reply(call("mock-sub-tool", {"text": "after-edit"}, "sub-2")),
            tool_reply(
                call(
                    "exit_agent",
                    {"text": "Combined {{out-pre}}", "items": ["out-pre"]},
                    "exit-1",
                )
            ),
            AssistantMessage("Final answer after resume"),
        ]
    )
    agent = make_agent(provider, on_stream=as_agent_handler(events.append))

    completed_opening = AssistantMessage(
        None, tool_calls=[call("mock-skill", call_id="done-skill-1")]
    )
    completed_output = (
        "<header><type>DeepSkill</type><name>mock-skill</name>"
        "<id>out-done</id></header>\nEarlier completed skill"
    )
    messages = [
        UserMessage("Initial task"),
        completed_opening,
        ToolMessage(completed_output, "done-skill-1", "mock-skill"),
        AssistantMessage(
            None,
            tool_calls=[
                call("mock-tool", {"text": "before-skill"}, "root-tool-1"),
                call("mock-skill", call_id="open-skill-1"),
            ],
        ),
        ToolMessage(
            "<header><type>Tool</type><name>mock-tool</name>"
            "<id>out-root</id></header>\nroot-before",
            "root-tool-1",
            "mock-tool",
        ),
        ToolMessage("Mock skill instructions", "open-skill-1", "mock-skill"),
        AssistantMessage(
            None,
            tool_calls=[call("mock-sub-tool", {"text": "before-edit"}, "sub-1")],
        ),
        ToolMessage(
            "<header><type>Tool</type><name>mock-sub-tool</name>"
            "<id>out-pre</id></header>\npre-rewind-result",
            "sub-1",
            "mock-sub-tool",
        ),
    ]

    def restore_state(history, cache):
        entry_done = history.record("mock-skill", "done-skill-1")
        cache.store(
            ToolCallRecord(
                name="mock-skill",
                id="out-done",
                tool_call_id="done-skill-1",
                args={},
                result={"text": "Earlier completed skill"},
                skill_path="/",
                source="DeepSkill",
            )
        )
        entry_done.attach_output("out-done", cache.session_dir)
        history.record("mock-tool", "root-tool-1")
        history.record("mock-skill", "open-skill-1")
        entry_pre = history.record("mock-sub-tool", "sub-1")
        cache.store(
            ToolCallRecord(
                name="mock-sub-tool",
                id="out-pre",
                tool_call_id="sub-1",
                args={"text": "before-edit"},
                result={"echo": "pre-rewind-result"},
                skill_path="/mock-skill",
                source="Tool",
            )
        )
        entry_pre.attach_output("out-pre", cache.session_dir)

    agent.root_node.restore_history(
        messages,
        restore_state,
        active_skills=(
            RestoredSkillFrame(
                name="mock-skill",
                opening_tool_call_id="open-skill-1",
                start_index=3,
                used_tools=(ToolOutputReference("mock-sub-tool", "out-pre"),),
            ),
        ),
        completed_skills=(
            RestoredSkillExecution(
                name="mock-skill",
                opening_tool_call_id="done-skill-1",
                output=completed_output,
                history=(
                    completed_opening,
                    ToolMessage("done instructions", "done-skill-1", "mock-skill"),
                ),
            ),
        ),
    )
    assert agent.root_node.depth == 1

    response = agent.run("Edited steering inside skill")

    assert response.get_message() == "Final answer after resume"
    assert agent.root_node.depth == 0

    first_request = provider.requests[0]
    assert first_request.get_tool_choice() == "required"
    agentic = first_request.get_extra()["agentic"]
    assert "mock-sub-tool" in agentic["allowed_tools"]
    assert "exit_agent" in agentic["allowed_tools"]
    assert "nested-skill" in agentic["allowed_skills"]
    assert first_request.get_messages()[-1].get_message() == (
        "Edited steering inside skill"
    )

    for request in provider.requests:
        assert_complete_tool_batches(request.get_messages())
    return_scope = provider.requests[-1].get_extra()["agentic"]
    assert "operation" not in return_scope
    assert "skill_call_id" not in return_scope

    # Skill closed cleanly and preserved the preceding root-tool-1 response in the batch.
    final_request_tools = [
        (msg.get_tool_call_id(), msg.get_name(), msg.get_message())
        for msg in provider.requests[-1].get_messages()
        if isinstance(msg, ToolMessage)
    ]
    assert [cid for cid, _, _ in final_request_tools] == [
        "done-skill-1",
        "root-tool-1",
        "open-skill-1",
    ]
    assert "pre-rewind-result" in final_request_tools[2][2]
    assert [msg["content"] for msg in response.history if msg["role"] == "tool"] == [
        content for _, _, content in final_request_tools
    ]
    assert [msg["content"] for msg in response.history if msg["role"] == "user"] == [
        "Initial task"
    ]

    # Edited steering was recorded in used-tools and is recoverable via read_tool_output.
    header = _header_of(final_request_tools[2][2])
    used_refs = [
        (item.findtext("name"), item.findtext("id"))
        for item in header.findall("used-tools/item")
    ]
    assert ("mock-sub-tool", "out-pre") in used_refs
    steering_ids = [
        ref_id for name, ref_id in used_refs if name == RUNTIME.steering_output_name
    ]
    assert len(steering_ids) == 1
    recovered = agent.root_node.read_tool_output(steering_ids[0])
    assert "Edited steering inside skill" in recovered.content

    # Both earlier completed skill and resumed skill are preserved in skill_executions.
    assert [exec_.opening_tool_call_id for exec_ in response.skill_executions] == [
        "done-skill-1",
        "open-skill-1",
    ]
    assert response.skill_executions[1].output == final_request_tools[2][2]

    tool_events = [
        (event.tool_name, event.skill_path, event.depth)
        for event in events
        if getattr(event, "tool_name", None)
    ]
    assert ("mock-sub-tool", "/mock-skill", 1) in tool_events
    assert ("exit_agent", "/mock-skill", 1) in tool_events


def test_restore_nested_active_skills_exits_inner_then_outer(make_agent):
    provider = SequenceProvider(
        [
            tool_reply(call("nested-sub-tool", {"text": "inner-after"}, "in-2")),
            tool_reply(
                call("exit_agent", {"text": "inner done", "items": []}, "exit-inner")
            ),
            tool_reply(call("mock-sub-tool", {"text": "outer-after"}, "out-2")),
            tool_reply(
                call("exit_agent", {"text": "outer done", "items": []}, "exit-outer")
            ),
            AssistantMessage("Nested resume done"),
        ]
    )
    agent = make_agent(provider)

    messages = [
        UserMessage("Nested task"),
        AssistantMessage(None, tool_calls=[call("mock-skill", call_id="outer-1")]),
        ToolMessage("Outer instructions", "outer-1", "mock-skill"),
        AssistantMessage(None, tool_calls=[call("nested-skill", call_id="inner-1")]),
        ToolMessage("Inner instructions", "inner-1", "nested-skill"),
        AssistantMessage(
            None,
            tool_calls=[call("nested-sub-tool", {"text": "inner-before"}, "in-1")],
        ),
        ToolMessage(
            "<header><type>Tool</type><name>nested-sub-tool</name>"
            "<id>out-in-1</id></header>\ninner-before",
            "in-1",
            "nested-sub-tool",
        ),
    ]

    agent.root_node.restore_history(
        messages,
        active_skills=(
            RestoredSkillFrame(
                name="mock-skill",
                opening_tool_call_id="outer-1",
                start_index=1,
                used_tools=(ToolOutputReference("nested-sub-tool", "out-in-1"),),
            ),
            RestoredSkillFrame(
                name="nested-skill",
                opening_tool_call_id="inner-1",
                start_index=3,
                used_tools=(ToolOutputReference("nested-sub-tool", "out-in-1"),),
            ),
        ),
    )
    assert agent.root_node.depth == 2

    response = agent.run("Steer inside nested skill")

    assert response.get_message() == "Nested resume done"
    assert agent.root_node.depth == 0
    assert (
        "nested-sub-tool"
        in provider.requests[0].get_extra()["agentic"]["allowed_tools"]
    )
    assert (
        "mock-sub-tool" in provider.requests[2].get_extra()["agentic"]["allowed_tools"]
    )
    assert len(response.skill_executions) == 1
    outer = response.skill_executions[0]
    assert outer.opening_tool_call_id == "outer-1"
    assert [child.opening_tool_call_id for child in outer.children] == ["inner-1"]

    inner_header = _header_of(outer.children[0].output)
    outer_header = _header_of(outer.output)
    inner_steer_ids = [
        item.findtext("id")
        for item in inner_header.findall("used-tools/item")
        if item.findtext("name") == RUNTIME.steering_output_name
    ]
    outer_steer_ids = [
        item.findtext("id")
        for item in outer_header.findall("used-tools/item")
        if item.findtext("name") == RUNTIME.steering_output_name
    ]
    assert len(inner_steer_ids) == 1
    assert inner_steer_ids[0] in outer_steer_ids


def test_restore_history_without_active_skills_resets_depth(make_agent):
    agent = make_agent(SequenceProvider([AssistantMessage("root reply")]))
    messages = [
        UserMessage("Task"),
        AssistantMessage(None, tool_calls=[call("mock-skill", call_id="open-1")]),
        ToolMessage("Instructions", "open-1", "mock-skill"),
    ]
    agent.root_node.restore_history(
        messages,
        active_skills=(
            RestoredSkillFrame(
                name="mock-skill", opening_tool_call_id="open-1", start_index=1
            ),
        ),
    )
    assert agent.root_node.depth == 1

    agent.root_node.restore_history([UserMessage("Fresh start")])
    assert agent.root_node.depth == 0


def test_invalid_restore_keeps_the_previous_conversation(make_agent):
    provider = SequenceProvider([AssistantMessage("root reply")])
    agent = make_agent(provider)
    node = agent.root_node
    node.restore_history([UserMessage("Original")])

    def should_not_restore(history, cache):
        pytest.fail("A rejected snapshot must leave the execution cache alone")

    with pytest.raises(ValueError, match="missing its opening tool reply"):
        node.restore_history(
            [
                UserMessage("Replacement"),
                AssistantMessage(None, tool_calls=[call("mock-skill", call_id="open")]),
            ],
            should_not_restore,
            active_skills=(RestoredSkillFrame("mock-skill", "open", 1),),
        )
    with pytest.raises(ValueError, match="not allowed in scope"):
        node.restore_history(
            [
                UserMessage("Replacement"),
                AssistantMessage(
                    None, tool_calls=[call("nested-skill", call_id="open")]
                ),
                ToolMessage("Instructions", "open", "nested-skill"),
            ],
            should_not_restore,
            active_skills=(RestoredSkillFrame("nested-skill", "open", 1),),
        )

    response = agent.run("Follow-up")
    assert [
        message["content"] for message in response.history if message["role"] == "user"
    ] == ["Original", "Follow-up"]


def test_initial_depth_without_a_skill_does_not_record_steering(make_agent):
    provider = SequenceProvider(
        [
            tool_reply(call("exit_agent", {"text": "finished", "items": []}, "exit")),
            AssistantMessage("Final reply"),
        ]
    )
    agent = make_agent(provider, depth=1)
    restored = []
    agent.root_node.restore_history([], lambda history, cache: restored.append(history))
    agent.run("Ordinary input")
    assert not any(
        entry.name == RUNTIME.steering_output_name for entry in restored[0].entries
    )


def test_restored_opening_uses_call_identity_instead_of_output_alias(tmp_path):
    history = ExecutionHistory()
    opening = history.record("mock-skill", "open")
    history.record("other-tool", "other").attach_output("open", tmp_path)
    assert history.ensure_call("mock-skill", "open") is opening
    assert history.count == 2


@pytest.mark.live
def test_restored_skill_returns_via_responses_replay(make_agent, tmp_path):
    base_url = os.getenv("DS4_STEERING_CACHE_BASE_URL")
    if not base_url:
        pytest.skip("Set DS4_STEERING_CACHE_BASE_URL to an idle DS4 server")
    token = "REWIND_LIB_VERIFIED"
    with LocalProvider(
        os.getenv("DS4_STEERING_CACHE_MODEL", "qwen4-35b-a3b"),
        base_url=base_url.rstrip("/") + "/v1",
        api="responses",
        api_key="local",
        reasoning_effort=ReasoningEffortLMH.OFF,
        tokenizer=CacheTestTokenizer("restored-skill", tmp_path / "tokenizer"),
    ) as provider:
        agent = make_agent(provider)
        agent.root_node.restore_history(
            [
                UserMessage(
                    "When mock-skill returns a completed result, quote its result "
                    "token and finish the turn without another tool call."
                ),
                AssistantMessage(
                    None, tool_calls=[call("mock-skill", call_id="saved-open")]
                ),
                ToolMessage("Mock skill instructions", "saved-open", "mock-skill"),
                AssistantMessage(
                    None,
                    tool_calls=[
                        call("mock-sub-tool", {"text": "before"}, "saved-tool")
                    ],
                ),
                ToolMessage(
                    "Mock sub-tool result: before", "saved-tool", "mock-sub-tool"
                ),
            ],
            active_skills=(RestoredSkillFrame("mock-skill", "saved-open", 1),),
        )
        response = agent.run(
            f"Call mock-sub-tool once with text exactly {token}. Then call "
            f"exit_agent with text exactly {token} and items []. In the final "
            f"root answer repeat {token}."
        )
    assert len(response.skill_executions) == 1
    execution = response.skill_executions[0]
    assert execution.opening_tool_call_id == "saved-open"
    assert execution.output is not None and token in execution.output
    assert token in response.get_message()
    calls = {
        call.get_id(): call.get_name()
        for message in execution.history
        if isinstance(message, AssistantMessage)
        for call in message.get_tool_calls() or ()
    }
    assert calls.pop("saved-tool") == "mock-sub-tool"
    assert {"mock-sub-tool", "exit_agent"} <= set(calls.values())
    assert any(
        reference.name == RUNTIME.steering_output_name
        for reference in execution.used_tools
    )


def test_restore_active_skills_validation_errors(make_agent):
    agent = make_agent(SequenceProvider([]))
    messages = [
        UserMessage("Task"),
        AssistantMessage(None, tool_calls=[call("mock-skill", call_id="open-1")]),
        ToolMessage("Instructions", "open-1", "mock-skill"),
    ]

    with pytest.raises(TypeError):
        agent.root_node.restore_history(messages, active_skills=("not-a-frame",))  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        agent.root_node.restore_history(messages, completed_skills=("bad",))  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        agent.root_node.restore_history(
            messages,
            active_skills=(
                RestoredSkillFrame("mock-skill", "open-1", True),  # type: ignore[arg-type]
            ),
        )

    with pytest.raises(IndexError):
        agent.root_node.restore_history(
            messages,
            active_skills=(RestoredSkillFrame("mock-skill", "open-1", 99),),
        )

    with pytest.raises(IndexError):
        agent.root_node.restore_history(
            messages,
            active_skills=(RestoredSkillFrame("mock-skill", "open-1", -1),),
        )

    with pytest.raises(ValueError):
        agent.root_node.restore_history(
            messages,
            active_skills=(RestoredSkillFrame("mock-skill", "open-1", 0),),
        )

    with pytest.raises(ValueError):
        agent.root_node.restore_history(
            messages,
            active_skills=(RestoredSkillFrame("mock-skill", "wrong-call", 1),),
        )

    with pytest.raises(ValueError):
        agent.root_node.restore_history(
            messages,
            active_skills=(RestoredSkillFrame("unknown-skill", "open-1", 1),),
        )

    with pytest.raises(ValueError):
        agent.root_node.restore_history(
            messages,
            active_skills=(
                RestoredSkillFrame("mock-skill", "open-1", 1),
                RestoredSkillFrame("nested-skill", "open-1", 1),
            ),
        )

    with pytest.raises(TypeError):
        agent.root_node.restore_history(
            messages,
            active_skills=(
                RestoredSkillFrame(
                    "mock-skill",
                    "open-1",
                    1,
                    used_tools=("bad-ref",),  # type: ignore[arg-type]
                ),
            ),
        )

    with pytest.raises(ValueError):
        agent.root_node.restore_history(
            messages,
            completed_skills=(
                RestoredSkillExecution(
                    name="mock-skill",
                    output="ok",
                    start_index=5,
                    end_index=2,
                ),
            ),
        )

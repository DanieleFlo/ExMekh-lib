"""Full deep-thinking workflow with real tools and a controlled call sequence."""

from __future__ import annotations

import re
import socket
from pathlib import Path
from unittest.mock import MagicMock
from xml.etree import ElementTree

import pytest
from pydantic import BaseModel

from exmekh_lib.config.file_editing import FILE_EDIT_FORMAT
from exmekh_lib.core.agents.capabilities.defaults import BUILTIN_CAPABILITIES_PATH
from exmekh_lib.core.agents.node import Node
from exmekh_lib.core.cache.session_cache import SessionCache
from exmekh_lib.core.models.assistant_message import (
    AssistantMessage,
    FunctionCall,
    ToolCall,
)
from exmekh_lib.core.models.model_thinking import ModelThinking
from exmekh_lib.core.models.provider_request import ProviderRequest
from exmekh_lib.core.models.provider_response import ProviderResponse
from exmekh_lib.core.models.structured_provider_request import StructuredProviderRequest
from exmekh_lib.core.models.structured_provider_response import (
    StructuredProviderResponse,
)
from exmekh_lib.core.models.tool_message import ToolMessage
from exmekh_lib.core.web_navigation import crawler, search
from exmekh_lib.interfaces.provider import Provider
from exmekh_lib.interfaces.tokenizer import Tokenizer
from tests.tool_result_support import parse_tool_result

STATISTICS_URL = "https://docs.python.org/3/library/statistics.html"
MATH_URL = "https://docs.python.org/3/library/math.html"


class _Tokenizer(Tokenizer):
    def __init__(self, session: SessionCache) -> None:
        self.session = session
        self.next_id = 0

    def count_tokens(self, text: str) -> int:
        return len(text)

    def truncate_text(self, text: str, start_tokens: int, end_tokens: int = 0) -> str:
        return text[:start_tokens] + (text[-end_tokens:] if end_tokens else "")

    def initialize(self) -> None:
        pass

    def generate_id(self) -> str:
        self.next_id += 1
        return f"live-output-{self.next_id}"

    def get_session(self) -> SessionCache:
        return self.session


class _ScriptedProvider(Provider):
    def __init__(
        self,
        session: SessionCache,
        responses: list[tuple[AssistantMessage, str | None]],
    ) -> None:
        super().__init__(_Tokenizer(session))
        self.responses = responses
        self.requests: list[ProviderRequest] = []

    def call(self, request: ProviderRequest) -> ProviderResponse:
        self.requests.append(request)
        message, thinking = self.responses.pop(0)
        calls = message.get_tool_calls() or []
        if calls and calls[0].get_name() == "edit-file":
            handler = request.interactive_handler
            assert handler is not None
            handler.begin()
            reply = handler.prepare(
                {
                    "call_id": calls[0].get_id(),
                    "request": {"edit_index": 1, "values": {"path": "settings.py"}},
                },
                {"behavior": FILE_EDIT_FORMAT.behavior},
            )
            assert reply["status"] == "provide", reply
            handler.validate_completed(calls)
        return ProviderResponse(
            message, ModelThinking(thinking) if thinking is not None else None
        )

    def call_structured[ResponseModel: BaseModel](
        self, request: StructuredProviderRequest[ResponseModel]
    ) -> StructuredProviderResponse[ResponseModel]:
        raise NotImplementedError


def _call(name: str, call_id: str, **arguments: object) -> ToolCall:
    return ToolCall(id=call_id, function=FunctionCall(name, arguments))


def _scripted_responses() -> list[tuple[AssistantMessage, str | None]]:
    steps = [
        (_call("deep-thinking", "open"), None),
        (
            _call(
                "search-web",
                "search",
                query="Python statistics mean standard library documentation",
                max_results=5,
            ),
            "Find the official source.",
        ),
        (
            _call("read-web-page", "read", url=STATISTICS_URL),
            "Read the official reference.",
        ),
        (
            _call(
                "interact-web-page",
                "navigate",
                url=STATISTICS_URL,
                actions=[{"kind": "navigate", "url": MATH_URL}],
            ),
            "Check a related page on the same site.",
        ),
        (
            _call(
                "calculate", "calculate", operation="evaluate", expression="(3+5+7)/3"
            ),
            "Compute the sample mean.",
        ),
        (
            _call(
                "logic-consistency",
                "consistency",
                variables={"m": "Real"},
                premises=[{"op": "=", "left": {"var": "m"}, "right": {"const": 5}}],
            ),
            "Check the formal premise is consistent.",
        ),
        (
            _call(
                "logic-check",
                "check",
                variables={"m": "Real"},
                premises=[{"op": "=", "left": {"var": "m"}, "right": {"const": 5}}],
                conclusion={
                    "op": ">",
                    "left": {"var": "m"},
                    "right": {"const": 4},
                },
            ),
            "Check a consequence of the calculated mean.",
        ),
        (
            _call(
                "logic-counterexample",
                "counterexample",
                variables={"m": "Real"},
                premises=[{"op": ">", "left": {"var": "m"}, "right": {"const": 0}}],
                conclusion={
                    "op": ">",
                    "left": {"var": "m"},
                    "right": {"const": 10},
                },
            ),
            "Find a model refuting an overstrong claim.",
        ),
        (_call("exit_agent", "exit", text="The sample mean is 5.", items=[]), None),
    ]
    return [
        (AssistantMessage(None, tool_calls=[tool_call]), thinking)
        for tool_call, thinking in steps
    ] + [(AssistantMessage("The sample mean is 5."), None)]


def _tool_messages(requests: list[ProviderRequest]) -> dict[str, str]:
    return {
        message.get_tool_call_id(): message.get_message()
        for request in requests
        for message in request.get_messages()
        if isinstance(message, ToolMessage)
    }


def _xml_body(content: str) -> dict[str, object]:
    return parse_tool_result(content)


def test_full_skill_uses_every_tool_with_a_mock_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The browser is mocked; URL validation must not depend on external DNS.
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *_args, **_kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))
        ],
    )
    search_web = MagicMock(
        return_value={
            "result_count": 1,
            "results": [{"url": STATISTICS_URL, "title": "Python statistics"}],
        }
    )
    crawl_page = MagicMock(
        side_effect=[
            {"final_url": STATISTICS_URL, "markdown": "Python statistics.mean"},
            {"final_url": MATH_URL, "markdown": "Python math"},
        ]
    )
    monkeypatch.setattr(search, "search_web", search_web)
    monkeypatch.setattr(crawler, "crawl_page", crawl_page)
    with SessionCache(tmp_path / "cache") as session:
        provider = _ScriptedProvider(session, _scripted_responses())
        node = Node([BUILTIN_CAPABILITIES_PATH], name_hds="main")
        node.initialize(provider, work_root=tmp_path)
        response = node.run(
            "Find the official statistics documentation, navigate to the related "
            "math page, calculate the mean of 3, 5, 7, and check formal claims about it."
        )

        assert response.get_message() == "The sample mean is 5."
        assert provider.responses == []
        outputs = _tool_messages(provider.requests)
        assert {
            "search",
            "read",
            "navigate",
            "calculate",
            "consistency",
            "check",
            "counterexample",
            "open",
        } <= outputs.keys()
        assert _xml_body(outputs["search"])["result_count"] > 0
        assert "statistics" in outputs["read"].lower()
        assert MATH_URL in outputs["navigate"]
        assert _xml_body(outputs["calculate"])["result"] == "5.00000000000000"
        assert _xml_body(outputs["consistency"])["status"] == "consistent"
        assert _xml_body(outputs["check"])["status"] == "valid"
        assert _xml_body(outputs["counterexample"])["status"] == "found"
        for call_id in (
            "search",
            "read",
            "navigate",
            "calculate",
            "consistency",
            "check",
            "counterexample",
        ):
            assert "<thinking>" in outputs[call_id]

        search_web.assert_called_once()
        assert search_web.call_args.kwargs["max_results"] == 5
        assert crawl_page.call_count == 2
        assert all(
            call.kwargs["url"] == STATISTICS_URL for call in crawl_page.call_args_list
        )
        assert crawl_page.call_args.kwargs["actions"][0]["url"] == MATH_URL


def test_research_hands_off_edit_to_file_processing(tmp_path: Path) -> None:
    target = tmp_path / "settings.py"
    target.write_text("enabled = False\n", encoding="utf-8")
    reason = "Inspect the current setting before proposing the edit."
    handoff = "Update settings.py to enable the setting in file-processing."
    steps = [
        (_call("deep-thinking", "research"), None),
        (_call("inspect-file", "evidence", path=target.name), reason),
        (_call("exit_agent", "research-exit", text=handoff, items=[]), None),
        (_call("file-processing", "editing"), None),
        (_call("inspect-file", "inspect", path=target.name), None),
        (
            _call("read-file", "read", path=target.name, start_index=1, end_index=1),
            None,
        ),
        (
            _call(
                "edit-file",
                "edit",
                edits=(
                    '<exmekh_edit path="settings.py" id="123"/>enabled = False\n'
                    '<exmekh_new_text id="123"/>enabled = True\n'
                ),
            ),
            None,
        ),
        (
            _call("exit_agent", "edit-exit", text="The setting is enabled.", items=[]),
            None,
        ),
    ]
    responses = [
        (AssistantMessage(None, tool_calls=[call]), thinking)
        for call, thinking in steps
    ]
    responses.append((AssistantMessage("Enabled."), None))
    with SessionCache(tmp_path / "cache") as session:
        provider = _ScriptedProvider(session, responses)
        node = Node([BUILTIN_CAPABILITIES_PATH], name_hds="main")
        node.initialize(provider, work_root=tmp_path)
        response = node.run("Check the setting with deep-thinking, then enable it.")

    requests = provider.requests
    root_prompt = requests[0].get_messages()[0].get_message()
    assert "Use get_execution_history" in root_prompt
    assert "Use search_tool_outputs" in root_prompt
    assert "Pass the result's id as output_id to read_tool_output" in root_prompt
    for request_index, path, prompt in [
        (0, "/", root_prompt),
        (1, "/deep-thinking", _tool_messages(requests[1:2])["research"]),
        (4, "/file-processing", _tool_messages(requests[4:5])["editing"]),
    ]:
        scope_match = re.search(
            r"<active-scope>\s*<skill-path>.*?</active-scope>", prompt, re.S
        )
        assert scope_match is not None
        scope = ElementTree.fromstring(scope_match[0])
        assert scope.findtext("skill-path") == path
        allowed = requests[request_index].get_extra()["agentic"]
        assert set(filter(None, scope.findtext("allowed-tools").split(", "))) == set(
            allowed["allowed_tools"]
        )
        assert set(filter(None, scope.findtext("allowed-skills").split(", "))) == set(
            allowed["allowed_skills"]
        )
    research_scope = requests[2].get_extra()["agentic"]
    assert "edit-file" not in research_scope["allowed_tools"]
    assert "exit_agent" in research_scope["allowed_tools"]
    evidence = _tool_messages(requests[2:3])["evidence"]
    assert f"<thinking>{reason}</thinking>" in evidence
    assert _xml_body(evidence)["ok"] is True

    return_scope = requests[3].get_extra()["agentic"]
    assert return_scope["operation"] == "return"
    assert return_scope["skill_call_id"] == "research"
    assert set(return_scope["allowed_skills"]) == {"deep-thinking", "file-processing"}
    returned_outputs = _tool_messages(requests[3:4])
    assert handoff in returned_outputs["research"]
    assert "<used-tools" in returned_outputs["research"]
    assert "evidence" not in returned_outputs

    edit_result = _xml_body(_tool_messages(requests[7:8])["edit"])
    assert edit_result["ok"] is True, edit_result
    assert target.read_text(encoding="utf-8") == "enabled = True\n"
    assert response.get_message() == "Enabled."

"""Verify native argument examples in the scopes where models can use them."""

import json
import re
from xml.etree import ElementTree as ET

import pytest

from exmekh_lib.config.capabilities import CAPABILITY_FORMAT
from exmekh_lib.config.tool_examples import with_tool_examples
from exmekh_lib.core.agents.capabilities.default_catalog import (
    DEFAULT_CAPABILITY_CATALOG,
)
from exmekh_lib.core.agents.deep_agent.deep_agent import DeepAgent
from exmekh_lib.core.agents.node import DefaultCapabilities, Node
from exmekh_lib.core.file_inspection.editing import (
    approve_edit,
    edit_files,
    file_edit_context,
)
from exmekh_lib.core.file_inspection.reading import file_read_context, read_file
from exmekh_lib.core.models.assistant_message import AssistantMessage
from exmekh_lib.core.models.edit_document import EditDocument
from exmekh_lib.core.models.tool_message import ToolMessage
from tests.core.agents.node.steering_support import call, tool_reply
from tests.core.agents.node.test_node import SequenceProvider
from tests.file_inspection_support import inspect_file


def examples(description):
    return [
        json.loads(value)
        for value in re.findall(r"Example to [^`]+ `([^`]+)`", description)
    ]


@pytest.mark.parametrize("parameter_descriptions_in_schema", [False, True])
def test_all_builtin_calls_show_examples_to_the_model(
    tmp_path, parameter_descriptions_in_schema
):
    handoff = {"text": "Checked the available tools.", "items": []}
    provider = SequenceProvider(
        [
            tool_reply(call("file-processing", call_id="open-files")),
            tool_reply(call("exit_agent", handoff, "close-files")),
            tool_reply(call("deep-thinking", call_id="open-thinking")),
            tool_reply(call("exit_agent", handoff, "close-thinking")),
            AssistantMessage("done"),
        ]
    )
    root = Node(
        name_hds="main",
        children=[
            Node(
                name_hds="quick",
                default_capabilities=DefaultCapabilities(include={"quick"}),
            )
        ],
        default_capabilities=DefaultCapabilities(include={"main"}),
    )
    agent = DeepAgent(
        provider=provider,
        node=root,
        work_root=tmp_path,
        parameter_descriptions_in_schema=parameter_descriptions_in_schema,
    )
    assert agent.run("Review the available tools").get_message() == "done"

    documented = set()
    for request in provider.requests:
        scope = request.get_extra()["agentic"]
        allowed = {*scope["allowed_tools"], *scope["allowed_skills"]}
        scoped_descriptions = {}
        tag = CAPABILITY_FORMAT.catalog_tag
        for message in request.get_messages():
            if not isinstance(message, ToolMessage):
                continue
            match = re.search(rf"<{tag}>.*?</{tag}>", message.get_message(), re.DOTALL)
            if match is not None:
                catalog = ET.fromstring(match.group())
                for entry in catalog.findall("./sub-tools/tool"):
                    scoped_descriptions[entry.attrib["name"]] = entry.text or ""
        for tool in request.get_tools().get_tools():
            name = tool.get_name()
            if name not in allowed:
                continue
            description = scoped_descriptions.get(name, tool.get_description())
            native_examples = examples(description)
            assert 1 <= len(native_examples) <= 2, (name, description)
            for arguments in native_examples:
                tool.get_signature().bind(**arguments)
            if name == "call_sub_agent":
                assert native_examples[0]["sub_agent"] == "quick"
            if name == "edit-file":
                assert (
                    "Do not append </exmekh_new_text> or </exmekh_edit>" in description
                )
            documented.add(name)

    assert documented == {
        name
        for name, entry in DEFAULT_CAPABILITY_CATALOG.items()
        if entry.kind != "hds"
    }


@pytest.mark.parametrize(
    ("example_index", "expected"), [(0, "enabled = True\n"), (1, "")]
)
def test_edit_example_writes_only_the_replacement(tmp_path, example_index, expected):
    description = with_tool_examples("edit-file", "Replace literal file text.")
    document = examples(description)[example_index]["edits"]
    (element,) = EditDocument.parse(document).elements
    target = tmp_path / element.path
    untouched = "keep = 1\n"
    target.write_text(element.old_text + untouched)

    inspection = inspect_file(tmp_path, element.path)
    with file_read_context((inspection.evidence,)):
        read = read_file(tmp_path, element.path, 1, 1)
    evidence = (inspection.evidence, read.evidence)
    approval = approve_edit(tmp_path, element.path, evidence)
    with file_edit_context((approval,), evidence):
        assert edit_files(tmp_path, document)["ok"]

    assert target.read_text() == expected + untouched

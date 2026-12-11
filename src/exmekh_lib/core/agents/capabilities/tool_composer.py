from __future__ import annotations

from collections.abc import Sequence

from exmekh_lib.config.tool_examples import with_tool_examples
from exmekh_lib.core.agents.capabilities.contracts import apply_runtime_contract
from exmekh_lib.core.agents.capabilities.defaults import DefaultCapabilities
from exmekh_lib.core.models.tool import Tool


class _DefaultToolComposer:
    """Apply one node's hook and runtime override configuration to tools."""

    def __init__(self, defaults: DefaultCapabilities | None) -> None:
        self._defaults = defaults

    def apply_hooks[ToolType: Tool](self, tool: ToolType) -> ToolType:
        if self._defaults is None:
            return tool
        hooks = self._defaults.tool_hooks_for(tool.get_name())
        return tool if hooks is None else tool.with_hooks(hooks)

    def compose_runtime_tool(self, tool: Tool) -> Tool | None:
        if self._defaults is None:
            return self._with_examples(tool)
        name = tool.get_name()
        if not self._defaults.includes(name):
            return None
        replacement = self._defaults.tool_override(name)
        selected = (
            self._with_examples(tool)
            if replacement is None
            else apply_runtime_contract(replacement)
        )
        composed = self.apply_hooks(selected)
        return composed.with_execution_policy_of(tool)

    @staticmethod
    def _with_examples(tool: Tool) -> Tool:
        description = tool.get_description_template()
        documented = with_tool_examples(tool.get_name(), description)
        return tool if documented == description else tool.with_description(documented)

    def compose_runtime_tools(self, tools: Sequence[Tool]) -> tuple[Tool, ...]:
        composed = []
        for tool in tools:
            configured = self.compose_runtime_tool(tool)
            if configured is not None:
                composed.append(configured)
        return tuple(composed)

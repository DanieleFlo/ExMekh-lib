"""Expose the node's capability lookup to the model."""

from collections.abc import Callable
from pathlib import Path

from exmekh_lib.config.runtime import RUNTIME
from exmekh_lib.core.agents.tools.decorator import deep_tool


@deep_tool(
    name=RUNTIME.capability_search_tool_name,
    description=RUNTIME.capability_search_description,
    background_enabled=False,
)
def run(
    work_root: Path,
    search: Callable[[str, str | None], dict[str, object]],
    query: str,
    skill_path: str | None = None,
) -> dict[str, object]:
    del work_root
    return search(query, skill_path)

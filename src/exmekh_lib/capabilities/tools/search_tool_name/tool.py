from collections.abc import Callable
from pathlib import Path

from exmekh_lib.core.agents.tools.deep_tool import DeepTool
from exmekh_lib.core.models.tool import Tool

from .main import run


def create_tool(
    search: Callable[[str, str | None], dict[str, object]], work_root: Path
) -> Tool:
    return DeepTool(run, work_root, search, cache_result=False)

"""Find callable capabilities and routes through a node's skill graph."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator

from exmekh_lib.core.agents.capabilities.data import CapabilitiesData
from exmekh_lib.core.agents.deep_skill.deep_skill import DeepSkill
from exmekh_lib.core.agents.deep_skill.paths import (
    SkillPath,
    SkillPathFilter,
    render_skill_path,
)
from exmekh_lib.core.models.tool import Tool

from .agentic_scope import AgenticScope


def _skill_names(chain: tuple[DeepSkill, ...]) -> SkillPath:
    return tuple(skill.get_name() for skill in chain)


def _steps(
    current: SkillPath, destination: SkillPath, exit_tool: str
) -> tuple[str, ...]:
    common = 0
    for active, target in zip(current, destination):
        if active != target:
            break
        common += 1
    return (exit_tool,) * (len(current) - common) + destination[common:]


class CapabilitySearch:
    def __init__(
        self, capabilities: CapabilitiesData, runtime_tools: tuple[Tool, ...]
    ) -> None:
        self._capabilities = capabilities
        self._catalog = {
            tool.get_name(): tool
            for tool in (*capabilities.get_all_tools(), *runtime_tools)
        }

    def find(
        self,
        scope: AgenticScope,
        active_skills: tuple[DeepSkill, ...],
        depth: int,
        query: str,
        skill_path: str | None,
    ) -> dict[str, object]:
        normalized_query = query.strip().casefold()
        current = _skill_names(active_skills)
        current_scope = render_skill_path(current)
        if not normalized_query:
            return {"status": "query_required", "current_scope": current_scope}

        terms = normalized_query.split()
        path_filter = SkillPathFilter.parse(skill_path)
        root_depth = depth - len(active_skills)
        exact_matches = []
        keyword_matches = []
        for path, available in self._scopes(
            scope, active_skills, root_depth, path_filter
        ):
            target = render_skill_path(path)
            steps = _steps(current, path, scope.exit_tool_name)
            for name in available:
                if name.casefold() == normalized_query:
                    exact_matches.append((name, target, steps))
                else:
                    description = self._catalog[name].get_description()
                    searchable = f"{name} {description}".casefold()
                    if all(term in searchable for term in terms):
                        keyword_matches.append((name, target, steps))

        matches = exact_matches or keyword_matches
        matches.sort(key=lambda match: (len(match[2]), match[0], match[1]))
        return {
            "status": "found" if matches else "not_found",
            "current_scope": current_scope,
            "matches": [
                {
                    "name": name,
                    "skill_path": target,
                    "available_here": not steps,
                    "steps": list(steps),
                }
                for name, target, steps in matches[:12]
            ],
        }

    def _scopes(
        self,
        scope: AgenticScope,
        active_skills: tuple[DeepSkill, ...],
        root_depth: int,
        path_filter: SkillPathFilter,
    ) -> Iterator[tuple[SkillPath, tuple[str, ...]]]:
        pending = deque(
            active_skills[:size] for size in range(len(active_skills), -1, -1)
        )
        visited: set[SkillPath] = set()
        while pending:
            chain = pending.popleft()
            path = _skill_names(chain)
            if path in visited or not path_filter.may_contain(path):
                continue
            visited.add(path)
            tools, children = scope.allowed_capabilities(chain, root_depth + len(chain))
            if path_filter.matches(path):
                yield path, tuple(dict.fromkeys((*tools, *children)))
            for name in children:
                # Broad searches visit each skill once per branch. An explicit path
                # can name recursive invocations up to its stated depth.
                if path_filter.is_exact or name not in path:
                    pending.append((*chain, self._capabilities.get_deep_skill(name)))

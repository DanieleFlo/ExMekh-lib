"""User-facing references to skill scopes."""

from dataclasses import dataclass

type SkillPath = tuple[str, ...]


def split_skill_path(path: str) -> SkillPath:
    return tuple(part for part in path.split("/") if part)


def render_skill_path(path: SkillPath) -> str:
    return "/" + "/".join(path)


@dataclass(frozen=True, slots=True)
class SkillPathFilter:
    """An absolute scope, a leaf name, or an unfiltered search."""

    _parts: SkillPath | None
    _leaf: bool

    @classmethod
    def parse(cls, value: str | None) -> "SkillPathFilter":
        raw = (value or "").strip()
        if not raw or raw.casefold() == "null":
            return cls(None, False)
        parts = split_skill_path(raw)
        return cls(parts, len(parts) == 1 and not raw.startswith("/"))

    @property
    def text(self) -> str | None:
        if self._parts is None:
            return None
        return self._parts[0] if self._leaf else render_skill_path(self._parts)

    @property
    def is_exact(self) -> bool:
        return self._parts is not None and not self._leaf

    def matches(self, path: SkillPath) -> bool:
        if self._parts is None:
            return True
        if self._leaf:
            return path[-1:] == self._parts
        return path == self._parts

    def may_contain(self, path: SkillPath) -> bool:
        """Whether this scope or one of its descendants can match."""
        if self._parts is None or self._leaf:
            return True
        return self._parts[: len(path)] == path

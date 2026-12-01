"""Suggest physical line ranges using the same rendered budget as read-file."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, replace

from exmekh_lib.core.tokenizers.text_budget import TokenTextBudget
from exmekh_lib.utils.xml import stringify_tool_result

from .evidence import ReadReport


@dataclass(frozen=True, slots=True)
class ReadRange:
    start_index: int
    end_index: int
    tokens: int

    def to_dict(self, limit: int) -> dict[str, object]:
        result: dict[str, object] = {
            "start_index": self.start_index,
            "end_index": self.end_index,
            "tokens": self.tokens,
        }
        if self.tokens > limit:
            result["over_limit"] = True
        return result


@dataclass(frozen=True, slots=True)
class ReadPlan:
    max_tokens: int
    ranges: tuple[ReadRange, ...]
    next_line: int | None

    def first_range_only(self) -> ReadPlan:
        if len(self.ranges) < 2:
            return self
        return replace(
            self, ranges=self.ranges[:1], next_line=self.ranges[1].start_index
        )

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "max_tokens": self.max_tokens,
            "ranges": [item.to_dict(self.max_tokens) for item in self.ranges],
        }
        if self.next_line is not None:
            result["next_line"] = self.next_line
        return result


@dataclass(frozen=True, slots=True)
class _ReadRangeBudget:
    lines: list[str]
    budget: TokenTextBudget
    path: str
    encoding: str

    @property
    def max_tokens(self) -> int:
        return self.budget.max_tokens

    def count(self, start: int, end: int) -> int:
        # Single-line reads measure selected text so exact-budget exported chunks
        # stay readable; multi-line reads measure the exact serialized XML body.
        if end - start == 1:
            return self.budget.count(self.lines[start])
        payload = ReadReport.text_payload(
            self.path,
            self.encoding,
            self.lines[start:end],
            start + 1,
            end,
            len(self.lines),
        )
        return self.budget.count(stringify_tool_result(payload))


def build_read_plan(
    lines: list[str],
    boundaries: list[int],
    start_line: int,
    end_line: int,
    max_ranges: int,
    budget: TokenTextBudget,
    *,
    path: str = "",
    encoding: str = "utf-8",
) -> ReadPlan:
    range_budget = _ReadRangeBudget(lines, budget, path, encoding)
    ranges: list[ReadRange] = []
    start = start_line - 1
    if not lines and start == 0:
        ranges.append(ReadRange(0, 0, 0))
    while start < end_line and len(ranges) < max_ranges:
        end, tokens = _fit_range(start, end_line, range_budget)
        if tokens <= range_budget.max_tokens and end < end_line:
            boundary_index = bisect_right(boundaries, end)
            if boundary_index:
                boundary = boundaries[boundary_index - 1]
                # Favor nearby structural breaks without producing tiny reads.
                if start < boundary < end:
                    boundary_tokens = range_budget.count(start, boundary)
                    if tokens // 2 <= boundary_tokens <= range_budget.max_tokens:
                        end, tokens = boundary, boundary_tokens
        ranges.append(ReadRange(start + 1, end, tokens))
        start = end

    return ReadPlan(
        budget.max_tokens, tuple(ranges), start + 1 if start < end_line else None
    )


def _fit_range(
    start: int, stop: int, range_budget: _ReadRangeBudget
) -> tuple[int, int]:
    end = start + 1
    tokens = range_budget.count(start, end)
    if tokens > range_budget.max_tokens:
        return end, tokens

    # Grow the prefix first so paging never tokenizes the entire remaining file
    # merely to suggest a small read. Keep only endpoints tested with this tokenizer.
    while end < stop:
        candidate = min(stop, start + 2 * (end - start))
        count = range_budget.count(start, candidate)
        if count > range_budget.max_tokens:
            break
        end, tokens = candidate, count
    else:
        return end, tokens

    while candidate - end > 1:
        middle = (end + candidate) // 2
        count = range_budget.count(start, middle)
        if count <= range_budget.max_tokens:
            end, tokens = middle, count
        else:
            candidate = middle
    return end, tokens

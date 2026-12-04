"""Linear-time Aho-Corasick multi-pattern automaton with word-boundary checks."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple


@dataclass(frozen=True, slots=True)
class PatternMatch:
    pattern: str
    tag: str
    start: int
    end: int


class _Node:
    __slots__ = ("children", "fail", "outputs")

    def __init__(self) -> None:
        self.children: Dict[str, _Node] = {}
        self.fail: _Node | None = None
        self.outputs: List[Tuple[str, str]] = []


class AhoCorasickMatcher:
    """Deterministic O(N + Z) multi-pattern string matcher."""

    def __init__(self, patterns: Iterable[Tuple[str, str]]) -> None:
        self._root = _Node()
        for phrase, tag in patterns:
            normalized = phrase.lower().strip()
            if not normalized:
                continue
            node = self._root
            for ch in normalized:
                nxt = node.children.get(ch)
                if nxt is None:
                    nxt = _Node()
                    node.children[ch] = nxt
                node = nxt
            node.outputs.append((normalized, tag))
        self._build_failure_links()

    def _build_failure_links(self) -> None:
        queue: deque[_Node] = deque()
        for child in self._root.children.values():
            child.fail = self._root
            queue.append(child)

        while queue:
            current = queue.popleft()
            for ch, child in current.children.items():
                fail_node = current.fail
                while fail_node is not None and ch not in fail_node.children:
                    fail_node = fail_node.fail
                child.fail = fail_node.children[ch] if fail_node else self._root
                if child.fail.outputs:
                    child.outputs.extend(child.fail.outputs)
                queue.append(child)

    @staticmethod
    def _is_word_boundary(text: str, start: int, end: int) -> bool:
        left_ok = start == 0 or not text[start - 1].isalnum()
        right_ok = end == len(text) or not text[end].isalnum()
        return left_ok and right_ok

    def search(self, text: str, require_word_boundary: bool = True) -> List[PatternMatch]:
        """Return all matches in O(len(text) + num_matches) time."""
        lowered = text.lower()
        node = self._root
        matches: List[PatternMatch] = []

        for idx, ch in enumerate(lowered):
            while node is not self._root and ch not in node.children:
                node = node.fail if node.fail is not None else self._root
            if ch in node.children:
                node = node.children[ch]
            for pattern, tag in node.outputs:
                start = idx - len(pattern) + 1
                end = idx + 1
                if not require_word_boundary or self._is_word_boundary(lowered, start, end):
                    matches.append(PatternMatch(pattern=pattern, tag=tag, start=start, end=end))
        return matches

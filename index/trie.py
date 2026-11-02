"""关键词索引：每个单词对应一组记忆 ID。"""

from dataclasses import dataclass, field
from typing import Dict, Optional, Set


@dataclass
class _Node:
    children: Dict[str, "_Node"] = field(default_factory=dict)
    entry_ids: Set[int] = field(default_factory=set)


class Trie:
    """按原字符串精确存储，大小写和空格由调用方统一处理。

    重复插入同一对 (word, entry_id) 不会增加重复记录。
    查询返回集合副本，调用方修改结果不会改变索引。
    """

    def __init__(self) -> None:
        self._root = _Node()

    def insert(self, word: str, entry_id: int) -> None:
        """插入非空关键词；一个关键词可以关联多条记忆。"""
        if not isinstance(word, str):
            raise TypeError("word must be a string")
        if not word:
            raise ValueError("word must not be empty")
        node = self._root
        for char in word:
            if char not in node.children:
                node.children[char] = _Node()
            node = node.children[char]
        node.entry_ids.add(entry_id)

    def _find(self, text: str) -> Optional[_Node]:
        if not isinstance(text, str):
            raise TypeError("keyword or prefix must be a string")
        node = self._root
        for char in text:
            node = node.children.get(char)
            if node is None:
                return None
        return node

    def search(self, word: str) -> Set[int]:
        """精确查找；不存在的词和空字符串返回空集合。"""
        node = self._find(word)
        return set(node.entry_ids) if node is not None else set()

    def prefix_search(self, prefix: str) -> Set[int]:
        """合并此前缀下的所有记忆 ID；空前缀返回整个索引的 ID。"""
        node = self._find(prefix)
        if node is None:
            return set()
        result: Set[int] = set()
        pending = [node]
        # 用显式栈遍历，避免长关键词触发递归深度限制。
        while pending:
            current = pending.pop()
            result.update(current.entry_ids)
            pending.extend(current.children.values())
        return result

    def remove(self, word: str, entry_id: int) -> None:
        """移除一个词与 ID 的关联；不存在时不报错，并清理空分支。"""
        if not isinstance(word, str):
            raise TypeError("word must be a string")
        node = self._root
        path = []
        for char in word:
            child = node.children.get(char)
            if child is None:
                return
            path.append((node, char))
            node = child
        if entry_id not in node.entry_ids:
            return
        node.entry_ids.remove(entry_id)
        for parent, char in reversed(path):
            child = parent.children[char]
            if child.entry_ids or child.children:
                break
            del parent.children[char]

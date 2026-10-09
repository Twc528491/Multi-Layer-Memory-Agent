"""Trie：关键词 -> entry_id 集合（4.6），用嵌套 dict 实现。负责：B"""
from __future__ import annotations


class Trie:
    def insert(self, word: str, entry_id: int) -> None:
        raise NotImplementedError

    def remove(self, word: str, entry_id: int) -> None:
        raise NotImplementedError

    def search(self, word: str) -> set[int]:
        raise NotImplementedError

    def prefix_search(self, prefix: str) -> set[int]:
        raise NotImplementedError

"""Embedder：文本 -> 归一化的 384 维向量（4.5）。负责：B"""
from __future__ import annotations

import config


class Embedder:
    def __init__(self, model_name: str = config.EMBED_MODEL):
        raise NotImplementedError

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

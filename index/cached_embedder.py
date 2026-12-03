"""按模型配置和原始文本复用向量；不改变 B 的 Embedder 接口。"""
from collections import OrderedDict
from copy import deepcopy


class CachedEmbedder:
    def __init__(self, embedder, capacity=4096):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("embedding cache capacity must be positive")
        self.backend = embedder
        self.capacity = capacity
        self._cache = OrderedDict()

    @property
    def cache_key(self):
        return getattr(self.backend, "cache_key", (type(self.backend).__module__, type(self.backend).__name__))

    def embed(self, texts):
        texts = list(texts)
        namespace = repr(self.cache_key)
        missing = list(dict.fromkeys(t for t in texts if (namespace, t) not in self._cache))
        vectors = self.backend.embed(missing) if missing else []
        if len(vectors) != len(missing):
            raise ValueError("embedding response length mismatch")
        # 本批输出独立保留，避免批量大小超过缓存容量时丢掉刚算出的结果。
        fresh = dict(zip(missing, vectors))
        result = []
        for text in texts:
            key = (namespace, text)
            value = fresh[text] if text in fresh else self._cache[key]
            self._cache[key] = deepcopy(value)
            self._cache.move_to_end(key)
            result.append(deepcopy(value))
        while len(self._cache) > self.capacity:
            self._cache.popitem(last=False)
        return result

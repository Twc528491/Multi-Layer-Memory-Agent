from __future__ import annotations

from typing import Dict, List, Optional, Protocol, Sequence, Set, Tuple

import numpy as np


class EmbeddingEntry(Protocol):
    entry_id: int
    embedding: Sequence[float]


def _validate_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    return int(value)


class CosineLSH:
    """Random Hyperplane (SimHash) Locality-Sensitive Hashing index for cosine similarity."""

    def __init__(
        self,
        num_tables: int = 16,
        hash_bits: int = 10,
        *,
        seed: int = 0,
        multi_probe: bool = True,
        max_probes_per_table: Optional[int] = None,
    ) -> None:
        num_tables_i = _validate_int(num_tables, "num_tables")
        hash_bits_i = _validate_int(hash_bits, "hash_bits")
        seed_i = _validate_int(seed, "seed")
        if num_tables_i < 1:
            raise ValueError("num_tables must be >= 1")
        if not 1 <= hash_bits_i <= 62:
            raise ValueError("hash_bits must be between 1 and 62")
        if max_probes_per_table is not None:
            max_probes_i = _validate_int(max_probes_per_table, "max_probes_per_table")
            if max_probes_i < 0:
                raise ValueError("max_probes_per_table must be non-negative")
        else:
            max_probes_i = None

        self._num_tables: int = num_tables_i
        self._hash_bits: int = hash_bits_i
        self._seed: int = seed_i
        self._multi_probe: bool = bool(multi_probe)
        self._max_probes_per_table: Optional[int] = max_probes_i

        self._dim: Optional[int] = None
        self._planes: Optional[np.ndarray] = None  # shape (L * b, dim)
        self._bit_weights: np.ndarray = (1 << np.arange(self._hash_bits, dtype=np.int64))

        self._tables: List[Dict[int, Set[int]]] = [dict() for _ in range(self._num_tables)]
        self._entry_sigs: Dict[int, List[int]] = {}

        # Contiguous row storage for fast candidate slice matrix-vector products.
        self._capacity: int = 0
        self._size: int = 0
        self._mat: Optional[np.ndarray] = None  # shape (capacity, dim), float64
        self._id_to_row: Dict[int, int] = {}
        self._row_to_id: List[int] = []

        # Query telemetry exposed via stats().
        self._query_count: int = 0
        self._last_candidates: int = 0
        self._total_candidates: int = 0

    def __len__(self) -> int:
        return self._size

    def _normalize(self, vec: Sequence[float]) -> np.ndarray:
        arr = np.asarray(vec, dtype=np.float64)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("Embedding vector must be a non-empty 1D sequence")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Embedding vector contains NaN or Inf")
        scale = float(np.max(np.abs(arr)))
        if scale == 0.0:
            raise ValueError("Embedding vector must have non-zero norm")
        scaled = arr / scale
        norm = float(np.linalg.norm(scaled))
        return scaled / norm

    def _ensure_dim(self, dim: int) -> None:
        if self._dim is not None:
            if dim != self._dim:
                raise ValueError(f"Embedding dimension mismatch: expected {self._dim}, got {dim}")
            return
        self._dim = dim
        rng = np.random.default_rng(self._seed)
        planes = rng.standard_normal((self._num_tables * self._hash_bits, dim), dtype=np.float64)
        norms = np.linalg.norm(planes, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        self._planes = planes / norms
        self._capacity = 64
        self._mat = np.empty((self._capacity, dim), dtype=np.float64)

    def _grow_if_needed(self) -> None:
        assert self._mat is not None and self._dim is not None
        if self._size < self._capacity:
            return
        new_cap = max(64, self._capacity * 2)
        new_mat = np.empty((new_cap, self._dim), dtype=np.float64)
        new_mat[: self._size] = self._mat[: self._size]
        self._mat = new_mat
        self._capacity = new_cap

    def _hash_projections(self, norm_vec: np.ndarray) -> Tuple[List[int], np.ndarray]:
        assert self._planes is not None
        proj = (self._planes @ norm_vec).reshape(self._num_tables, self._hash_bits)
        bits = (proj >= 0.0).astype(np.int64)
        codes = (bits @ self._bit_weights).tolist()
        return codes, proj

    def _remove_from_tables(self, eid: int) -> None:
        old_codes = self._entry_sigs.pop(eid, None)
        if old_codes is None:
            return
        for table, code in zip(self._tables, old_codes):
            bucket = table.get(code)
            if bucket is not None:
                bucket.discard(eid)
                if not bucket:
                    del table[code]

    def insert(self, entry: EmbeddingEntry) -> None:
        eid = _validate_int(entry.entry_id, "entry_id")
        norm_vec = self._normalize(entry.embedding)
        self._ensure_dim(int(norm_vec.shape[0]))
        codes, _ = self._hash_projections(norm_vec)

        if eid in self._id_to_row:
            row = self._id_to_row[eid]
            assert self._mat is not None
            self._mat[row] = norm_vec
            self._remove_from_tables(eid)
        else:
            self._grow_if_needed()
            row = self._size
            assert self._mat is not None
            self._mat[row] = norm_vec
            self._id_to_row[eid] = row
            self._row_to_id.append(eid)
            self._size += 1

        self._entry_sigs[eid] = codes
        for table, code in zip(self._tables, codes):
            bucket = table.get(code)
            if bucket is None:
                table[code] = {eid}
            else:
                bucket.add(eid)

    def remove(self, entry_id: int) -> None:
        eid = _validate_int(entry_id, "entry_id")
        row = self._id_to_row.pop(eid, None)
        if row is None:
            return
        self._remove_from_tables(eid)
        last_row = self._size - 1
        if row != last_row:
            assert self._mat is not None
            last_eid = self._row_to_id[last_row]
            self._mat[row] = self._mat[last_row]
            self._row_to_id[row] = last_eid
            self._id_to_row[last_eid] = row
        self._row_to_id.pop()
        self._size -= 1

    def _collect_candidates(self, codes: List[int], proj: np.ndarray, k: int) -> Set[int]:
        candidates: Set[int] = set()
        for t, code in enumerate(codes):
            bucket = self._tables[t].get(code)
            if bucket:
                candidates.update(bucket)

        if not self._multi_probe or self._size == 0:
            return candidates

        default_probes = min(2, self._hash_bits)
        base_probes = default_probes if self._max_probes_per_table is None else min(
            self._max_probes_per_table, self._hash_bits
        )
        abs_margins = np.abs(proj)

        if base_probes > 0:
            for t, code in enumerate(codes):
                order = np.argsort(abs_margins[t], kind="stable")[:base_probes]
                table = self._tables[t]
                for bit_idx in order:
                    flipped = code ^ (1 << int(bit_idx))
                    bucket = table.get(flipped)
                    if bucket:
                        candidates.update(bucket)

        # If candidates are still fewer than k and max_probes_per_table wasn't explicitly capped to 0,
        # expand remaining 1-bit flips ordered by smallest hyperplane margin.
        if len(candidates) < k and (self._max_probes_per_table is None or self._max_probes_per_table > base_probes):
            limit = self._hash_bits if self._max_probes_per_table is None else min(
                self._max_probes_per_table, self._hash_bits
            )
            if limit > base_probes:
                for t, code in enumerate(codes):
                    order = np.argsort(abs_margins[t], kind="stable")[base_probes:limit]
                    table = self._tables[t]
                    for bit_idx in order:
                        flipped = code ^ (1 << int(bit_idx))
                        bucket = table.get(flipped)
                        if bucket:
                            candidates.update(bucket)

        return candidates

    def knn(self, vec: Sequence[float], k: int) -> List[Tuple[int, float]]:
        k_i = _validate_int(k, "k")
        if k_i < 0:
            raise ValueError("k must be non-negative")

        query = self._normalize(vec)
        if self._dim is not None and query.shape[0] != self._dim:
            raise ValueError(f"Embedding dimension mismatch: expected {self._dim}, got {query.shape[0]}")

        self._query_count += 1
        if k_i == 0 or self._size == 0 or self._planes is None or self._mat is None:
            self._last_candidates = 0
            return []

        codes, proj = self._hash_projections(query)
        candidates = self._collect_candidates(codes, proj, k_i)
        self._last_candidates = len(candidates)
        self._total_candidates += len(candidates)

        if not candidates:
            return []

        cand_ids = np.fromiter(candidates, dtype=np.int64, count=len(candidates))
        # Sort by ascending entry_id first so np.argsort(-scores, kind="stable") breaks ties cleanly.
        cand_ids.sort()
        rows = [self._id_to_row[int(eid)] for eid in cand_ids]
        scores = self._mat[rows] @ query

        top_n = min(k_i, len(cand_ids))
        order = np.argsort(-scores, kind="stable")[:top_n]
        return [(int(cand_ids[idx]), float(scores[idx])) for idx in order]

    def stats(self) -> dict:
        bucket_sizes = [len(b) for t in self._tables for b in t.values()]
        total_buckets = len(bucket_sizes)
        max_bucket = max(bucket_sizes) if bucket_sizes else 0
        avg_bucket = (sum(bucket_sizes) / total_buckets) if total_buckets else 0.0
        avg_cands = (self._total_candidates / self._query_count) if self._query_count else 0.0
        avg_ratio = (avg_cands / self._size) if self._size and self._query_count else 0.0
        return {
            "num_entries": self._size,
            "dim": self._dim,
            "num_tables": self._num_tables,
            "hash_bits": self._hash_bits,
            "multi_probe": self._multi_probe,
            "max_probes_per_table": self._max_probes_per_table,
            "non_empty_buckets": total_buckets,
            "avg_bucket_size": avg_bucket,
            "max_bucket_size": max_bucket,
            "query_count": self._query_count,
            "last_candidates": self._last_candidates,
            "avg_candidates": avg_cands,
            "avg_candidate_ratio": avg_ratio,
        }

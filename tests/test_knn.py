"""用可人工验证的向量及独立余弦计算检查检索。"""

from types import SimpleNamespace
import unittest

import numpy as np

from index.knn import CosineKNN


def entry(entry_id, embedding):
    # 临时测试数据，不代替 A 的正式 MemoryEntry。
    return SimpleNamespace(entry_id=entry_id, embedding=embedding)


class CosineKNNTests(unittest.TestCase):
    def setUp(self):
        self.index = CosineKNN()

    def test_empty_index(self):
        self.assertEqual(self.index.knn([1, 0, 0], 3), [])
        self.index.remove(1)
        self.assertEqual(len(self.index), 0)

    def test_known_cosine_ranking_and_large_k(self):
        for item in [entry(1, [1, 0, 0]), entry(2, [0, 1, 0]),
                     entry(3, [0.8, 0.6, 0]), entry(4, [-1, 0, 0])]:
            self.index.insert(item)
        result = self.index.knn([1, 0, 0], 10)
        self.assertEqual([i for i, _ in result], [1, 3, 2, 4])
        np.testing.assert_allclose([s for _, s in result], [1, 0.8, 0, -1])
        self.assertEqual(len(self.index.knn([1, 0, 0], 2)), 2)
        self.assertEqual(self.index.knn([1, 0, 0], 0), [])

    def test_normalization_and_defensive_copy(self):
        vector = [3.0, 4.0]
        self.index.insert(entry(1, vector))
        self.assertEqual(vector, [3.0, 4.0])
        vector[:] = [0.0, 1.0]
        query = [30.0, 40.0]
        self.assertAlmostEqual(self.index.knn(query, 1)[0][1], 1.0)
        self.assertEqual(query, [30.0, 40.0])

    def test_upsert_and_remove_after_queries(self):
        self.index.insert(entry(1, [1, 0]))
        self.index.insert(entry(2, [0, 1]))
        self.assertEqual(self.index.knn([1, 0], 1)[0][0], 1)
        self.index.insert(entry(1, [-1, 0]))
        self.assertEqual(len(self.index), 2)
        self.assertEqual(self.index.knn([1, 0], 1)[0][0], 2)
        self.index.remove(2)
        self.index.remove(2)
        self.assertEqual(self.index.knn([1, 0], 10), [(1, -1.0)])
        self.index.remove(1)
        self.assertEqual(self.index.knn([1, 0], 10), [])
        self.index.insert(entry(3, [1, 0]))
        self.assertEqual(self.index.knn([1, 0], 1), [(3, 1.0)])

    def test_ties_use_id_order(self):
        for entry_id in [9, 2, 7]:
            self.index.insert(entry(entry_id, [1, 0]))
        self.assertEqual(self.index.knn([1, 0], 2), [(2, 1.0), (7, 1.0)])

    def test_invalid_vectors_do_not_change_existing_entry(self):
        self.index.insert(entry(1, [1, 0]))
        for vector in ([], [0, 0], [float("nan"), 1],
                       [float("inf"), 1], [[1, 0]], [1, 0, 0]):
            with self.subTest(vector=vector):
                with self.assertRaises(ValueError):
                    self.index.insert(entry(1, vector))
                with self.assertRaises(ValueError):
                    self.index.knn(vector, 1)
        self.assertEqual(self.index.knn([1, 0], 1), [(1, 1.0)])

    def test_dimension_is_fixed_only_by_successful_insert(self):
        with self.assertRaises(ValueError):
            self.index.insert(entry(1, [0, 0, 0]))
        self.index.knn([1, 0, 0], 1)
        self.index.insert(entry(1, [1, 0]))
        self.index.remove(1)
        with self.assertRaises(ValueError):
            self.index.insert(entry(2, [1, 0, 0]))

    def test_invalid_k(self):
        for k in (True, 1.5, "3"):
            with self.assertRaises(TypeError):
                self.index.knn([1, 0], k)
        with self.assertRaises(ValueError):
            self.index.knn([1, 0], -1)

    def test_extreme_finite_vectors(self):
        for magnitude in (1e308, 1e-300):
            self.index.insert(entry(1, [magnitude, magnitude]))
            self.assertAlmostEqual(
                self.index.knn([magnitude, magnitude], 1)[0][1], 1.0
            )

    def test_random_vectors_match_independent_cosine_reference(self):
        rng = np.random.default_rng(42)
        vectors = rng.normal(size=(40, 12))
        query = rng.normal(size=12)
        for entry_id, vector in enumerate(vectors):
            self.index.insert(entry(entry_id, vector))
        scores = [float(np.dot(v, query) / (np.linalg.norm(v) * np.linalg.norm(query)))
                  for v in vectors]
        expected = sorted(range(40), key=lambda i: (-scores[i], i))[:7]
        actual = self.index.knn(query, 7)
        self.assertEqual([i for i, _ in actual], expected)
        np.testing.assert_allclose([s for _, s in actual], [scores[i] for i in expected])


if __name__ == "__main__":
    unittest.main()

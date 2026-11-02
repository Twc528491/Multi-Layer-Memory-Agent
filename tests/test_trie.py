"""关键词检索和删除的行为测试，无需模型或数据集。"""

import unittest

from index.trie import Trie


class TrieTests(unittest.TestCase):
    def setUp(self):
        self.trie = Trie()

    def test_empty_and_missing_queries(self):
        self.assertEqual(self.trie.search("apple"), set())
        self.assertEqual(self.trie.search(""), set())
        self.assertEqual(self.trie.prefix_search(""), set())
        self.trie.remove("missing", 1)

    def test_multiple_ids_and_duplicate_insert(self):
        self.trie.insert("discount", 1)
        self.trie.insert("discount", 2)
        self.trie.insert("discount", 1)
        self.assertEqual(self.trie.search("discount"), {1, 2})
        self.assertEqual(self.trie.search("dis"), set())

    def test_prefix_unions_and_deduplicates_ids(self):
        for word, entry_id in [("discount", 1), ("discounted", 2),
                               ("discounts", 1), ("apple", 3)]:
            self.trie.insert(word, entry_id)
        self.assertEqual(self.trie.prefix_search("discount"), {1, 2})
        self.assertEqual(self.trie.prefix_search(""), {1, 2, 3})
        self.assertEqual(self.trie.prefix_search("unknown"), set())

    def test_delete_preserves_shared_prefix_and_other_ids(self):
        for word, entry_id in [("discount", 1), ("discount", 2),
                               ("discounted", 3), ("discounts", 4)]:
            self.trie.insert(word, entry_id)
        self.trie.remove("discount", 1)
        self.assertEqual(self.trie.search("discount"), {2})
        self.trie.remove("discount", 2)
        self.assertEqual(self.trie.search("discount"), set())
        self.assertEqual(self.trie.prefix_search("discount"), {3, 4})
        self.trie.remove("discounted", 3)
        self.assertEqual(self.trie.search("discounts"), {4})
        self.trie.remove("discounts", 4)
        self.assertEqual(self.trie.prefix_search(""), set())
        self.trie.insert("discount", 5)
        self.assertEqual(self.trie.search("discount"), {5})

    def test_delete_long_word_preserves_short_word(self):
        self.trie.insert("apple", 1)
        self.trie.insert("apples", 2)
        self.trie.remove("apples", 2)
        self.trie.remove("apple", 999)
        self.trie.remove("app", 1)
        self.assertEqual(self.trie.search("apple"), {1})

    def test_query_results_do_not_expose_internal_sets(self):
        self.trie.insert("apple", 1)
        self.trie.search("apple").clear()
        self.trie.prefix_search("app").add(999)
        self.assertEqual(self.trie.search("apple"), {1})

    def test_original_text_unicode_and_locations(self):
        for word, entry_id in [("Apple", 1), ("apple", 2),
                               ("百分比", 3), ("countertop 1", 4),
                               ("countertop 2", 5)]:
            self.trie.insert(word, entry_id)
        self.assertEqual(self.trie.search("Apple"), {1})
        self.assertEqual(self.trie.search("apple"), {2})
        self.assertEqual(self.trie.prefix_search("百分"), {3})
        self.assertEqual(self.trie.prefix_search("count"), {4, 5})

    def test_long_word_without_recursion(self):
        word = "a" * 2000
        self.trie.insert(word, 1)
        self.assertEqual(self.trie.prefix_search("a"), {1})
        self.trie.remove(word, 1)
        self.assertEqual(self.trie.prefix_search("a"), set())

    def test_invalid_word(self):
        with self.assertRaises(ValueError):
            self.trie.insert("", 1)
        for operation in (self.trie.search, self.trie.prefix_search):
            with self.assertRaises(TypeError):
                operation(None)


if __name__ == "__main__":
    unittest.main()

import unittest

from envs.gsm8k_env import classify, extract_answer, extract_keywords, gold_answer
from tests.fakes import make_env


class TestAnswerParsing(unittest.TestCase):
    def test_strict_format(self):
        self.assertEqual(extract_answer("so 3+4=7\n#### 7"), (7.0, True))

    def test_strict_takes_last_marker(self):
        self.assertEqual(extract_answer("#### 3\nwait\n#### 5"), (5.0, True))

    def test_commas_dollars_decimals(self):
        self.assertEqual(extract_answer("#### $1,200.50."), (1200.5, True))
        self.assertEqual(extract_answer("#### -3"), (-3.0, True))

    def test_fallback_last_number(self):
        self.assertEqual(extract_answer("The answer is 42."), (42.0, False))

    def test_no_number(self):
        self.assertEqual(extract_answer("I don't know"), (None, False))

    def test_gold_answer(self):
        self.assertEqual(gold_answer("blah\n#### 2,400"), 2400.0)


class TestClassifyAndKeywords(unittest.TestCase):
    def test_types(self):
        self.assertEqual(classify("A shirt is sold at a 25% discount."), "percent")
        self.assertEqual(classify("A car drives at 60 mph."), "travel")
        self.assertEqual(classify("What is the area of the garden?"), "geometry")
        self.assertEqual(classify("She has twice as many cats as dogs."), "ratio")
        self.assertEqual(classify("How many minutes does she spend?"), "time")
        self.assertEqual(classify("He buys 3 pens for $2 each."), "money")
        self.assertEqual(classify("Tom has 3 apples and gets 4 more."), "other")

    def test_keywords(self):
        kw = extract_keywords("The discounted price is 20 percent off; the area doubles.")
        self.assertEqual(set(kw), {"discount", "percent", "price", "area", "twice"})
        self.assertNotIn("interest", extract_keywords("She is interested in books."))


class TestGSM8KEnv(unittest.TestCase):
    def setUp(self):
        self.env = make_env()

    def test_reset_and_check(self):
        task = self.env.reset("train-3")
        self.assertEqual(task.task_id, "train-3")
        self.assertEqual(task.task_type, "money")
        self.assertTrue(self.env.check("2400 dollars\n#### 2,400"))
        self.assertFalse(self.env.check("#### 2401"))
        self.assertTrue(self.env.step("#### 2400").success)

    def test_stream_excludes_test_duplicates(self):
        stream = self.env.stream_ids(n=100)
        self.assertNotIn("train-1", stream)        # 与 test-1 题面相同
        self.assertEqual(len(stream), 4)
        self.assertEqual(stream, self.env.stream_ids(n=100))                  # 同种子同顺序
        self.assertEqual(sorted(stream), sorted(self.env.stream_ids(n=100, seed=1)))

    def test_test_ids(self):
        self.assertEqual(self.env.test_ids(None), ["test-0", "test-1", "test-2"])
        self.assertEqual(len(self.env.test_ids(2)), 2)

    def test_solution_strips_calculator_marks(self):
        sol = self.env.solution("train-1")
        self.assertNotIn("<<", sol)
        self.assertTrue(sol.endswith("#### 15"))


if __name__ == "__main__":
    unittest.main()

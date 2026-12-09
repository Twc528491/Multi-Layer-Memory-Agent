import unittest

from agent.generic_working import OBS_MAX_CHARS, UNTRIED_PER_GROUP, GenericWorkingMemory

ADMISSIBLE = ["go to cabinet 1", "go to fridge 1", "open cabinet 1", "take apple 1 from countertop 1",
              "look", "inventory"]


class TestGenericWorkingMemory(unittest.TestCase):
    def test_empty(self):
        out = GenericWorkingMemory().render(ADMISSIBLE)
        self.assertTrue(out.startswith("Tried so far: nothing yet\nNot tried yet:"))
        self.assertIn("- go to: cabinet 1, fridge 1", out)
        self.assertIn("- take: apple 1 from countertop 1", out)
        self.assertIn("- look: look", out)

    def test_tried_keeps_latest_obs_and_counts(self):
        wm = GenericWorkingMemory()
        wm.update("go to cabinet 1", "You arrive at cabinet 1. The cabinet 1 is closed.")
        wm.update("open cabinet 1", "You open the cabinet 1. The cabinet 1 is open. In it, you see a cup 1.")
        wm.update("go to cabinet 1", "You arrive at cabinet 1. The cabinet 1 is open. In it, you see a cup 1.")
        out = wm.render(ADMISSIBLE)
        self.assertIn("- go to cabinet 1 -> You arrive at cabinet 1. The cabinet 1 is open. "
                      "In it, you see a cup 1.  (x2)", out)
        self.assertIn("- open cabinet 1 -> You open the cabinet 1.", out)
        self.assertLess(out.index("go to cabinet 1 ->"), out.index("open cabinet 1 ->"))   # 首次尝试的顺序
        self.assertEqual(wm.untried(ADMISSIBLE), ["go to fridge 1", "take apple 1 from countertop 1",
                                                  "look", "inventory"])
        self.assertEqual(len(wm.steps), 3)
        self.assertNotIn("cabinet 1,", out.split("Not tried yet:")[1])

    def test_long_obs_and_many_untried_are_truncated(self):
        wm = GenericWorkingMemory()
        wm.update("look", "x" * (OBS_MAX_CHARS + 50))
        many = [f"go to shelf {i}" for i in range(UNTRIED_PER_GROUP + 5)]
        out = wm.render(many)
        self.assertIn("x" * OBS_MAX_CHARS + "...", out)
        self.assertNotIn("x" * (OBS_MAX_CHARS + 1), out)
        self.assertIn("... (+5 more)", out)

    def test_no_untried(self):
        wm = GenericWorkingMemory()
        wm.update("look", "You see nothing.")
        self.assertTrue(wm.render(["look"]).endswith("Not tried yet: none"))


if __name__ == "__main__":
    unittest.main()

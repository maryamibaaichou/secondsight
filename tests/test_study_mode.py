import unittest

from research.human_study.mode import feedback


THRESHOLDS = {"dark": 0.9, "bright": 0.65, "blur": 0.375}


class StudyModeTests(unittest.TestCase):
    def test_generic_does_not_ask_for_a_retake_when_nothing_fired(self):
        scores = {"dark": 0.10, "bright": 0.10, "blur": 0.10}
        generic = feedback(scores, THRESHOLDS, "generic")
        specific = feedback(scores, THRESHOLDS, "specific")
        self.assertFalse(generic["eligible"])
        self.assertEqual(generic["sentence"], specific["sentence"])
        self.assertNotIn("Please try taking the photo again", generic["sentence"])

    def test_generic_and_specific_differ_only_when_a_flaw_is_named(self):
        scores = {"dark": 0.95, "bright": 0.01, "blur": 0.10}
        generic = feedback(scores, THRESHOLDS, "generic")
        specific = feedback(scores, THRESHOLDS, "specific")
        self.assertTrue(generic["eligible"])
        self.assertEqual(generic["sentence"], "Please try taking the photo again.")
        self.assertIn("adding light", specific["sentence"])


if __name__ == "__main__":
    unittest.main()

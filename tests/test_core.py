import unittest

from PIL import Image

from secondsight.labels import is_holdout, votes_to_targets
from secondsight.preprocess import baseline_features, letterbox
from secondsight.prompts import choose_prompt


class PromptTests(unittest.TestCase):
    def test_sentences_match_the_proposal(self):
        from secondsight.prompts import GENERIC_PROMPT, PROMPTS

        self.assertEqual(PROMPTS["dark"], "The picture looks dark. Try adding light.")
        self.assertEqual(
            PROMPTS["bright"],
            "The picture looks too bright. Try moving away from direct light.",
        )
        self.assertEqual(PROMPTS["blur"], "The picture looks blurry. Pause and hold the camera steady.")
        self.assertEqual(PROMPTS["dark_and_blur"], "Try adding light first, then take another photo.")
        self.assertEqual(
            PROMPTS["none"],
            "I didn't detect blur or an exposure problem. You can keep the photo or try again.",
        )
        self.assertEqual(PROMPTS["uncertain"], "I'm unsure about this photo. You can keep it or retake it.")
        self.assertEqual(GENERIC_PROMPT, "Please try taking the photo again.")

    def test_exposure_is_spoken_before_blur(self):
        prompt_id, text = choose_prompt(
            {"dark": 0.83, "bright": 0.04, "blur": 0.71},
            {"dark": 0.60, "bright": 0.60, "blur": 0.60},
        )
        self.assertEqual(prompt_id, "dark_and_blur")
        self.assertIn("adding light", text)

    def test_clear_photo_can_be_kept(self):
        prompt_id, _text = choose_prompt(
            {"dark": 0.05, "bright": 0.04, "blur": 0.10},
            {"dark": 0.60, "bright": 0.60, "blur": 0.60},
        )
        self.assertEqual(prompt_id, "none")

    def test_near_miss_is_uncertain(self):
        prompt_id, _text = choose_prompt(
            {"dark": 0.55, "bright": 0.04, "blur": 0.10},
            {"dark": 0.60, "bright": 0.60, "blur": 0.60},
        )
        self.assertEqual(prompt_id, "uncertain")

    def test_high_dark_score_under_a_high_cutoff_is_uncertain(self):
        prompt_id, _text = choose_prompt(
            {"dark": 0.55, "bright": 0.04, "blur": 0.10},
            {"dark": 0.90, "bright": 0.65, "blur": 0.375},
        )
        self.assertEqual(prompt_id, "uncertain")

    def test_moderate_dark_score_stays_clear(self):
        prompt_id, _text = choose_prompt(
            {"dark": 0.35, "bright": 0.00, "blur": 0.20},
            {"dark": 0.90, "bright": 0.65, "blur": 0.375},
        )
        self.assertEqual(prompt_id, "none")


class LabelTests(unittest.TestCase):
    def test_two_votes_is_the_paper_rule(self):
        targets = votes_to_targets(
            {"DRK": 2, "BRT": 1, "BLR": 0, "FRM": 5, "OBS": 0, "OTH": 0, "NON": 0, "ROT": 0}
        )
        self.assertEqual(targets, {"dark": 1, "bright": 0, "blur": 0})

    def test_holdout_is_stable(self):
        self.assertEqual(is_holdout("VizWiz_train_00022585.jpg"), is_holdout("VizWiz_train_00022585.jpg"))

    def test_frozen_split_counts(self):
        from pathlib import Path

        from secondsight.labels import load_annotations

        root = Path(__file__).resolve().parents[1] / "data" / "annotations"
        splits = load_annotations(root)
        self.assertEqual(len(splits["fit"]), 19771)
        self.assertEqual(len(splits["holdout"]), 3660)
        self.assertEqual(len(splits["val"]), 7750)
        self.assertEqual(sum(row["dark"] for row in splits["fit"]) + sum(row["dark"] for row in splits["holdout"]), 1367)


class SampleTests(unittest.TestCase):
    def test_default_rules_match_the_sample_names(self):
        from pathlib import Path

        from secondsight.baseline import DEFAULT_THRESHOLDS, scores_from_features
        from secondsight.preprocess import baseline_features, open_image

        root = Path(__file__).resolve().parents[1] / "samples"
        expected = {
            "dark.jpg": "dark",
            "bright.jpg": "bright",
            "blurry.jpg": "blur",
            "sharp.jpg": "none",
            "wrong_side.jpg": "none",
        }
        for name, prompt_id in expected.items():
            scores = scores_from_features(baseline_features(open_image(root / name)), DEFAULT_THRESHOLDS)
            got, _text = choose_prompt(scores, {"dark": 1.0, "bright": 1.0, "blur": 1.0})
            self.assertEqual(got, prompt_id, name)


class ImageTests(unittest.TestCase):
    def test_letterbox_keeps_the_whole_frame(self):
        canvas = letterbox(Image.new("RGB", (400, 200), (255, 0, 0)))
        self.assertEqual(canvas.size, (224, 224))
        self.assertEqual(canvas.getpixel((112, 112)), (255, 0, 0))

    def test_blur_has_less_laplacian_energy_than_a_checkerboard(self):
        sharp = Image.new("RGB", (80, 80), (0, 0, 0))
        for y in range(80):
            for x in range(80):
                if (x // 4 + y // 4) % 2 == 0:
                    sharp.putpixel((x, y), (255, 255, 255))
        blurry = sharp.resize((20, 20)).resize((80, 80))
        self.assertGreater(
            baseline_features(sharp)["laplacian_variance"],
            baseline_features(blurry)["laplacian_variance"],
        )


if __name__ == "__main__":
    unittest.main()

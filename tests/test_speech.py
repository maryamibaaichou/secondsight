import base64
import io
import unittest

from PIL import Image

from app import photo_from_payload
from secondsight.speech import synthesize


class SpeechTests(unittest.TestCase):
    def test_data_url_becomes_a_photo(self):
        image = Image.new("RGB", (8, 6), (12, 40, 90))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        payload = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        photo = photo_from_payload(payload)
        self.assertEqual(photo.size, (8, 6))
        self.assertEqual(photo.getpixel((0, 0)), (12, 40, 90))

    def test_empty_payload_is_not_a_photo(self):
        self.assertIsNone(photo_from_payload(None))
        self.assertIsNone(photo_from_payload(""))
        self.assertIsNone(photo_from_payload("not-an-image"))

    def test_numpy_photo_is_accepted(self):
        import numpy as np

        photo = photo_from_payload(np.zeros((4, 5, 3), dtype=np.uint8))
        self.assertEqual(photo.size, (5, 4))

    def test_say_returns_a_recording(self):
        rate, samples = synthesize("Hello from SecondSight.")
        self.assertGreater(rate, 8000)
        self.assertGreater(samples.size, 8000)

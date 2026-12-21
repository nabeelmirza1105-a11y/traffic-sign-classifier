import os
import tempfile
import unittest

import cv2
import numpy as np

import traffic


class TestTraffic(unittest.TestCase):
    def test_load_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            for category in range(traffic.NUM_CATEGORIES):
                os.mkdir(os.path.join(tmp, str(category)))
                img = np.zeros((5, 5, 3), dtype=np.uint8)
                cv2.imwrite(
                    os.path.join(tmp, str(category), "0.png"), img
                )

            images, labels = traffic.load_data(tmp)

        self.assertEqual(len(images), traffic.NUM_CATEGORIES)
        self.assertEqual(len(labels), traffic.NUM_CATEGORIES)
        self.assertEqual(
            images[0].shape,
            (traffic.IMG_HEIGHT, traffic.IMG_WIDTH, 3)
        )
        self.assertEqual(labels[0], 0)

    def test_get_model(self):
        model = traffic.get_model()
        self.assertEqual(
            model.input_shape[1:],
            (traffic.IMG_WIDTH, traffic.IMG_HEIGHT, 3)
        )
        self.assertEqual(model.output_shape[1], traffic.NUM_CATEGORIES)


if __name__ == "__main__":
    unittest.main()
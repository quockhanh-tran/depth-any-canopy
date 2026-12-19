import unittest
from unittest.mock import patch

import numpy as np

import random_forest as rf


class Patches(list):
    input_halo = 1
    max_height = 30
    regions = ["zone_1"]


class ForestTests(unittest.TestCase):
    def test_halo_mask_and_report_units(self):
        image = np.full((12, 4, 4), -99, dtype=np.float32)
        image[:, 1:3, 1:3] = [[1, 2], [3, 4]]
        data = Patches([dict(
            zone="zone_1", sample_id="0", image=image,
            mask=np.array([[0.5, np.nan], [0.2, 1.5]], dtype=np.float32),
            mangrove_mask=np.array([[True, True], [False, True]]),
        )])
        _, _, _, x, _ = next(rf.pixels(data))
        np.testing.assert_equal(x, np.repeat([[1], [4]], 12, axis=1))
        model = unittest.mock.Mock()
        model.predict.return_value = np.array([0.5, 1.5])
        records = rf.test_records_for_forest(model, data)
        shape, indices, values = records["zone_1", "0"]
        self.assertEqual(shape, (2, 2))
        np.testing.assert_equal(indices, [0, 3])
        np.testing.assert_allclose(values, [[0.5, 15], [1.5, 45]])
        with patch("evaluate_rh98.write_report") as report:
            rf.write_test_report(None, data, {"zone_1": dict(columns=1, rows=1, first_id=0)}, records)
        np.testing.assert_allclose(report.call_args.args[2][0][:, -2:], [[15, 15], [45, 30]])

    def test_fit(self):
        data = Patches([dict(
            zone="zone_1", sample_id="0", image=np.ones((12, 3, 3)),
            mask=np.array([[0.5]]), mangrove_mask=np.array([[True]]),
        )])
        model = rf.fit_forest(data, dict(n_estimators=2), 1e-6, 30)
        np.testing.assert_allclose(model.predict(np.ones((1, 12))), [0.5])

    def test_empty_training_split(self):
        with self.assertRaisesRegex(ValueError, "No valid"):
            rf.fit_forest(Patches(), {}, 1e-6, 30)


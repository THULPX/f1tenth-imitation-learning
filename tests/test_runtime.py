import unittest

import numpy as np

from run import legacy_ttc


class CollisionCompatibilityTest(unittest.TestCase):
    def test_clear_scan_at_nonzero_speed_does_not_report_collision(self):
        geometry = np.array([0.20, 0.20])
        angles = np.array([0.0, np.pi / 2])
        scan = np.array([2.0, 1.0])
        self.assertFalse(legacy_ttc(scan, 2.0, angles, np.cos(angles), geometry, 0.05))
        scan[0] = 0.25
        self.assertTrue(legacy_ttc(scan, 2.0, angles, np.cos(angles), geometry, 0.05))
        self.assertFalse(legacy_ttc(scan, 0.0, angles, np.cos(angles), geometry, 0.05))

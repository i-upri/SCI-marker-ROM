"""Synthetic fixtures only. Run with python -m unittest -v."""
import unittest
import cv2
import numpy as np
from tracking import Tracker, initialize, angles, detect, patch, track, WINDOW


class TestTracking(unittest.TestCase):
    def test_motion_compensation(self):
        self.assertEqual(WINDOW, 9)
        frames = [np.full((200, 200, 3), 190, np.uint8) for _ in range(WINDOW)]
        for i, frame in enumerate(frames):
            cv2.circle(frame, (90+i, 90), 8, (10, 10, 10), -1)
        gray = [cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) for a in frames]
        z = np.array([[[93+i, 92, .99]] for i in range(WINDOW)])
        center = initialize(frames, gray, z, z[:,:,2] > .5, 0)
        np.testing.assert_allclose(center, [90, 90], atol=.1)
        q, score = track(gray[-1], patch(gray[0], center), center)
        self.assertGreater(score, .95)
        np.testing.assert_allclose(q, [98, 90], atol=.1)

    def test_yellow(self):
        im = np.zeros((200, 200, 3), np.uint8)
        im[95:106,95:106] = (0, 245, 245)
        center, _ = detect(im, np.array([104, 100]))
        np.testing.assert_allclose(center, [100, 100])

    def test_missing(self):
        im = np.zeros((200, 200, 3), np.uint8)
        z = np.tile([100., 100., .99], (5,1))
        xy, _, _ = Tracker().step(im, im[:,:,0], z, np.ones(5, bool))
        self.assertTrue(np.isnan(xy).all())

    def test_angles(self):
        x = np.array([[0,0],[1,0],[1,1],[1,2],[2,2]], float)
        np.testing.assert_allclose(angles(x), [90,180,90])
        x[2] = np.nan
        self.assertTrue(np.isnan(angles(x)).all())

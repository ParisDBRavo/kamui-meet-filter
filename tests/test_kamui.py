import os
import sys

import cv2 as cv
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import kamui
from kamui import Background, KamuiFilter, KamuiGesture, Vortex

FPS = 30
EYES_AT = (320, 150)
VISIBLE = 1, True, 0


def person():
    landmarks = np.zeros((39, 5), np.float32)
    landmarks[kamui.EYES, :2] = EYES_AT
    return landmarks


def covered(seconds, distance):
    '''The face is hidden while something moves down over it, in face heights.'''
    return seconds, False, distance / round(seconds * FPS)


def play(gesture, *steps):
    '''Feeds (seconds, face_visible, motion) steps, returns how many times it was recognised.'''
    frames = [step[1:] for step in steps for _ in range(round(step[0] * FPS))]
    return sum(gesture.update(*frame, i / FPS) for i, frame in enumerate(frames))


@pytest.mark.parametrize('seconds', [0.1, 0.4, 1.5])
def test_sweep_is_recognised_once(seconds):
    assert play(KamuiGesture(), VISIBLE, covered(seconds, 0.45), VISIBLE) == 1


def test_sweep_survives_a_short_glimpse_of_the_face():
    glimpse = 0.07, True, 0
    assert play(KamuiGesture(), VISIBLE, covered(0.2, 0.2), glimpse, covered(0.2, 0.2), VISIBLE) == 1


@pytest.mark.parametrize('steps', [
    [VISIBLE, (1, True, 0.1), VISIBLE],
    [VISIBLE, covered(0.4, 0.1), VISIBLE],
    [VISIBLE, covered(0.4, -0.45), VISIBLE],
    [VISIBLE, covered(0.3, 0.45), covered(0.3, -0.45), VISIBLE],
    [VISIBLE, covered(3, 0.45), VISIBLE],
    [VISIBLE, covered(0.4, 0.45)],
    [VISIBLE, covered(0.4, 0.2), VISIBLE, covered(0.4, 0.2), VISIBLE],
], ids=['never hidden', 'small movement', 'upwards', 'down and back up', 'hidden too long',
        'still hidden', 'two small movements'])
def test_gesture_ignores(steps):
    assert play(KamuiGesture(), *steps) == 0


def scene(x=None):
    '''A gradient, with a white box as the person at x.'''
    frame = np.dstack([np.tile(np.linspace(40, 120, 640, dtype=np.uint8), (360, 1))] * 3)
    mask = np.zeros((360, 640), np.float32)
    if x is not None:
        cv.rectangle(frame, (x, 100), (x + 120, 359), (255, 255, 255), -1)
        cv.rectangle(mask, (x, 100), (x + 120, 359), 1, -1)
    return frame, mask


def test_background_is_remembered_when_the_person_moves():
    background = Background()
    for x in (100, 400):
        background.update(*scene(x))
    assert cv.norm(background.image(), scene()[0], cv.NORM_INF) <= 1


def test_background_is_filled_when_never_seen():
    background = Background()
    background.update(*scene(260))
    assert cv.norm(background.image(), scene()[0], cv.NORM_INF) < 40


def test_vortex_starts_with_the_person_and_ends_without():
    frame, mask = scene(260)
    empty = scene()[0]
    vortex = Vortex(frame, mask, empty, (320, 150))
    # remap() rounds to 1/32 of a pixel, which shows at the edges of the white box.
    assert cv.norm(vortex.render(0), frame, cv.NORM_INF) <= 215 / 32
    assert cv.norm(vortex.render(1), empty, cv.NORM_INF) == 0
    changed = [np.count_nonzero((vortex.render(p) != empty).any(axis=2)) for p in (0, 0.5, 0.9)]
    assert changed[0] > changed[1] > changed[2] > 0


class FakeTracker:
    '''Covers the face with a sweep between the frames 10 and 20.'''

    def __init__(self, mask):
        self.mask = mask
        self.frames = 0

    def __call__(self, frame):
        self.face_visible = not 10 <= self.frames < 20
        self.motion = 0 if self.face_visible else 0.05
        # The pose comes back three frames after the face.
        pose_lost = self.mask is None or 10 <= self.frames < 23
        self.frames += 1
        return None if pose_lost else (person(), self.mask)


def test_filter_removes_the_person_and_can_be_reset():
    frame, mask = scene(260)
    kamui_filter = KamuiFilter(FakeTracker(mask), duration=0.5)
    results = [kamui_filter(frame, i / FPS) for i in range(45)]
    assert np.array_equal(results[22][0], frame)
    assert not results[24][1] and results[-1][1]
    assert cv.norm(results[-1][0], scene()[0], cv.NORM_INF) < 40
    kamui_filter.reset()
    image, gone = kamui_filter(frame, 2)
    assert np.array_equal(image, frame) and not gone


def test_filter_passes_frames_without_a_person():
    frame, _ = scene()
    image, gone = KamuiFilter(FakeTracker(None))(frame, 0)
    assert np.array_equal(image, frame) and not gone

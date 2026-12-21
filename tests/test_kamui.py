import os
import sys

import cv2 as cv
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import kamui
from kamui import Background, KamuiFilter, KamuiGesture, Vortex

FPS = 30
FOREHEAD, CHEST, SALUTE, ASIDE = (-40, -60), (-40, 60), (60, -50), (250, 0)


def person(hand, side=0, elbow=None):
    '''Landmarks of a person with the nose at (320, 200) and a hand relative to it.

    Coordinates are for the left arm (side 0), which is on the right of the image.
    '''
    flip = 1 if side == 0 else -1
    landmarks = np.zeros((39, 5), np.float32)
    landmarks[:, 3:] = 1

    def put(index, x, y):
        landmarks[index, :2] = 320 + flip * x, 200 + y

    put(kamui.NOSE, 0, 0)
    for index in kamui.EYES:
        put(index, 0, -25)
    for index in kamui.MOUTH:
        put(index, 0, 25)
    put(kamui.SHOULDERS[side], 100, 120)
    put(kamui.SHOULDERS[1 - side], -100, 120)
    put(kamui.ELBOWS[side], *(elbow or (hand[0] + 160, hand[1] + 40)))
    put(kamui.WRISTS[side], *hand)
    put(kamui.INDEX_FINGERS[side], *hand)
    put(kamui.ELBOWS[1 - side], -130, 260)
    put(kamui.WRISTS[1 - side], -130, 380)
    put(kamui.INDEX_FINGERS[1 - side], -130, 400)
    return landmarks


def play(gesture, *steps):
    '''Feeds (landmarks, seconds) steps and returns how many times the gesture fired.'''
    frames = [landmarks for landmarks, seconds in steps for _ in range(round(seconds * FPS))]
    return sum(gesture.update(landmarks, i / FPS) for i, landmarks in enumerate(frames))


@pytest.mark.parametrize('side', [0, 1])
def test_gesture_fires_once(side):
    steps = (person(FOREHEAD, side), 0.6), (person((-40, 0), side), 0.2), (person(CHEST, side), 1)
    assert play(KamuiGesture(), *steps) == 1


def test_gesture_survives_short_dropout():
    lost = person(FOREHEAD)
    lost[kamui.WRISTS, 3] = 0
    steps = (person(FOREHEAD), 0.3), (lost, 0.1), (person(FOREHEAD), 0.2), (person(CHEST), 0.2)
    assert play(KamuiGesture(), *steps) == 1


@pytest.mark.parametrize('steps', [
    [(person(FOREHEAD), 0.2), (person(CHEST), 1)],
    [(person(FOREHEAD), 3)],
    [(person(CHEST), 3)],
    [(person(SALUTE), 1), (person(CHEST), 1)],
    [(person(FOREHEAD, elbow=(0, 150)), 1), (person(CHEST), 1)],
    [(person(FOREHEAD), 1), (person(ASIDE), 0.2), (person(CHEST), 1)],
    [(person(FOREHEAD), 1), (person((-40, 0)), 2), (person(CHEST), 1)],
    [(person(FOREHEAD, 0), 1), (person(CHEST, 1), 1)],
], ids=['short hold', 'never swept', 'never raised', 'salute', 'facepalm', 'moved aside',
        'too slow', 'other hand'])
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


def test_filter_removes_the_person_and_can_be_reset():
    frame, mask = scene(260)
    poses = [person(FOREHEAD)] * 20 + [person(CHEST)] * 2
    kamui_filter = KamuiFilter(lambda _: (poses.pop(0) if poses else person(CHEST), mask), duration=0.5)
    results = [kamui_filter(frame, i / FPS) for i in range(45)]
    assert np.array_equal(results[10][0], frame)
    assert not results[21][1] and results[-1][1]
    assert cv.norm(results[-1][0], scene()[0], cv.NORM_INF) < 40
    kamui_filter.reset()
    image, gone = kamui_filter(frame, 2)
    assert np.array_equal(image, frame) and not gone


def test_filter_passes_frames_without_a_person():
    frame, _ = scene()
    image, gone = KamuiFilter(lambda _: None)(frame, 0)
    assert np.array_equal(image, frame) and not gone

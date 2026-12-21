#!/usr/bin/env python

'''
Leave the frame with a gesture.

Raise a forearm across your forehead, hold it for a moment, then sweep it down
over your face. You are twisted into a vortex and only the background remains.

Keys:
    ESC, q - exit
    r      - come back
'''

import argparse
import os
import time

import cv2 as cv
import numpy as np

# Indices of the MediaPipe Pose landmarks, see
# https://github.com/opencv/opencv_zoo/tree/main/models/pose_estimation_mediapipe
NOSE = 0
EYES = (2, 5)
MOUTH = (9, 10)
SHOULDERS = (11, 12)
ELBOWS = (13, 14)
WRISTS = (15, 16)
INDEX_FINGERS = (19, 20)
BODY_CENTER, BODY_EDGE = 33, 34

MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')


class PoseTracker:
    '''Pose landmarks and a person mask for the largest face in the frame.'''

    INPUT_SIZE = 256

    def __init__(self, face_model, pose_model, min_confidence=0.5):
        self.face_detector = cv.FaceDetectorYN.create(face_model, '', (320, 320), 0.7)
        self.pose_net = cv.dnn.readNet(pose_model)
        self.output_names = self.pose_net.getUnconnectedOutLayersNames()
        self.min_confidence = min_confidence
        self.roi = None  # center x, center y, side

    def __call__(self, frame):
        '''Returns (landmarks, mask), or None if nobody is visible.'''
        if self.roi is None:
            self.roi = self._roi_from_face(frame)
            if self.roi is None:
                return None
            # The first region is only a guess, so refine it before using it.
            if self._estimate(frame) is None:
                return None
        return self._estimate(frame)

    def _roi_from_face(self, frame):
        scale = 320 / max(frame.shape[:2])
        small = cv.resize(frame, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
        self.face_detector.setInputSize((small.shape[1], small.shape[0]))
        faces = self.face_detector.detect(small)[1]
        if faces is None:
            return None
        x, y, w, h = max(faces, key=lambda face: face[2] * face[3])[:4] / scale
        # The hips are about 3.5 face heights below the face.
        return x + w / 2, y + 4 * h, 12 * h

    def _estimate(self, frame):
        size = self.INPUT_SIZE
        center_x, center_y, side = self.roi
        scale = size / side
        to_crop = np.float32([[scale, 0, size / 2 - scale * center_x],
                              [0, scale, size / 2 - scale * center_y]])
        crop = cv.warpAffine(frame, to_crop, (size, size), flags=cv.INTER_AREA)
        blob = cv.cvtColor(crop, cv.COLOR_BGR2RGB).astype(np.float32)[np.newaxis] / 255

        self.pose_net.setInput(blob)
        landmarks, confidence, mask = self.pose_net.forward(self.output_names)[:3]
        if confidence.item() < self.min_confidence:
            self.roi = None
            return None

        landmarks = landmarks.reshape(-1, 5).copy()
        landmarks[:, :2] = (landmarks[:, :2] - to_crop[:, 2]) / scale
        landmarks[:, 3:] = sigmoid(landmarks[:, 3:])
        mask = cv.warpAffine(sigmoid(mask.reshape(size, size)), to_crop,
                             (frame.shape[1], frame.shape[0]),
                             flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP)

        # Follow the person without running the face detector again, because the
        # gesture hides the face.
        center, edge = landmarks[BODY_CENTER, :2], landmarks[BODY_EDGE, :2]
        self.roi = center[0], center[1], 2.5 * np.linalg.norm(edge - center)
        return landmarks, mask


class KamuiGesture:
    '''Detects a forearm held across the forehead and then swept down.'''

    RAISED, SWEPT, AWAY, BETWEEN = range(4)
    DROPOUT = 0.15  # seconds of lost landmarks that do not interrupt the hold

    def __init__(self, hold=0.4, sweep=1.5):
        self.hold = hold
        self.sweep = sweep
        self.reset()

    def reset(self):
        self.start = [-np.inf, -np.inf]
        self.last = [-np.inf, -np.inf]
        self.armed = [False, False]

    def update(self, landmarks, now):
        '''Returns True once, when the gesture is completed.'''
        for side in range(2):
            zone = self.classify(landmarks, side)
            if zone == self.RAISED:
                if now - self.last[side] > self.DROPOUT:
                    self.start[side] = now
                self.last[side] = now
                if now - self.start[side] >= self.hold:
                    self.armed[side] = True
            elif zone == self.AWAY or now - self.last[side] > self.sweep:
                self.armed[side] = False
            elif zone == self.SWEPT and self.armed[side]:
                self.reset()
                return True
        return False

    @classmethod
    def classify(cls, landmarks, side):
        points = landmarks[:, :2]
        if landmarks[WRISTS[side], 3] < 0.5:
            return cls.BETWEEN

        nose = points[NOSE]
        eyes_y = points[EYES, 1].mean()
        shoulders = points[SHOULDERS, :]
        # Shoulders look narrow when the person is turned, the neck does not.
        unit = max(np.linalg.norm(shoulders[0] - shoulders[1]),
                   1.3 * (shoulders[:, 1].mean() - nose[1]))
        hand = (points[WRISTS[side]] + points[INDEX_FINGERS[side]]) / 2
        forearm = np.abs(points[WRISTS[side]] - points[ELBOWS[side]])

        if abs(hand[0] - nose[0]) > unit:
            return cls.AWAY
        if forearm[1] > 1.2 * forearm[0]:  # steeper than about 50 degrees
            return cls.BETWEEN

        # A salute stays on its own side of the face, this gesture does not.
        inwards = np.sign(shoulders[1 - side, 0] - shoulders[side, 0])
        crossed = (hand[0] - nose[0]) * inwards > 0
        if crossed and eyes_y - unit < hand[1] < eyes_y:
            return cls.RAISED
        if hand[1] > points[MOUTH, 1].mean():
            return cls.SWEPT
        return cls.BETWEEN


class Background:
    '''Remembers what is behind the person.'''

    def __init__(self):
        self.average = None
        self.seen = None

    def update(self, frame, mask=None):
        if self.average is None or self.average.shape != frame.shape:
            self.average = frame.astype(np.float32)
            self.seen = np.zeros(frame.shape[:2], np.uint8)
        if mask is None:
            visible = np.full(frame.shape[:2], 255, np.uint8)
        else:
            person = cv.dilate(mask, np.ones((25, 25), np.uint8))
            visible = cv.compare(person, 0.1, cv.CMP_LT)
        cv.copyTo(frame.astype(np.float32), visible & ~self.seen, self.average)
        cv.accumulateWeighted(frame, self.average, 0.1, visible)
        self.seen |= visible

    def image(self):
        '''Returns the background, with never seen areas filled in.'''
        image = cv.convertScaleAbs(self.average)
        hidden = ~self.seen
        if not hidden.any():
            return image
        size = image.shape[1], image.shape[0]
        small_size = max(size[0] // 8, 1), max(size[1] // 8, 1)
        small_hidden = cv.resize(hidden, small_size, interpolation=cv.INTER_AREA)
        small = cv.resize(image, small_size, interpolation=cv.INTER_AREA)
        small = cv.inpaint(small, cv.compare(small_hidden, 0, cv.CMP_GT), 3, cv.INPAINT_TELEA)
        filled = cv.resize(small, size, interpolation=cv.INTER_CUBIC)
        return blend(filled, image, cv.GaussianBlur(hidden, (31, 31), 0) / np.float32(255))


class Vortex:
    '''Twists a person into a point.'''

    TURNS = 1.5

    def __init__(self, frame, mask, background, center):
        self.background = background
        self.center = center
        self.layer = np.dstack([frame, cv.convertScaleAbs(mask, alpha=255)])
        height, width = mask.shape
        x, y = np.meshgrid(np.arange(width, dtype=np.float32) - center[0],
                           np.arange(height, dtype=np.float32) - center[1])
        self.radius, self.angle = cv.cartToPolar(x, y)
        self.extent = max(height, width) / 3

    def render(self, progress):
        '''Draws the effect, progress goes from 0 to 1.'''
        if progress >= 1:
            return self.background.copy()
        radius = self.radius / (1 - progress) ** 2
        angle = self.angle + 2 * np.pi * self.TURNS * progress * cv.exp(-radius / self.extent)
        x, y = cv.polarToCart(radius, angle)
        layer = cv.remap(self.layer, x + np.float32(self.center[0]), y + np.float32(self.center[1]),
                         cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT)
        return blend(layer[:, :, :3], self.background, layer[:, :, 3] / np.float32(255))


class KamuiFilter:
    '''Passes frames through until the gesture is seen, then removes the person.'''

    def __init__(self, tracker, gesture=None, duration=1.8):
        self.tracker = tracker
        self.gesture = gesture or KamuiGesture()
        self.duration = duration
        self.background = Background()
        self.reset()

    def reset(self):
        self.gesture.reset()
        self.vortex = None
        self.started = None

    def __call__(self, frame, now):
        '''Returns (image, gone), where gone is True when the effect has ended.'''
        if self.vortex is None:
            pose = self.tracker(frame)
            if pose is None:
                return frame, False
            landmarks, mask = pose
            self.background.update(frame, mask)
            if not self.gesture.update(landmarks, now):
                return frame, False
            eyes = landmarks[EYES, :2].mean(axis=0)
            self.vortex = Vortex(frame, mask, self.background.image(), eyes)
            self.started = now
        progress = (now - self.started) / self.duration
        return self.vortex.render(progress), progress >= 1


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -50, 50)))


def blend(foreground, background, alpha):
    return cv.blendLinear(foreground, background, alpha, 1 - alpha)


def add_filter_arguments(parser):
    parser.add_argument('--face_model', default=os.path.join(MODELS, 'face_detection_yunet_2023mar.onnx'),
                        help='path to the YuNet model from opencv_zoo')
    parser.add_argument('--pose_model', default=os.path.join(MODELS, 'pose_estimation_mediapipe_2023mar.onnx'),
                        help='path to the MediaPipe Pose model from opencv_zoo')
    parser.add_argument('--hold', type=float, default=0.4,
                        help='seconds to hold the forearm across the forehead')
    parser.add_argument('--duration', type=float, default=1.8, help='length of the effect in seconds')


def create_filter(args):
    tracker = PoseTracker(args.face_model, args.pose_model)
    return KamuiFilter(tracker, KamuiGesture(args.hold), args.duration)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', default='0', help='camera index or path to a video')
    add_filter_arguments(parser)
    args = parser.parse_args()

    capture = cv.VideoCapture(int(args.input) if args.input.isdigit() else args.input)
    if not capture.isOpened():
        raise SystemExit('Cannot open ' + args.input)
    kamui = create_filter(args)

    while True:
        ok, frame = capture.read()
        if not ok:
            break
        image, _ = kamui(frame, time.monotonic())
        cv.imshow('kamui', image)
        key = cv.waitKey(1) & 0xFF
        if key in (27, ord('q')):
            break
        if key == ord('r'):
            kamui.reset()

    capture.release()
    cv.destroyAllWindows()


if __name__ == '__main__':
    main()

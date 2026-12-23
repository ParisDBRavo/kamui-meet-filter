#!/usr/bin/env python

'''
Leave the frame with a gesture.

Raise an arm and sweep the forearm down over your face. You are twisted into a vortex
and only the background remains.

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
EYES = (2, 5)
BODY_CENTER, BODY_EDGE = 33, 34

PREVIEW_SIZE = 960  # longest side of the picture, in pixels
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
        self.face = None  # x, y, width, height
        self.missing_frames = 0
        self.face_visible = False
        self.optical_flow = cv.DISOpticalFlow.create(cv.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        self.previous = None
        self.motion = 0

    def __call__(self, frame):
        '''Returns (landmarks, mask), or None if the pose is lost.'''
        scale = 320 / max(frame.shape[:2])
        small = cv.resize(frame, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
        self.face_visible = self._find_face(small, scale)
        self.motion = self._motion_over_face(small, scale)
        if self.roi is None:
            if not self.face_visible:
                return None
            # The hips are about 3.5 face heights below the face.
            x, y, w, h = self.face
            self.roi = x + w / 2, y + 4 * h, 12 * h
            # The first region is only a guess, so refine it before using it.
            if self._estimate(frame) is None:
                return None
        return self._estimate(frame)

    def _find_face(self, small, scale):
        self.face_detector.setInputSize((small.shape[1], small.shape[0]))
        faces = self.face_detector.detect(small)[1]
        faces = [] if faces is None else faces[:, :4] / scale
        if self.face is not None:
            # Another face in the picture does not count while this one is hidden.
            x, y, w, h = self.face
            faces = [f for f in faces if abs(f[0] + f[2] / 2 - x - w / 2) < w and
                     abs(f[1] + f[3] / 2 - y - h / 2) < h]
        if len(faces) == 0:
            self.missing_frames += 1
            if self.missing_frames > 90:
                self.face = None
            return False
        self.face = max(faces, key=lambda face: face[2] * face[3])
        self.missing_frames = 0
        return True

    def _motion_over_face(self, small, scale):
        '''How far the picture moved down where the face is or was, in face heights.'''
        previous, self.previous = self.previous, cv.cvtColor(small, cv.COLOR_BGR2GRAY)
        if self.face is None or previous is None or previous.shape != self.previous.shape:
            return 0
        x, y, w, h = np.int32(self.face * scale)
        flow = self.optical_flow.calc(previous, self.previous, None)
        flow = flow[max(y, 0):y + h, max(x, 0):x + w, 1]
        return np.median(flow) / h if flow.size else 0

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
    '''Detects something that sweeps down over the face and hides it for a moment.'''

    # Times in seconds.
    MIN_COVER, MAX_COVER = 0.05, 2.0
    DROPOUT = 0.15  # a face that is visible for less than this is still being covered

    def __init__(self, sweep=0.25):
        self.sweep = sweep
        self.reset()

    def reset(self):
        self.covered_from = self.covered_to = -np.inf
        self.moved = 0

    def update(self, face_visible, motion, now):
        '''Returns True once, when the face is visible again after the sweep.'''
        since_covered = now - self.covered_to
        if not face_visible:
            if since_covered > self.DROPOUT:
                self.covered_from = now
                self.moved = 0
            self.covered_to = now
            self.moved += motion
            return False
        completed = (self.moved >= self.sweep and since_covered <= self.DROPOUT and
                     self.MIN_COVER <= self.covered_to - self.covered_from <= self.MAX_COVER)
        if completed:
            self.reset()
        return completed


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
        self.recognised = -np.inf
        self.vortex = None
        self.started = None

    def __call__(self, frame, now):
        '''Returns (image, gone), where gone is True when the effect has ended.'''
        if self.vortex is None:
            pose = self.tracker(frame)
            if self.gesture.update(self.tracker.face_visible, self.tracker.motion, now):
                self.recognised = now
            if pose is None:
                return frame, False
            landmarks, mask = pose
            self.background.update(frame, mask)
            # The pose can come back a little later than the face.
            if now - self.recognised > 0.5:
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
    parser.add_argument('--sweep', type=float, default=0.25,
                        help='how far the arm has to move down over the face, in face heights')
    parser.add_argument('--duration', type=float, default=1.8, help='length of the effect in seconds')


def create_filter(args):
    tracker = PoseTracker(args.face_model, args.pose_model)
    return KamuiFilter(tracker, KamuiGesture(args.sweep), args.duration)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', default='0', help='camera index or path to a video')
    add_filter_arguments(parser)
    args = parser.parse_args()

    is_camera = args.input.isdigit()
    capture = cv.VideoCapture(int(args.input) if is_camera else args.input)
    if not capture.isOpened():
        raise SystemExit('Cannot open ' + args.input)
    kamui = create_filter(args)
    recognised = False
    started = time.monotonic()

    while True:
        ok, frame = capture.read()
        if not ok:
            break
        scale = PREVIEW_SIZE / max(frame.shape[:2])
        if scale < 1:
            frame = cv.resize(frame, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
        # A video has its own clock, which does not depend on how fast it is processed.
        now = time.monotonic() - started if is_camera else capture.get(cv.CAP_PROP_POS_MSEC) / 1000
        image, _ = kamui(frame, now)
        if kamui.vortex and not recognised:
            print('Gesture recognised at {:.1f} s'.format(now))
        recognised = kamui.vortex is not None
        cv.imshow('kamui', image)
        ahead = now - (time.monotonic() - started)
        key = cv.waitKey(max(1, round(1000 * ahead))) & 0xFF
        if key in (27, ord('q')):
            break
        if key == ord('r'):
            kamui.reset()

    if not is_camera and not recognised:
        print('The gesture was not recognised')
    capture.release()
    cv.destroyAllWindows()


if __name__ == '__main__':
    main()

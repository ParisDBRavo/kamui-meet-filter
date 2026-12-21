#!/usr/bin/env python

'''
Leave a Google Meet call with the gesture from kamui.py.

The filtered camera is published as a virtual camera, which has to be selected
in the video settings of Google Meet. When the gesture is finished, the "Leave
call" button of the open Meet window is pressed. Windows only.

Keys (in the preview window):
    ESC, q - stop the filter
    r      - come back
'''

import argparse
import re
import time

import cv2 as cv
import pyvirtualcam
import uiautomation

from kamui import add_filter_arguments, create_filter

MEET_TITLE = re.compile(r'(Google )?Meet\s*[-\u2013\u2014]')
LEAVE_LABELS = ['Leave call', 'Salir de la llamada']
# Hosts are asked whether to leave or to end the call for everyone.
JUST_LEAVE_LABELS = ['Just leave the call', 'Solo salir de la llamada']


def press_button(window, labels, timeout):
    button = window.ButtonControl(searchDepth=64, Compare=lambda control, _: control.Name in labels)
    if not button.Exists(timeout, 0.2):
        return False
    return button.GetInvokePattern().Invoke(waitTime=0)


def leave_meet(labels, title=MEET_TITLE):
    '''Presses the leave button. The Meet tab must be the active one in its window.'''
    for window in uiautomation.GetRootControl().GetChildren():
        if title.match(window.Name) and press_button(window, labels, 3):
            press_button(window, JUST_LEAVE_LABELS, 1)
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--camera', type=int, default=0, help='index of the real camera')
    parser.add_argument('--practice', action='store_true',
                        help='only show the preview: no virtual camera, and the call is not left')
    parser.add_argument('--leave_label', action='append', default=[],
                        help='name of the leave button, if Meet is not in English or Spanish')
    add_filter_arguments(parser)
    args = parser.parse_args()

    capture = cv.VideoCapture(args.camera)
    capture.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
    capture.set(cv.CAP_PROP_FRAME_HEIGHT, 720)
    ok, frame = capture.read()
    if not ok:
        raise SystemExit('Cannot read from camera {}'.format(args.camera))
    height, width = frame.shape[:2]

    virtual_camera = None
    if not args.practice:
        try:
            virtual_camera = pyvirtualcam.Camera(width, height, 30, fmt=pyvirtualcam.PixelFormat.BGR)
        except RuntimeError as error:
            raise SystemExit('No virtual camera, install OBS Studio first.\n{}'.format(error))
        print('Select "{}" as the camera in Google Meet'.format(virtual_camera.device))

    kamui = create_filter(args)
    gone_since = None
    while ok:
        now = time.monotonic()
        image, gone = kamui(frame, now)
        if virtual_camera:
            virtual_camera.send(image)
        cv.imshow('Kamui', image)

        if gone and gone_since is None:
            gone_since = now
            if not args.practice:
                if leave_meet(LEAVE_LABELS + args.leave_label):
                    print('Left the call')
                    break
                print('No Meet window with a leave button was found, you are still in the call')

        key = cv.waitKey(1) & 0xFF
        if key in (27, ord('q')):
            break
        if key == ord('r') or (args.practice and gone and now - gone_since > 2):
            kamui.reset()
            gone_since = None
        ok, frame = capture.read()

    capture.release()
    if virtual_camera:
        virtual_camera.close()
    cv.destroyAllWindows()


if __name__ == '__main__':
    main()

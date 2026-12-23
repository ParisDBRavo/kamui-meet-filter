# Kamui filter for Google Meet

Leave a call the way [Obito does](https://www.youtube.com/watch?v=Nd1S0WzY5A0):

1. Raise an arm.
2. Sweep the forearm down over your face in one move, so that it hides your face for a moment.

Either arm works.

You are twisted into a vortex, only your background remains, and the filter
presses "Leave call" for you.

Everything runs on your computer with OpenCV. No video is sent anywhere except to Meet.

## Setup (Windows)

1. Install [Python](https://www.python.org/downloads/) (tested with 3.12).
2. Install [OBS Studio](https://obsproject.com/). It provides the virtual camera
   that Meet connects to. OBS does not have to be running.
3. Download this repository, open PowerShell in its folder, and run:

   ```powershell
   py -m venv .venv
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

## Use

Practise first. This only opens a preview and never leaves a call:

```powershell
.venv\Scripts\python.exe meet_filter.py --practice
```

Then run it for real, and choose "OBS Virtual Camera" in the video settings of Meet:

```powershell
.venv\Scripts\python.exe meet_filter.py
```

| Option | Meaning |
| --- | --- |
| `--camera 1` | use another camera |
| `--sweep 0.4` | ask for a bigger sweep, if the filter triggers by accident (default 0.25) |
| `--duration 3` | slow the effect down |
| `--leave_label "..."` | name of the leave button, if Meet is not in English or Spanish |

In the preview window, `r` brings you back and `q` stops the filter.

## Good to know

- Your whole face has to be visible before the sweep, and your shoulders should be too.
- Anything else that slides down over your face, such as a sweater, can trigger the filter.
- Keep the camera still. The background gets blurry when the camera moves.
- The Meet tab has to be the active tab of its window when you leave.
- Move around a little after starting, so the filter can see what is behind you.
- If you are the host, only you leave. The call is not ended for the others.

## How it works

- `kamui.py` finds the face and the pose, recognises the gesture and draws the effect. It needs only
  OpenCV and NumPy, and runs on its own: `python kamui.py --input video.mp4`.
  That is also a way to try the gesture without a webcam: record it with a phone
- `meet_filter.py` publishes the result as a virtual camera, and presses the leave button
  through Windows UI Automation.

To run the tests, install `pytest` and run `python -m pytest tests`.

## License

[Apache 2.0](LICENSE). The models in `models/` come from
[opencv_zoo](https://github.com/opencv/opencv_zoo) and keep their own licenses:
[MediaPipe Pose](models/LICENSE.mediapipe_pose.txt) (Apache 2.0) and
[YuNet](models/LICENSE.yunet.txt) (MIT).

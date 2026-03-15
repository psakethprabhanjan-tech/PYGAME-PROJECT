# Hand Slicer

This project is now fully Python.

The game runs from `main.py` using `pygame`, `opencv-python`, and the MediaPipe Tasks hand landmarker.

## Install

```powershell
python -m pip install -r requirements.txt
```

If `mediapipe` or `opencv-python` is unavailable on your Python build, the game still runs in mouse slicing mode with `pygame`.

The first webcam run automatically downloads the official hand-landmarker model into `models/`.

## Run

```powershell
python main.py
```

Or on Windows, double-click `play.bat`.

## Controls

- On the start screen, type your name and press `Enter` or click `Start Game`.
- You can also press `Space` to start or restart.
- Slice fruits with your hand if webcam tracking is available.
- If webcam dependencies are missing, hold the left mouse button and swipe to slice.
- Avoid bombs because they reduce your score.
- Press `Esc` to quit.

## Files

- `main.py`: Python game entrypoint
- `leaderboard.json`: created automatically after your first finished round
- `requirements.txt`: Python dependencies

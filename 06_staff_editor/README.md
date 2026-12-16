# Staff Editor — Camera Notation with Pinch

A five-line staff is drawn over your camera image. You pinch notes, rests, dots,
accidentals and the eraser from a palette and place them on the staff, then play
the bar back. The key is fixed to C major and the metre to 4/4. Part of the
Multimediaprogrammierung course, Chapter 06 (MediaPipe), Institut für
Medientechnik, TU Ilmenau.

## Run it

Open a terminal inside the `06_mm_staff_editor` folder and run:

```
uv run 06_staff_editor.py
```

uv creates the environment, installs the dependencies and starts the app. You do
not need to install anything else. If your computer does not have Python 3.11,
uv can install it for you.

Nothing starts by itself. Use **Start Camera** and **Start Audio** when you want
them. The score can be edited without a camera: use the mouse.

## The model

The MediaPipe gesture model is `models/gesture_recognizer.task`. It is committed,
so you should not need to download it. If the file is missing, **Start Camera**
downloads it and shows the progress. Check the file with:

```
sha256sum models/gesture_recognizer.task
```

The result must be `97952348cf6a6a4915c2ea1496b4b37ebabc50cbbf80571435643c455f2b0482`.

## How to play

- The camera shows your hand. Your thumb tip and index tip make the pointer.
- **Pinch** a palette item and **drag** it onto the staff. A green outline shows where
  it would land; a red one means the drop is refused, with the reason in the
  message line.
- Or **click** a palette item to select it (a second click clears it), then **click**
  the staff to place it.
- The dot, the sharp, flat and natural and the eraser act on the note under the
  pointer.
- Pinch the **Play** and **Stop** buttons to hear the score. Use the **+** and **−**
  buttons for the tempo and the number of bars.
- A bar always stays complete. A rest fills any space left over, and a drop that
  does not fit is refused.
- A thumbs up raises the volume one step, a thumbs down lowers it. Gestures are
  ignored while you hold a note.

Use headphones, and check that the default audio output is the one you expect.
On macOS, allow the camera for your terminal when it asks.

## Troubleshooting

- **No camera feed:** another app may be using the camera. Close it and press
  **Start Camera** again.
- **No sound:** press **Start Audio** first. Check the default output device.
- **A drop is refused:** the message says why (for example, no room in this bar or
  outside the range C4 to C6).
- **Model download blocked:** the message gives the URL and the folder. Download the
  file yourself and save it as `models/gesture_recognizer.task`.

## Credits and licence

MediaPipe is by Google and is released under the Apache License 2.0. The licence
text is in `LICENSE`, and the attribution is in `NOTICE`. This project is not
endorsed by Google.

The pinch technique follows the drum kit demo (Demo 3, `06_mm_drum_kit`).

# =============================================================================
# 06_staff_editor.py — Demo 06.[n]: Camera-based staff editor with pinch control
# =============================================================================
# Author   : Renato Fera P.
# LinkedIn : https://www.linkedin.com/in/renato-profeta/
# Course   : Multimediaprogrammierung, Chapter 06 (MediaPipe)
# Institute: Institut für Medientechnik, Technische Universität Ilmenau
# -----------------------------------------------------------------------------
# Run from inside the 06_mm_staff_editor/ folder:
#     uv run 06_staff_editor.py
# uv creates .venv, installs the dependencies from pyproject.toml and starts the
# app. Nothing starts by itself: the camera, the audio and the model are opened
# only when you press the matching button or pinch it.
#
# Fixed:    key C major, time signature 4/4.
#           Tempo and the number of bars are adjustable with + and - buttons.
# Pinch:    thumb tip and index tip. Their midpoint is the pointer. A pinch grabs,
#           a release clicks or drops. The mouse works the same way.
# Palette:  drag an item onto the staff, or click it to select it and then click
#           the staff. Dot, accidentals and the eraser act on the note under the
#           pointer.
# Volume:   a thumbs up raises the volume one step, a thumbs down lowers it.
# =============================================================================

# --- Imports -----------------------------------------------------------------
import functools
import hashlib                    # SHA-256 check of the downloaded model file
import math                       # pi for the phase wrap
import os                         # paths next to this file
import sys                        # entry point and platform check
import time                       # monotonic clock for MediaPipe timestamps
import urllib.request             # model download
from dataclasses import dataclass  # small data holders: Item and Timeline

import cv2                        # camera capture, mirroring, colour conversion
import mediapipe as mp            # MediaPipe framework (Tasks API)
import numpy as np                # block-wise audio arithmetic and landmark maths
import sounddevice as sd          # real-time audio output with a stream callback
from mediapipe.tasks import python as mp_python      # BaseOptions
from mediapipe.tasks.python import vision            # GestureRecognizer
from PySide6.QtCore import QPoint, QPointF, QRectF, QSizeF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontDatabase,
    QImage,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

# --- Constants: paths and model ------------------------------------------------
APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(APP_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "gesture_recognizer.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
             "gesture_recognizer/float16/1/gesture_recognizer.task")
# CONCEPT: a committed binary is only trusted after its checksum matches the known value.
MODEL_SHA256 = "97952348cf6a6a4915c2ea1496b4b37ebabc50cbbf80571435643c455f2b0482"

# --- Constants: camera and gestures -------------------------------------------
CAMERA_INDEX = 0
CAMERA_W, CAMERA_H, CAMERA_FPS = 640, 480, 30
NUM_HANDS = 1
GESTURE_THRESHOLD = 0.6           # minimum score for Thumb_Up / Thumb_Down
GESTURE_COOLDOWN_S = 1.0          # seconds after a volume step before the next one
VOLUME_STEP = 5                   # percent per gesture
VOLUME_DEFAULT = 70               # percent at start

# --- Constants: pinch and pointer ----------------------------------------------
PINCH_CLOSE = 0.35                # ratio below this closes the pinch
PINCH_OPEN = 0.55                 # ratio above this opens it (the gap is hysteresis)
POINTER_ALPHA = 0.4               # exponential smoothing of the pointer
DRAG_PX = 18.0                    # movement that turns a press into a drag

# --- Constants: audio ----------------------------------------------------------
SAMPLE_RATE = 44100               # requested; the opened stream's real rate is used
BLOCK = 512                       # frames per callback block
FADE_S = 0.004                    # fade at each note edge (4 ms), avoids clicks
MAIN_LEVEL = 0.6                  # level before the soft clip
TAU = 2.0 * math.pi
UI_INTERVAL_MS = 33               # UI tick, about 30 Hz

# --- Constants: colours -----------------------------------------------------------
COL_BG = "#0a0a0e"
COL_PANEL = "#12121a"
COL_ACCENT = "#4fc3f7"            # pointer and active elements
COL_WARM = "#ff9800"              # volume slider
COL_GREEN = "#76ff03"             # detected / ok
COL_BAD = "#ff5252"               # refused drop
COL_MUTED = "#6b7280"
COL_STAFF = "#c9d1e0"             # staff lines, readable over the camera
COL_INK = "#f3f4f6"               # notes and rests

# --- Constants: music (fixed key and metre) --------------------------------------
UNITS_PER_BAR = 32                # 1 unit = 1/32 of a whole note; a bar is 32 units
BEAT_UNITS = 8                    # one beat is a quarter note (4/4 fixed)
TEMPO_CHOICES = [60, 72, 80, 90, 100, 120, 140, 160]
DEFAULT_TEMPO = 100
BAR_MIN, BAR_MAX, BAR_DEFAULT = 1, 4, 2
POS_MIN, POS_MAX = -2, 12         # staff positions: C4 (ledger) to C6 (ledger); 0 = bottom line E4
LETTER_SEMI = [0, 2, 4, 5, 7, 9, 11]   # semitones of C D E F G A B above C
ACC_ALT = {"sharp": 1, "flat": -1, "natural": 0}
BEAMABLE = (6, 4, 2)              # dotted eighth, eighth and sixteenth can be beamed
DOTTED = {16: 24, 8: 12, 4: 6}    # plain value -> dotted value (a dotted sixteenth is not used)
REST_VALUES = (32, 24, 16, 12, 8, 6, 4, 2)   # rest lengths used to fill gaps, largest first

# Palette: (id, short symbol, name, kind, argument).
PALETTE = [
    ("n32", "W", "whole", "note", 32),
    ("n16", "H", "half", "note", 16),
    ("n8", "Q", "quarter", "note", 8),
    ("n4", "E", "eighth", "note", 4),
    ("n2", "S", "16th", "note", 2),
    ("r32", "W", "rest", "rest", 32),
    ("r16", "H", "rest", "rest", 16),
    ("r8", "Q", "rest", "rest", 8),
    ("r4", "E", "rest", "rest", 4),
    ("r2", "S", "rest", "rest", 2),
    ("dot", ".", "dot", "dot", None),
    ("sharp", "#", "sharp", "acc", "sharp"),
    ("flat", "b", "flat", "acc", "flat"),
    ("natural", "n", "natural", "acc", "natural"),
    ("erase", "X", "eraser", "erase", None),
]
PALETTE_BY_ID = {entry[0]: entry for entry in PALETTE}
MIN_NOTE_W = 1.8                  # staff spaces: smallest slot for a notehead
MIN_REST_W = 1.5                  # staff spaces: smallest slot for a rest
ACC_SCALE = 0.7                   # accidentals are drawn at 70% of a staff space
STEM_LEN = 3.0                    # stem length in staff spaces (was 3.5)
PALETTE_H = 84                    # palette height: symbols above, names below

# --- Constants: Play and Stop over the camera view (large, so a pinch can reach them) ---
STAGE_BTN_W, STAGE_BTN_H = 132, 56
STAGE_PAD, STAGE_GAP = 16, 12     # distance from the stage corner, and between the buttons
STAGE_BTN_STYLE = f"""
QPushButton {{ background: rgba(18, 18, 26, 170); color: #f3f4f6; border: 2px solid #3a3a4a;
               border-radius: 10px; font-size: 17px; font-weight: bold; }}
QPushButton:hover {{ border-color: {COL_ACCENT}; }}
QPushButton:pressed {{ background: rgba(79, 195, 247, 90); }}
"""

# --- Constants: music font (Bravura, SIL Open Font License, SMuFL standard) -----------
MUSIC_FONT_PATH = os.path.join(APP_DIR, "fonts", "Bravura.otf")
MUSIC_FAMILY = "Bravura"
SMUFL = {
    "gclef": "\ue050", "time4": "\ue084", "dot": "\ue1e7",
    "notehead_whole": "\ue0a2", "notehead_half": "\ue0a3", "notehead_black": "\ue0a4",
    "rest_whole": "\ue4e3", "rest_half": "\ue4e4", "rest_quarter": "\ue4e5",
    "rest_8th": "\ue4e6", "rest_16th": "\ue4e7",
    "acc_flat": "\ue260", "acc_natural": "\ue261", "acc_sharp": "\ue262",
    "flag_8th_up": "\ue240", "flag_8th_down": "\ue241",
    "flag_16th_up": "\ue242", "flag_16th_down": "\ue243",
}

# CONCEPT: the 21 hand landmarks are joined by these pairs, so no legacy drawing module is needed.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
    (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
    (18, 19), (19, 20), (0, 17),
]

# --- Constants: info text ----------------------------------------------------------
INFO_TEXT = (
    "This demo is a staff drawn over your camera image. Notes, rests, dots and "
    "accidentals are taken from the palette at the bottom of the stage and placed on "
    "the staff. The key is C major and the metre is 4/4, so the bars need no key "
    "signature and no time-signature changes.\n\n"
    "Your thumb tip and index tip form the pointer, and a pinch grabs and releases. "
    "A bar always stays complete: rests fill the space, and a drop that does not fit "
    "is refused with a message.\n\n"
    "Thumbs up raises the volume one step, thumbs down lowers it. The mouse does the "
    "same things without a camera.\n\n"
    "MediaPipe (Google, Apache 2.0)."
)


# =============================================================================
# Score model (pure Python: no Qt, no audio, no camera)
# =============================================================================

@dataclass(frozen=True)
class Item:
    # CONCEPT: score items are immutable. Every edit returns a new list, so a refused
    # edit leaves the old score untouched.
    kind: str                     # "note" or "rest"
    dur: int                      # length in units of 1/32 of a whole note
    pos: int | None = None        # staff position (notes only)
    acc: str | None = None        # explicit accidental: "sharp", "flat", "natural" or None


def full_rest():
    # A new bar is one whole rest. In 4/4 that is four quarter beats.
    return [Item("rest", UNITS_PER_BAR)]


def starts_of(items):
    out, t = [], 0
    for it in items:
        out.append(t)
        t += it.dur
    return out


def rests_for(total):
    # CONCEPT: a gap is split into standard rest values. All values are even, so every
    # gap can be filled exactly; the sixteenth (2 units) is the smallest step.
    out = []
    for v in REST_VALUES:
        while total >= v:
            out.append(Item("rest", v))
            total -= v
    return out


def merge_rests(items):
    # Adjacent rests are merged and re-split, so rests do not pile up after erasing.
    out, run = [], 0
    for it in items:
        if it.kind == "rest":
            run += it.dur
        else:
            out.extend(rests_for(run))
            run = 0
            out.append(it)
    out.extend(rests_for(run))
    return out


def index_at(items, u):
    t = 0
    for k, it in enumerate(items):
        if t <= u < t + it.dur:
            return k
        t += it.dur
    return None


def place(items, off, new):
    # CONCEPT: the bar is always complete. A new item replaces the part of a rest it
    # needs, and the rest on either side is split into standard values. If the item
    # does not fit inside the rest, nothing changes.
    starts = starts_of(items)
    for k, it in enumerate(items):
        s = starts[k]
        if s <= off < s + it.dur:
            if it.kind != "rest":
                return None, "a note is already there"
            if off + new.dur > s + it.dur:
                return None, "no room in this bar"
            left = rests_for(off - s)
            right = rests_for(s + it.dur - off - new.dur)
            return items[:k] + left + [new] + right + items[k + 1:], None
    return None, "nothing to place on"


def erase(items, k):
    it = items[k]
    if it.kind != "note":
        return None, "nothing to erase there"
    new = items[:k] + [Item("rest", it.dur)] + items[k + 1:]
    return merge_rests(new), None


def add_dot(items, k):
    # A dot lengthens the note by half and takes that time from the rest after it.
    it = items[k]
    if it.kind != "note":
        return None, "dots go on notes"
    if it.dur not in DOTTED:
        return None, "this note cannot take a dot"
    extra = it.dur // 2
    nxt = items[k + 1] if k + 1 < len(items) else None
    if nxt is None or nxt.kind != "rest" or nxt.dur < extra:
        return None, "no room for a dot"
    note = Item("note", DOTTED[it.dur], it.pos, it.acc)
    return items[:k] + [note] + rests_for(nxt.dur - extra) + items[k + 2:], None


def set_acc(items, k, acc):
    it = items[k]
    if it.kind != "note":
        return None, "accidentals go on notes"
    return items[:k] + [Item("note", it.dur, it.pos, acc)] + items[k + 1:], None


def midi_of(pos, alt):
    # CONCEPT: a staff position is a diatonic step. Counting from C0 in steps of
    # letters (7 per octave), E4 (bottom line) is index 30. Its octave and letter
    # give the MIDI number, and the accidental adds one or minus one semitone.
    octave, letter = divmod(30 + pos, 7)
    return 12 * (octave + 1) + LETTER_SEMI[letter] + alt


def effective_midis(items):
    # CONCEPT: an accidental lasts until the end of the bar for the same staff position.
    # A later note on that position in the same bar keeps the alteration; a natural
    # cancels it. The next bar starts again from the key (here: no alteration).
    carry = {}
    out = []
    for it in items:
        if it.kind != "note":
            out.append(None)
            continue
        if it.acc is not None:
            carry[it.pos] = ACC_ALT[it.acc]
        out.append(midi_of(it.pos, carry.get(it.pos, 0)))
    return out


def apply_tool(items, tool_id, u, pos):
    # One entry point for every palette action. u is the pointer position inside the
    # bar, in units; pos is the staff position under the pointer.
    _, _, _, kind, arg = PALETTE_BY_ID[tool_id]
    if kind in ("note", "rest"):
        d = arg
        if kind == "note":
            if not POS_MIN <= pos <= POS_MAX:
                return None, "outside the playable range C4 to C6"
            new = Item("note", d, pos)
        else:
            new = Item("rest", d)
        off = max(0, int(u // d) * d)     # snap to the grid of the dropped value
        return place(items, off, new)
    k = index_at(items, u)
    if k is None:
        return None, "nothing there"
    if kind == "erase":
        return erase(items, k)
    if kind == "dot":
        return add_dot(items, k)
    if kind == "acc":
        return set_acc(items, k, arg)
    return None, ""


def drop_span(items, tool_id, u):
    # The span of the bar that a tool would change, used to draw the drop highlight.
    _, _, _, kind, arg = PALETTE_BY_ID[tool_id]
    if kind in ("note", "rest"):
        return max(0, int(u // arg) * arg), arg
    k = index_at(items, u)
    if k is None:
        return None
    return starts_of(items)[k], items[k].dur


def beam_groups(items, starts):
    # CONCEPT: automatic beaming. Eighths and sixteenths are grouped within one beat.
    # A rest, a quarter or a longer value, or the start of a new beat ends a group.
    groups, cur = [], []
    for k, it in enumerate(items):
        if it.kind == "note" and it.dur in BEAMABLE:
            if cur and starts[cur[0]] // BEAT_UNITS == starts[k] // BEAT_UNITS:
                cur.append(k)
            else:
                if cur:
                    groups.append(cur)
                cur = [k]
        else:
            if cur:
                groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    return groups


# =============================================================================
# Timeline and sound
# =============================================================================

@dataclass
class Timeline:
    starts: np.ndarray            # note start, in samples since Play
    ends: np.ndarray              # note end, in samples
    freqs: np.ndarray             # frequency of each note in Hz
    total: int                    # length of the score in samples


def midi_to_hz(m):
    # CONCEPT: equal temperament. Each semitone is a factor of 2**(1/12); A4 = MIDI 69 = 440 Hz.
    return 440.0 * 2.0 ** ((m - 69) / 12.0)


def build_timeline(bars, bpm, sr):
    # CONCEPT: the timeline is built on the UI thread, in samples. Start and end are
    # rounded from exact unit positions, so events meet the same sample positions
    # however the audio blocks fall.
    unit_s = 60.0 / bpm / BEAT_UNITS
    st, en, fr = [], [], []
    for bi, items in enumerate(bars):
        g = bi * UNITS_PER_BAR
        for it, m in zip(items, effective_midis(items)):
            if m is not None:
                st.append(round(g * unit_s * sr))
                en.append(round((g + it.dur) * unit_s * sr))
                fr.append(midi_to_hz(m))
            g += it.dur
    total = round(len(bars) * UNITS_PER_BAR * unit_s * sr)
    return Timeline(np.array(st, dtype=np.int64), np.array(en, dtype=np.int64),
                    np.array(fr, dtype=np.float64), total)


class StaffSynth:
    # CONCEPT: the audio callback runs on its own thread with hard deadlines. It only
    # reads plain numbers and one timeline reference, and it never waits on a lock,
    # calls Qt or does I/O. Results for the UI are written into plain attributes that
    # the UI reads on its timer.

    def __init__(self):
        self.stream = None
        self.sr = SAMPLE_RATE
        self.timeline = None
        self.cmd = None           # "play" or "stop", written by the UI, read by the callback
        self.playing = False
        self.pos = 0              # samples since Play
        self.phase = 0.0
        self.gain_target = VOLUME_DEFAULT / 100.0
        self.gain = self.gain_target
        self.peak = 0.0
        self.error = None

    # --- Thread-safe interface (called from the UI thread) ---------------------------
    def set_timeline(self, tl):
        # A single reference assignment: the callback reads the reference once per block.
        self.timeline = tl

    def set_volume(self, fraction):
        self.gain_target = float(fraction)

    def request_play(self):
        self.cmd = "play"

    def request_stop(self):
        self.cmd = "stop"

    def start(self):
        if self.stream is not None:
            return True, f"on ({self.sr} Hz)"
        rates = [SAMPLE_RATE]
        default_rate = _default_output_rate()
        if default_rate and default_rate != SAMPLE_RATE:
            rates.append(default_rate)
        last = ""
        for rate in rates:
            try:
                stream = sd.OutputStream(samplerate=rate, channels=1, dtype="float32",
                                         blocksize=BLOCK, latency="low",
                                         callback=self._callback)
                stream.start()
                self.stream = stream
                self.sr = rate
                self.error = None
                return True, f"on ({rate} Hz)"
            except Exception as exc:          # the device refused this rate; try the next
                last = str(exc)
        return False, f"could not open the output: {last}"

    def stop(self):
        self.playing = False
        self.cmd = None
        self.pos = 0
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None

    # --- Audio callback (audio thread) ----------------------------------------------------
    def _callback(self, outdata, frames, time_info, status):
        try:
            self._render(outdata, frames)
        except Exception as exc:              # never raise inside the callback
            outdata.fill(0)
            self.error = f"audio error: {exc}"

    def _render(self, outdata, frames):
        c = self.cmd
        if c is not None:
            self.cmd = None
            if c == "play":
                self.pos = 0
                self.playing = self.timeline is not None
            elif c == "stop":
                self.playing = False
                self.pos = 0
        tl = self.timeline                    # one read per block
        gain_end = self.gain_target
        gain = np.linspace(self.gain, gain_end, frames)
        self.gain = gain_end
        if not self.playing or tl is None:
            outdata.fill(0)
            self.peak = 0.0
            return
        sr = self.sr
        pos = self.pos
        mask = np.zeros(frames)
        freq = np.zeros(frames)
        edges = []
        i0 = int(np.searchsorted(tl.ends, pos, side="right"))
        i1 = int(np.searchsorted(tl.starts, pos + frames, side="left"))
        for i in range(i0, i1):
            s = int(tl.starts[i]) - pos       # sample index inside this block (may be < 0)
            e = int(tl.ends[i]) - pos
            a, b = max(s, 0), min(e, frames)
            if b <= a:
                continue
            mask[a:b] = 1.0
            freq[a:b] = tl.freqs[i]
            if 0 <= s < frames:
                edges.append(s)
            if 0 < e < frames:
                edges.append(e)
        # CONCEPT: a short fade on each note edge, computed per sample with numpy.
        # The distance to the nearest edge, divided by the fade length, is the envelope.
        env = np.ones(frames)
        if edges:
            fade = max(1, int(FADE_S * sr))
            E = np.array(sorted(set(edges)), dtype=np.float64)
            idx = np.arange(frames, dtype=np.float64)
            j = np.searchsorted(E, idx, side="right")
            li = np.clip(j - 1, 0, len(E) - 1)
            ri = np.clip(j, 0, len(E) - 1)
            d_left = np.where(j > 0, idx - E[li], np.inf)
            d_right = np.where(j < len(E), E[ri] - idx, np.inf)
            env = np.clip(np.minimum(d_left, d_right) / fade, 0.0, 1.0)
        # Phase accumulates sample by sample from the note frequency. Rests add no phase.
        inc = TAU * freq / sr
        ph = self.phase + np.cumsum(inc)
        sig = np.sin(ph)
        self.phase = float(ph[-1]) % TAU
        y = MAIN_LEVEL * mask * env * gain * sig
        y = np.tanh(y)                        # soft clip: stays below full scale
        outdata[:, 0] = y
        self.peak = float(np.max(np.abs(y))) if frames else 0.0
        self.pos = pos + frames
        if self.pos >= tl.total:              # end of the score: back to the start
            self.playing = False
            self.pos = 0


def _default_output_rate():
    try:
        return int(sd.query_devices(kind="output")["default_samplerate"])
    except Exception:
        return None


# =============================================================================
# Model download (background thread, checksum, temporary file)
# =============================================================================

class ModelDownloader(QThread):
    progress = Signal(int)
    done = Signal()
    failed = Signal(str)

    def __init__(self, url, path, sha256):
        super().__init__()
        self.url = url
        self.path = path
        self.sha256 = sha256

    def run(self):
        part = self.path + ".part"              # written to a temporary name first
        try:
            with urllib.request.urlopen(self.url, timeout=30) as resp:
                total = int(resp.headers.get("Content-Length", 0) or 0)
                read = 0
                with open(part, "wb") as f:
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        f.write(chunk)
                        read += len(chunk)
                        if total:
                            self.progress.emit(int(read * 100 / total))
            h = hashlib.sha256()
            with open(part, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 16), b""):
                    h.update(chunk)
            if h.hexdigest() != self.sha256:
                raise ValueError("the checksum does not match")
            os.replace(part, self.path)          # rename only when the file is complete
            self.done.emit()
        except Exception as exc:
            if os.path.exists(part):
                os.remove(part)
            self.failed.emit(
                f"Model download failed ({exc}). Download {self.url} and save it as "
                f"{self.path}.")


# =============================================================================
# Video worker (camera and Gesture Recognizer on a background thread)
# =============================================================================

def _camera_backend():
    # CONCEPT: each platform has its own camera API. DirectShow on Windows and
    # AVFoundation on macOS open the camera more reliably than the default backend.
    if sys.platform.startswith("win"):
        return cv2.CAP_DSHOW
    if sys.platform == "darwin":
        return cv2.CAP_AVFOUNDATION
    return cv2.CAP_ANY


class VideoWorker(QThread):
    # CONCEPT: the worker does no drawing. It emits a frame that owns its data, the
    # hand landmarks and the top gesture. The UI thread makes the QPixmap.
    frame_ready = Signal(object)            # QImage
    hands_ready = Signal(object, object, float)   # points or None, gesture name or None, score
    status = Signal(str)

    def __init__(self):
        super().__init__()
        self._stop_flag = False

    def stop(self):
        self._stop_flag = True

    def run(self):
        self._stop_flag = False
        cap = cv2.VideoCapture(CAMERA_INDEX, _camera_backend())
        if not cap.isOpened():
            self.status.emit("Camera could not be opened")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_H)
        cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
        try:
            # CONCEPT: the Gesture Recognizer is created here, on the worker thread, and
            # is used only from this thread. VIDEO mode needs increasing timestamps.
            options = vision.GestureRecognizerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=NUM_HANDS,
            )
            recognizer = vision.GestureRecognizer.create_from_options(options)
        except Exception as exc:
            self.status.emit(f"Model failed to load: {exc}")
            cap.release()
            return
        last_ts = -1
        try:
            while not self._stop_flag:
                ok, frame = cap.read()
                if not ok:
                    self.msleep(15)
                    continue
                # CONCEPT: mirror before detection, so the displayed hand and the detected
                # hand agree (selfie view). OpenCV delivers BGR; MediaPipe wants RGB.
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w = rgb.shape[:2]
                # copy(): the numpy buffer is reused on the next frame.
                self.frame_ready.emit(QImage(rgb.data, w, h, 3 * w,
                                             QImage.Format.Format_RGB888).copy())
                ts = max(int(time.monotonic() * 1000), last_ts + 1)
                last_ts = ts
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = recognizer.recognize_for_video(image, ts)
                points, gname, gscore = None, None, 0.0
                if result.hand_landmarks:
                    points = [(lm.x, lm.y) for lm in result.hand_landmarks[0]]
                if result.gestures and result.gestures[0]:
                    top = result.gestures[0][0]
                    gname, gscore = top.category_name, float(top.score)
                self.hands_ready.emit(points, gname, gscore)
        except Exception as exc:
            self.status.emit(f"Camera loop stopped: {exc}")
        finally:
            recognizer.close()
            cap.release()


# =============================================================================
# Helpers: geometry of the stage, the cover-crop, pinch
# =============================================================================

def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def cover_rect(w, h, fw, fh):
    # CONCEPT: cover-crop. Scale the frame by the larger ratio so it fills the stage,
    # then centre it; the parts outside the stage are cropped equally on both sides.
    s = max(w / fw, h / fh)
    rw, rh = fw * s, fh * s
    return QRectF((w - rw) / 2.0, (h - rh) / 2.0, rw, rh)


def pinch_ratio(points):
    # CONCEPT: the pinch ratio is the thumb-to-index distance divided by the
    # wrist-to-middle-base distance. Both are measured in pixels, because the
    # normalised x and y axes have different scales.
    def px(i):
        return (points[i][0] * CAMERA_W, points[i][1] * CAMERA_H)
    return dist(px(4), px(8)) / max(dist(px(0), px(9)), 1e-6)


def bar_layout(items, bar_w, ls):
    # CONCEPT: spacing is proportional to duration, but no item gets less room than its
    # glyphs need. Items that are too short for their glyphs are widened; the rest of the
    # bar shrinks to keep the bar width. Returns (unit, x) breakpoints from start to end.
    mins = []
    for it in items:
        if it.kind == "note":
            m = MIN_NOTE_W * ls
            if it.acc is not None:
                m += 0.9 * ls              # room for the accidental on the left
            if it.dur in (6, 12, 24):
                m += 0.8 * ls              # room for the augmentation dot on the right
        else:
            m = MIN_REST_W * ls
        mins.append(m)
    fixed = [False] * len(items)
    while True:
        free_dur = sum(it.dur for it, f in zip(items, fixed) if not f)
        if free_dur == 0:
            break
        fixed_w = sum(m for m, f in zip(mins, fixed) if f)
        k = (bar_w - fixed_w) / free_dur   # pixels per unit for the items that are not widened
        grow = [i for i, (it, m) in enumerate(zip(items, mins)) if not fixed[i] and m > it.dur * k]
        if not grow:
            break
        for i in grow:
            fixed[i] = True
    widths = [m if f else it.dur * k for it, m, f in zip(items, mins, fixed)] if free_dur else mins
    total = sum(widths)
    if total > 0:
        widths = [w * bar_w / total for w in widths]   # too narrow: squeeze, but keep the bar whole
    pts, u, x = [(0, 0.0)], 0, 0.0
    for it, w in zip(items, widths):
        u += it.dur
        x += w
        pts.append((u, x))
    return pts


def _interp(u, pts):
    for (u0, x0), (u1, x1) in zip(pts, pts[1:]):
        if u <= u1:
            return x0 + (x1 - x0) * (u - u0) / (u1 - u0)
    return pts[-1][1]


def _uninterp(x, pts):
    for (u0, x0), (u1, x1) in zip(pts, pts[1:]):
        if x <= x1:
            return u0 + (u1 - u0) * (x - x0) / (x1 - x0)
    return pts[-1][0]


class Geometry:
    # CONCEPT: drawing and hit-testing use the same numbers, so what the student sees is
    # exactly what is hit. Staff positions are diatonic steps: one step is half a staff
    # space, and position 4 is the middle line.

    def __init__(self, w, h, bars):
        self.w = w
        self.h = h
        n_bars = len(bars)
        self.n = n_bars
        self.palette_top = h - PALETTE_H
        self.ls = clamp((self.palette_top - 60) / 9.0, 12.0, 26.0)   # staff space in pixels
        self.y_mid = self.palette_top / 2.0 + 8
        self.staff_l = 20.0
        self.bx0 = header_layout(self.ls, self.staff_l)[2]   # after clef and time signature
        self.bx1 = max(self.bx0 + 40.0, w - 20.0)
        self.bar_w = (self.bx1 - self.bx0) / n_bars
        self.layouts = [bar_layout(items, self.bar_w, self.ls) for items in bars]

    def y_of(self, pos):
        return self.y_mid + (4 - pos) * self.ls / 2.0

    def pos_at(self, y):
        return int(round(4 - (y - self.y_mid) / (self.ls / 2.0)))

    def x_of(self, bi, units):
        return self.bx0 + bi * self.bar_w + _interp(units, self.layouts[bi])

    def units_at(self, x, bi):
        return _uninterp(x - self.bx0 - bi * self.bar_w, self.layouts[bi])

    def bar_rect(self, bi):
        top = self.y_of(POS_MAX) - self.ls
        bottom = self.y_of(POS_MIN) + self.ls
        return QRectF(self.bx0 + bi * self.bar_w, top, self.bar_w, bottom - top)

    def palette_rects(self):
        n = len(PALETTE)
        m = 14.0
        w = (self.w - 2 * m) / n
        return [QRectF(m + i * w + 2, self.palette_top + 8, w - 4, PALETTE_H - 16)
                for i in range(n)]


# =============================================================================
# Painting helpers (module level, so the stage code stays short)
# =============================================================================

def _pen(color, width=1.4):
    pen = QPen(QColor(color))
    pen.setWidthF(width)
    return pen


def draw_ledger(p, g, cx, pos):
    # Ledger lines for notes below the bottom line or above the top line (even positions).
    half = g.ls * 1.1
    lines = []
    if pos < 0:
        lines = list(range(-2, pos - 1, -2))
    elif pos > 8:
        lines = list(range(10, pos + 1, 2))
    p.setPen(_pen(COL_STAFF, 1.4))
    for q in lines:
        y = g.y_of(q)
        p.drawLine(QPointF(cx - half, y), QPointF(cx + half, y))


# =============================================================================
# Music notation: SMuFL glyphs from the Bravura font, drawn with QPainterPath
# =============================================================================
# CONCEPT: Bravura is the reference font of the SMuFL standard, engraved to correct
# proportions. One staff space (the distance between two staff lines) is a quarter of
# the font's em, so every glyph is drawn at four staff spaces. The staff and the
# palette use the same functions, so a palette symbol looks exactly like the note.

def load_music_font():
    # Registers Bravura with Qt. Returns False when the font file is missing.
    if not os.path.exists(MUSIC_FONT_PATH):
        return False
    return QFontDatabase.addApplicationFont(MUSIC_FONT_PATH) != -1


@functools.lru_cache(maxsize=256)
def _glyph_path(codepoint, px):
    # The outline of one glyph with its origin on the baseline. Cached per size.
    font = QFont(MUSIC_FAMILY)
    font.setPixelSize(px)
    path = QPainterPath()
    path.addText(0, 0, font, codepoint)
    return path


def draw_glyph(p, name, x, y, ls, anchor="center", color=COL_INK):
    # "center", "top" or "bottom" put that edge of the glyph's bounding box on (x, y).
    # "origin" puts the glyph's own reference point there (used for clefs and flags).
    path = _glyph_path(SMUFL[name], round(4 * ls))
    r = path.boundingRect()
    if anchor == "origin":
        dx, dy = x, y
    else:
        dx = x - r.center().x()
        dy = {"center": y - r.center().y(), "top": y - r.top(), "bottom": y - r.bottom()}[anchor]
    p.save()
    p.translate(dx, dy)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(QColor(color)))
    p.drawPath(path)
    p.restore()


def header_layout(ls, staff_l):
    # Positions the clef and time signature from their measured outlines, so the
    # time signature always starts after the clef. Returns the clef origin x, the
    # centre x of the time signature, and the x of the first bar line.
    clef_x = staff_l + 6
    clef_w = _glyph_path(SMUFL["gclef"], round(4 * ls)).boundingRect().right()
    time_w = _glyph_path(SMUFL["time4"], round(4 * ls)).boundingRect().width()
    time_x = clef_x + clef_w + 0.6 * ls + time_w / 2.0
    bar_x = time_x + time_w / 2.0 + 0.8 * ls
    return clef_x, time_x, bar_x


def draw_clef(p, g):
    # Treble clef: the spiral of the G clef is centred on the second line (position 2).
    draw_glyph(p, "gclef", header_layout(g.ls, g.staff_l)[0], g.y_of(2), g.ls, "origin", COL_STAFF)


def draw_time_signature(p, g):
    # The metre is 4/4: one numeral on the upper two spaces, one on the lower two.
    cx = header_layout(g.ls, g.staff_l)[1]
    draw_glyph(p, "time4", cx, g.y_of(6), g.ls, "center", COL_STAFF)
    draw_glyph(p, "time4", cx, g.y_of(2), g.ls, "center", COL_STAFF)


def draw_accidental(p, g, cx, y, acc):
    draw_glyph(p, "acc_" + acc, cx, y, g.ls * ACC_SCALE, "center")


def draw_rest(p, g, cx, dur):
    ls = g.ls
    base = {32: 32, 24: 32, 16: 16, 12: 8, 8: 8, 6: 4, 4: 4, 2: 2}[dur]
    if base == 32:                                       # whole rest hangs from the fourth line
        draw_glyph(p, "rest_whole", cx, g.y_of(6), ls, "top")
    elif base == 16:                                     # half rest sits on the middle line
        draw_glyph(p, "rest_half", cx, g.y_of(4), ls, "bottom")
    else:
        name = {8: "rest_quarter", 4: "rest_8th", 2: "rest_16th"}[base]
        draw_glyph(p, name, cx, g.y_of(4), ls, "center")
    if dur in (24, 12, 6):                               # augmentation dot in the space above
        draw_glyph(p, "dot", cx + 1.0 * ls, g.y_of(5), ls, "center")


def draw_note(p, g, cx, y, it, up, stem_end, beamed):
    ls = g.ls
    rx = ls * 0.6
    if it.dur == UNITS_PER_BAR:
        head = "notehead_whole"
    elif it.dur <= 12:
        head = "notehead_black"
    else:
        head = "notehead_half"
    draw_glyph(p, head, cx, y, ls, "center")
    if it.dur != UNITS_PER_BAR:                          # stem, then flags if not beamed
        sx = cx + rx - 0.8 if up else cx - rx + 0.8
        p.setPen(_pen(COL_INK, 1.3))
        p.drawLine(QPointF(sx, y), QPointF(sx, stem_end))
        if not beamed and it.dur in (2, 4, 6):
            side = "up" if up else "down"
            name = ("flag_16th_" if it.dur == 2 else "flag_8th_") + side
            draw_glyph(p, name, sx, stem_end, ls, "origin", COL_INK)
    if it.acc is not None:
        draw_accidental(p, g, cx - rx - ls * 0.7, y, it.acc)
    if it.dur in (24, 12, 6):                            # the dot sits beside the head
        dy = 0.0 if it.pos % 2 else -0.5 * ls
        draw_glyph(p, "dot", cx + rx + 0.9 * ls, y + dy, ls, "center")


class IconGeo:
    # Stand-in for Geometry inside a palette cell: the same y mapping, centred on cy.
    def __init__(self, ls, cy):
        self.ls = ls
        self._cy = cy

    def y_of(self, pos):
        return self._cy + (4 - pos) * self.ls / 2.0


def draw_eraser(p, r):
    # A tilted eraser block with a band, in the warm accent colour.
    c = r.center()
    w, h = r.height() * 0.40, r.height() * 0.26
    p.save()
    p.translate(c)
    p.rotate(-35)
    p.setPen(_pen(COL_INK, 1.2))
    p.setBrush(QBrush(QColor(COL_WARM)))
    p.drawRoundedRect(QRectF(-w / 2, -h / 2, w, h), 3, 3)
    p.drawLine(QPointF(-w * 0.1, -h / 2), QPointF(-w * 0.1, h / 2))
    p.restore()


def draw_palette_icon(p, entry, r):
    # The palette symbol, drawn with the same functions as the staff.
    kind, arg = entry[3], entry[4]
    ls = r.height() / 5.0
    cx, cy = r.center().x(), r.center().y()
    if kind == "note":
        off = 0.0 if arg == UNITS_PER_BAR else 1.2 * ls   # stemmed notes sit lower in the cell
        g = IconGeo(ls, cy + off)
        y = g.y_of(4)
        draw_note(p, g, cx, y, Item("note", arg, 4), True, y - STEM_LEN * ls, False)
    elif kind == "rest":
        draw_rest(p, IconGeo(ls, cy), cx, arg)
    elif kind == "dot":
        draw_glyph(p, "dot", cx, cy, ls, "center")
    elif kind == "acc":
        draw_glyph(p, "acc_" + arg, cx, cy, ls * ACC_SCALE, "center")
    elif kind == "erase":
        draw_eraser(p, r)


def stem_up_for(k, items, beamed):
    # A beamed group chooses one direction from its average position; a single note
    # chooses from its own position. The middle line (4) is the cut-off.
    if k in beamed:
        grp = beamed[k]
        avg = sum(items[i].pos for i in grp) / len(grp)
        return avg < 4
    return items[k].pos < 4


def draw_beam(p, g, bi, items, starts, grp, up, beam_y):
    ls = g.ls
    rx = ls * 0.6
    xs = []
    for k in grp:
        cx = g.x_of(bi, starts[k] + items[k].dur / 2)
        xs.append(cx + rx - 0.8 if up else cx - rx + 0.8)
    thick = ls * 0.5
    top = beam_y if up else beam_y - thick
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(QColor(COL_INK)))
    p.drawRect(QRectF(xs[0], top, xs[-1] - xs[0], thick))
    for a in range(len(grp) - 1):
        if items[grp[a]].dur == 2 and items[grp[a + 1]].dur == 2:   # sixteenths get a second beam
            off = thick * 1.6
            t2 = top + off if up else top - off
            p.drawRect(QRectF(xs[a], t2, xs[a + 1] - xs[a], thick))


def draw_hand(p, stage_pts):
    p.setPen(_pen(COL_ACCENT, 2.0))
    for a, b in HAND_CONNECTIONS:
        p.drawLine(stage_pts[a], stage_pts[b])
    p.setBrush(QBrush(QColor(COL_ACCENT)))
    p.setPen(Qt.PenStyle.NoPen)
    for q in stage_pts:
        p.drawEllipse(q, 3.0, 3.0)


# =============================================================================
# Stage widget: camera background, staff, notes, palette, drop preview
# =============================================================================

class StageWidget(QWidget):
    # The stage paints everything the student sees on the left side, except the
    # pointer (drawn by PointerOverlay) and the Qt buttons of the right column.
    pressed = Signal(object)          # QPointF in stage coordinates
    moved = Signal(object)
    released = Signal(object)
    left = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(640, 480)
        self.setMouseTracking(True)
        self.frame = None
        self.frame_size = (CAMERA_W, CAMERA_H)
        self.bars = [full_rest()]
        self.bar_count = 1
        self.tool = None
        self.hover = None
        self.drop = None
        self.playhead = None
        self.hand = None              # list of normalised (x, y) points, or None
        self.hint = ""
        self.controls = []            # Play and Stop, drawn over the camera view

    def add_controls(self, buttons):
        self.controls = buttons
        for b in buttons:
            b.show()
        self._place_controls()

    def _place_controls(self):
        # Top-right corner, the last button on the far right.
        x = self.width() - STAGE_PAD
        for b in reversed(self.controls):
            x -= b.width()
            b.move(x, STAGE_PAD)
            x -= STAGE_GAP

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._place_controls()

    def geo(self):
        return Geometry(self.width(), self.height(), self.bars)

    def set_score(self, bars):
        self.bars = bars
        self.bar_count = len(bars)
        self.update()

    def set_frame(self, pix):
        self.frame = pix
        if pix is not None:
            self.frame_size = (pix.width(), pix.height())
        self.update()

    def set_hand(self, points):
        self.hand = points

    def map_norm(self, nx, ny):
        # Normalised frame coordinates to stage coordinates, through the cover-crop.
        fw, fh = self.frame_size
        r = cover_rect(self.width(), self.height(), fw, fh)
        return QPointF(r.x() + nx * r.width(), r.y() + ny * r.height())

    # --- Painting -------------------------------------------------------------------
    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        g = self.geo()
        self._paint_background(p)
        p.fillRect(QRectF(g.staff_l - 8, g.y_of(12) - 2 * g.ls, g.w - 2 * g.staff_l + 16,
                          g.palette_top - (g.y_of(12) - 2 * g.ls) - 6), QColor(10, 10, 14, 150))
        self._paint_staff(p, g)
        for bi, items in enumerate(self.bars):
            self._paint_items(p, g, bi, items)
        if self.hand:
            draw_hand(p, [self.map_norm(x, y) for x, y in self.hand])
        self._paint_drop(p, g)
        self._paint_playhead(p, g)
        self._paint_palette(p, g)
        self._paint_hint(p, g)
        p.end()

    def _paint_background(self, p):
        w, h = self.width(), self.height()
        if self.frame is not None:
            r = cover_rect(w, h, *self.frame_size)
            p.drawPixmap(r, self.frame, QRectF(self.frame.rect()))
            p.fillRect(self.rect(), QColor(10, 10, 14, 110))
        else:
            grad = QRadialGradient(QPointF(w / 2.0, h / 2.0), max(w, h) * 0.7)
            grad.setColorAt(0.0, QColor(COL_PANEL))
            grad.setColorAt(1.0, QColor(COL_BG))
            p.fillRect(self.rect(), QBrush(grad))

    def _paint_staff(self, p, g):
        p.setPen(_pen(COL_STAFF, 1.4))
        for pos in (0, 2, 4, 6, 8):
            y = g.y_of(pos)
            p.drawLine(QPointF(g.staff_l, y), QPointF(g.bx1, y))
        top, bottom = g.y_of(8), g.y_of(0)
        for i in range(self.bar_count + 1):
            x = g.bx0 + i * g.bar_w
            width = 3.0 if i in (0, self.bar_count) else 1.4
            p.setPen(_pen(COL_STAFF, width))
            p.drawLine(QPointF(x, top), QPointF(x, bottom))
        draw_clef(p, g)
        draw_time_signature(p, g)

    def _paint_items(self, p, g, bi, items):
        starts = starts_of(items)
        groups = beam_groups(items, starts)
        beamed = {}
        stem_end = {}
        beam_y = {}
        for grp in groups:
            if len(grp) < 2:
                continue
            up = stem_up_for(grp[0], items, {k: grp for k in grp})
            ys = [g.y_of(items[k].pos) for k in grp]
            ylim = min(ys) - g.ls * STEM_LEN if up else max(ys) + g.ls * STEM_LEN
            for k in grp:
                beamed[k] = grp
                stem_end[k] = ylim
            beam_y[tuple(grp)] = (up, ylim)
        for k, it in enumerate(items):
            cx = g.x_of(bi, starts[k] + it.dur / 2)
            if it.kind == "rest":
                draw_rest(p, g, cx, it.dur)
                continue
            y = g.y_of(it.pos)
            draw_ledger(p, g, cx, it.pos)
            up = stem_up_for(k, items, beamed)
            end = stem_end.get(k, y - g.ls * STEM_LEN if up else y + g.ls * STEM_LEN)
            draw_note(p, g, cx, y, it, up, end, k in beamed)
        for grp in groups:
            if len(grp) >= 2:
                up, ylim = beam_y[tuple(grp)]
                draw_beam(p, g, bi, items, starts, grp, up, ylim)

    def _paint_drop(self, p, g):
        d = self.drop
        if not d:
            return
        bi, (off, dur) = d["bi"], d["span"]
        x0, x1 = g.x_of(bi, off), g.x_of(bi, off + dur)
        top, bottom = g.y_of(POS_MAX) - g.ls, g.y_of(POS_MIN) + g.ls
        colour = QColor(COL_GREEN if d["ok"] else COL_BAD)
        fill = QColor(colour)
        fill.setAlpha(55)
        p.setPen(_pen(colour.name(), 2.0))
        p.setBrush(QBrush(fill))
        p.drawRoundedRect(QRectF(x0 + 1, top, x1 - x0 - 2, bottom - top), 6, 6)
        if d["msg"]:
            font = QFont()
            font.setPointSizeF(10)
            p.setFont(font)
            p.setPen(_pen(colour.name()))
            p.drawText(QRectF(g.bx0, top - 24, g.bx1 - g.bx0, 20),
                       Qt.AlignmentFlag.AlignCenter, d["msg"])

    def _paint_playhead(self, p, g):
        if self.playhead is None:
            return
        u = self.playhead
        bi = min(int(u // UNITS_PER_BAR), self.bar_count - 1)
        x = g.x_of(bi, u - bi * UNITS_PER_BAR)
        p.setPen(_pen(COL_ACCENT, 2.2))
        p.drawLine(QPointF(x, g.y_of(POS_MAX) - g.ls), QPointF(x, g.y_of(POS_MIN) + g.ls))

    def _paint_palette(self, p, g):
        font_small = QFont()
        font_small.setPointSizeF(7.5)
        for (entry, r) in zip(PALETTE, g.palette_rects()):
            pid, name = entry[0], entry[2]
            selected = pid == self.tool
            hovered = pid == self.hover
            bg = QColor(18, 18, 26, 235)
            if selected:
                bg = QColor(79, 195, 247, 70)
            border = COL_ACCENT if (selected or hovered) else "#2a2a3a"
            p.setPen(_pen(border, 2.0 if selected else 1.2))
            p.setBrush(QBrush(bg))
            p.drawRoundedRect(r, 8, 8)
            icon = QRectF(r.x(), r.y() + 4, r.width(), r.height() * 0.62)
            label = QRectF(r.x(), r.y() + r.height() * 0.66, r.width(), r.height() * 0.32)
            draw_palette_icon(p, entry, icon)
            p.setFont(font_small)
            p.setPen(_pen(COL_MUTED))
            p.drawText(label, Qt.AlignmentFlag.AlignCenter, name)

    def _paint_hint(self, p, g):
        if not self.hint:
            return
        font = QFont()
        font.setPointSizeF(10)
        p.setFont(font)
        p.setPen(_pen(COL_WARM))
        p.drawText(QRectF(14, g.palette_top - 26, g.w - 28, 20),
                   Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self.hint)

    # --- Mouse: forwarded to the controller in stage coordinates ------------------------
    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.pressed.emit(e.position())

    def mouseMoveEvent(self, e):
        self.moved.emit(e.position())

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.released.emit(e.position())

    def leaveEvent(self, e):
        self.left.emit()


# =============================================================================
# Pointer overlay: a transparent layer over the whole window, for the pointer and
# the names of dragged items and hovered buttons.
# =============================================================================

class PointerOverlay(QWidget):
    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.pointer = None
        self.chip = None
        self.outline = None

    def set_state(self, pointer, chip, outline):
        self.pointer, self.chip, self.outline = pointer, chip, outline
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.outline is not None:
            p.setPen(_pen(COL_ACCENT, 2.0))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(self.outline, 6, 6)
        if self.pointer is not None:
            grad = QRadialGradient(self.pointer, 22)
            grad.setColorAt(0.0, QColor(79, 195, 247, 200))
            grad.setColorAt(1.0, QColor(79, 195, 247, 0))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(grad))
            p.drawEllipse(self.pointer, 22, 22)
            p.setBrush(QBrush(QColor(COL_ACCENT)))
            p.drawEllipse(self.pointer, 4, 4)
            if self.chip:
                r = QRectF(self.pointer.x() + 14, self.pointer.y() - 30, 110, 24)
                p.setPen(_pen(COL_ACCENT, 1.0))
                p.setBrush(QBrush(QColor(18, 18, 26, 230)))
                p.drawRoundedRect(r, 6, 6)
                p.setPen(_pen("#e5e7eb"))
                p.drawText(r, Qt.AlignmentFlag.AlignCenter, self.chip)
        p.end()


# =============================================================================
# Main window: right column, interaction (pinch and mouse), score edits, wiring
# =============================================================================

def mono_font(size, bold=False):
    f = QFont()
    f.setStyleHint(QFont.StyleHint.Monospace)
    f.setPointSizeF(size)
    f.setBold(bold)
    return f


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Multimediaprogrammierung — Chapter 06: MediaPipe — Staff Editor")
        self.setMinimumSize(1200, 760)
        self.resize(1280, 800)
        self.bars = [full_rest() for _ in range(BAR_DEFAULT)]
        self.tempo_idx = TEMPO_CHOICES.index(DEFAULT_TEMPO)
        self.tool = None                  # palette id selected by a click
        self.grab = None                  # the one active grab (see on_press)
        self.hand_present = False
        self.hand_pt = None               # smoothed pinch pointer, window coordinates
        self.mouse_pt = None
        self.pinched = False
        self.gesture_prev = None
        self.last_step = -1e9
        self.worker = None
        self.downloader = None
        self.buttons = []                 # every button a pinch can click
        self.synth = StaffSynth()
        self._build_ui()
        self.overlay = PointerOverlay(self)
        self.overlay.setGeometry(self.rect())
        self.overlay.raise_()
        self.stage.set_score(self.bars)
        self._score_changed()
        self.ui_timer = QTimer(self)
        self.ui_timer.timeout.connect(self._tick)
        self.ui_timer.start(UI_INTERVAL_MS)

    # --- Building the window ----------------------------------------------------------
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)

        self.stage = StageWidget()
        self.play_btn = self._stage_button("▶  Play", self._play)
        self.stop_btn = self._stage_button("■  Stop", self._stop_play)
        self.stage.add_controls([self.play_btn, self.stop_btn])
        self.stage.pressed.connect(self._mouse_press)
        self.stage.moved.connect(self._mouse_move)
        self.stage.released.connect(self._mouse_release)
        self.stage.left.connect(self._mouse_left)
        root.addWidget(self.stage, 1)

        column = QWidget()
        col = QVBoxLayout(column)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(10)

        title = QLabel("Staff Editor")
        title.setObjectName("title")
        sub = QLabel("Pinch notes from the palette and drop them on the staff.")
        sub.setWordWrap(True)
        author = QLabel("Demo by Renato Fera P. · TU Ilmenau AMS")
        author.setObjectName("muted")
        col.addWidget(title)
        col.addWidget(sub)
        col.addWidget(author)

        col.addWidget(self._section("Camera"))
        self.cam_status = QLabel("Camera: off")
        row = QHBoxLayout()
        row.addWidget(self._button("Start Camera", self._start_camera))
        row.addWidget(self._button("Stop Camera", self._stop_camera))
        col.addWidget(self.cam_status)
        col.addLayout(row)

        col.addWidget(self._section("Audio"))
        self.audio_status = QLabel("Audio: off")
        col.addWidget(self.audio_status)

        col.addWidget(self._section("Score: key C major, 4/4"))
        row = QHBoxLayout()
        row.addWidget(QLabel("Tempo"))
        row.addWidget(self._button("−", lambda: self._tempo_step(-1)))
        self.lbl_tempo = QLabel("")
        self.lbl_tempo.setFont(mono_font(11))
        self.lbl_tempo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        row.addWidget(self.lbl_tempo, 1)
        row.addWidget(self._button("+", lambda: self._tempo_step(1)))
        col.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel("Bars"))
        row.addWidget(self._button("−", lambda: self._bars_step(-1)))
        self.lbl_bars = QLabel("")
        self.lbl_bars.setFont(mono_font(11))
        self.lbl_bars.setAlignment(Qt.AlignmentFlag.AlignCenter)
        row.addWidget(self.lbl_bars, 1)
        row.addWidget(self._button("+", lambda: self._bars_step(1)))
        col.addLayout(row)
        col.addWidget(self._button("Clear score", self._clear_score))

        col.addWidget(self._section("Transport"))
        self.lbl_pos = QLabel("Stopped")
        self.lbl_pos.setFont(mono_font(11))
        col.addWidget(self.lbl_pos)

        col.addWidget(self._section("Volume"))
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 100)
        self.slider.setValue(VOLUME_DEFAULT)
        self.slider.valueChanged.connect(self._set_volume)
        self.vol_lbl = QLabel("")
        self.vol_lbl.setFont(mono_font(11))
        self.meter = QProgressBar()
        self.meter.setRange(0, 100)
        self.meter.setTextVisible(False)
        col.addWidget(self.slider)
        col.addWidget(self.vol_lbl)
        col.addWidget(self.meter)

        self.msg = QLabel("")
        self.msg.setWordWrap(True)
        self.msg.setObjectName("message")
        col.addWidget(self.msg)

        info_btn = QToolButton()
        info_btn.setText("About this demo")
        info_btn.setCheckable(True)
        info_btn.setArrowType(Qt.ArrowType.RightArrow)
        info_body = QLabel(INFO_TEXT)
        info_body.setWordWrap(True)
        info_body.setVisible(False)
        info_btn.toggled.connect(lambda on: (info_btn.setArrowType(
            Qt.ArrowType.DownArrow if on else Qt.ArrowType.RightArrow), info_body.setVisible(on)))
        self.buttons.append(info_btn)
        col.addWidget(info_btn)
        col.addWidget(info_body)
        col.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(column)
        scroll.setFixedWidth(356)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        root.addWidget(scroll)

    def _section(self, text):
        lbl = QLabel(text.upper())
        lbl.setObjectName("section")
        return lbl

    def _stage_button(self, text, slot):
        b = QPushButton(text, self.stage)
        b.setFixedSize(STAGE_BTN_W, STAGE_BTN_H)
        b.setStyleSheet(STAGE_BTN_STYLE)
        b.clicked.connect(lambda _=False, f=slot: f())
        self.buttons.append(b)
        return b

    def _button(self, text, slot):
        b = QPushButton(text)
        b.clicked.connect(lambda _=False, f=slot: f())
        self.buttons.append(b)
        return b

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.overlay.setGeometry(self.rect())

    # --- Coordinates ----------------------------------------------------------------------
    def _stage_off(self):
        return QPointF(self.stage.mapTo(self, QPoint(0, 0)))

    def _to_window(self, local):
        off = self._stage_off()
        return QPointF(local.x() + off.x(), local.y() + off.y())

    def _to_local(self, pt):
        off = self._stage_off()
        return QPointF(pt.x() - off.x(), pt.y() - off.y())

    def _win_rect(self, widget):
        return QRectF(QPointF(widget.mapTo(self, QPoint(0, 0))), QSizeF(widget.size()))

    def _pointer(self):
        if self.hand_present and self.hand_pt is not None:
            return self.hand_pt
        return self.mouse_pt

    def _hit(self, pt):
        # CONCEPT: hit-testing on a 2D canvas. Buttons first, then palette items, then
        # the bars of the staff. Returns (kind, payload) or None.
        for b in self.buttons:
            if b.isVisible() and not b.visibleRegion().isEmpty() and self._win_rect(b).contains(pt):
                return ("button", b)
        local = self._to_local(pt)
        g = self.stage.geo()
        for entry, r in zip(PALETTE, g.palette_rects()):
            if r.contains(local):
                return ("palette", entry[0])
        for bi in range(self.stage.bar_count):
            if g.bar_rect(bi).contains(local):
                return ("staff", bi)
        return None

    # --- Interaction: one grab at a time, from the pinch or the mouse --------------------
    def on_press(self, pt, src):
        if self.grab is not None:
            return
        hit = self._hit(pt)
        if hit is None:
            return
        kind, payload = hit
        if kind == "palette":
            self.grab = {"kind": "palette", "id": payload, "start": pt, "drag": False, "src": src}
        elif kind == "button":
            self.grab = {"kind": "button", "widget": payload, "start": pt, "drag": False, "src": src}
        elif kind == "staff" and self.tool is not None:
            self.grab = {"kind": "staff", "start": pt, "drag": False, "src": src}

    def on_move(self, pt, src):
        g = self.grab
        if g is None or g["src"] != src:
            return
        if g["kind"] == "palette" and not g["drag"]:
            dx, dy = pt.x() - g["start"].x(), pt.y() - g["start"].y()
            if math.hypot(dx, dy) > DRAG_PX:
                g["drag"] = True

    def on_release(self, pt, src):
        g = self.grab
        if g is None or g["src"] != src:
            return
        self.grab = None
        hit = self._hit(pt)
        if g["kind"] == "palette":
            if g["drag"]:
                if hit is not None and hit[0] == "staff":
                    self._apply(g["id"], hit[1], pt)
                else:
                    self._say("Drop it on the staff.")
            else:
                # CONCEPT: a click selects a palette item; a second click on the same item
                # clears the selection.
                self.tool = None if self.tool == g["id"] else g["id"]
                self._say("")
        elif g["kind"] == "button":
            if hit is not None and hit[0] == "button" and hit[1] is g["widget"]:
                hit[1].click()
        elif g["kind"] == "staff":
            if hit is not None and hit[0] == "staff":
                self._apply(self.tool, hit[1], pt)

    def _apply(self, tool_id, bi, pt):
        if tool_id is None:
            return
        local = self._to_local(pt)
        g = self.stage.geo()
        items = self.bars[bi]
        u = g.units_at(local.x(), bi)
        pos = g.pos_at(local.y())
        new, msg = apply_tool(items, tool_id, u, pos)
        if new is None:
            self._say(msg)
            return
        self.bars[bi] = new
        self._say("")
        self._score_changed()

    def _drop_preview(self, pointer):
        if pointer is None:
            return None
        g_active = self.grab
        if g_active is not None and g_active["kind"] == "palette" and g_active["drag"]:
            tool_id = g_active["id"]
        else:
            tool_id = self.tool
        if tool_id is None:
            return None
        hit = self._hit(pointer)
        if hit is None or hit[0] != "staff":
            return None
        bi = hit[1]
        local = self._to_local(pointer)
        g = self.stage.geo()
        u = g.units_at(local.x(), bi)
        pos = g.pos_at(local.y())
        items = self.bars[bi]
        span = drop_span(items, tool_id, u)
        if span is None:
            return None
        new, msg = apply_tool(items, tool_id, u, pos)
        return {"bi": bi, "span": span, "ok": new is not None, "msg": msg or ""}

    # --- Mouse forwarding (stage coordinates to window coordinates) -------------------------
    def _mouse_press(self, local):
        pt = self._to_window(local)
        self.mouse_pt = pt
        self.on_press(pt, "mouse")

    def _mouse_move(self, local):
        self.mouse_pt = self._to_window(local)
        self.on_move(self.mouse_pt, "mouse")

    def _mouse_release(self, local):
        pt = self._to_window(local)
        self.mouse_pt = pt
        self.on_release(pt, "mouse")

    def _mouse_left(self):
        self.mouse_pt = None

    # --- Hand data (about 30 Hz, from the video worker) ----------------------------------------
    def _on_frame(self, image):
        if self.worker is not None:
            self.stage.set_frame(QPixmap.fromImage(image))

    def _on_hands(self, points, gname, gscore):
        if self.worker is None:
            return
        now = time.monotonic()
        if points is None:
            last = self.hand_pt
            self.hand_present = False
            self.hand_pt = None
            self.stage.set_hand(None)
            if self.pinched:
                self.pinched = False
                if last is not None:
                    self.on_release(last, "hand")
            self._gesture(None, 0.0, now)
            return
        self.hand_present = True
        was = self.pinched
        ratio = pinch_ratio(points)
        if not was and ratio < PINCH_CLOSE:
            self.pinched = True
        elif was and ratio > PINCH_OPEN:
            self.pinched = False
        # The pointer is the midpoint of the thumb tip and the index tip (mirrored frame).
        mx = (points[4][0] + points[8][0]) / 2.0
        my = (points[4][1] + points[8][1]) / 2.0
        raw = self._to_window(self.stage.map_norm(mx, my))
        if self.hand_pt is None:
            self.hand_pt = raw
        else:
            self.hand_pt = QPointF(
                self.hand_pt.x() + POINTER_ALPHA * (raw.x() - self.hand_pt.x()),
                self.hand_pt.y() + POINTER_ALPHA * (raw.y() - self.hand_pt.y()))
        if self.pinched and not was:
            self.on_press(self.hand_pt, "hand")
        elif was and not self.pinched:
            self.on_release(self.hand_pt, "hand")
        elif self.pinched:
            self.on_move(self.hand_pt, "hand")
        self.stage.set_hand(points)
        self._gesture(gname, gscore, now)

    def _gesture(self, name, score, now):
        # CONCEPT: a gesture fires once when it appears, not on every frame it is held.
        # A cooldown separates steps, and a grab blocks the volume change.
        current = name if (name in ("Thumb_Up", "Thumb_Down") and score >= GESTURE_THRESHOLD) else None
        if (current is not None and current != self.gesture_prev and self.grab is None
                and now - self.last_step >= GESTURE_COOLDOWN_S):
            step = VOLUME_STEP if current == "Thumb_Up" else -VOLUME_STEP
            self.slider.setValue(clamp(self.slider.value() + step, 0, 100))
            self.last_step = now
        self.gesture_prev = current

    # --- Tick: overlay, stage state, readouts (about 30 Hz) --------------------------------------
    def _tick(self):
        pointer = self._pointer()
        hit = self._hit(pointer) if pointer is not None else None
        self.stage.hover = hit[1] if (hit is not None and hit[0] == "palette") else None
        self.stage.tool = self.tool
        self.stage.drop = self._drop_preview(pointer)
        self.stage.playhead = self._playhead()
        self.stage.hint = self._hint()
        chip = None
        if self.grab is not None and self.grab["kind"] == "palette" and self.grab["drag"]:
            chip = PALETTE_BY_ID[self.grab["id"]][2]
        outline = self._win_rect(hit[1]) if (hit is not None and hit[0] == "button") else None
        self.overlay.set_state(pointer, chip, outline)
        self.stage.update()
        self.meter.setValue(min(100, int(self.synth.peak * 100)))
        self._update_position()
        if self.synth.error:
            self._say(self.synth.error)
            self.synth.error = None
        if self.worker is not None and not self.worker.isRunning():
            self._on_worker_finished()

    def _hint(self):
        if self.worker is None:
            base = "Camera off: use the mouse, or press Start Camera"
        elif not self.hand_present:
            base = "Show your hand"
        else:
            base = ""
        if self.tool is not None:
            name = PALETTE_BY_ID[self.tool][2]
            extra = f"Selected: {name}. Click the staff to place it."
            base = f"{base}   ·   {extra}" if base else extra
        return base

    def _playhead(self):
        if not self.synth.playing or self.synth.stream is None:
            return None
        beats = self.synth.pos / self.synth.sr * self._bpm() / 60.0
        return beats * BEAT_UNITS

    def _update_position(self):
        u = self._playhead()
        if u is None:
            self.lbl_pos.setText("Stopped")
            return
        bar = int(u // UNITS_PER_BAR) + 1
        beat = int((u % UNITS_PER_BAR) // BEAT_UNITS) + 1
        self.lbl_pos.setText(f"Bar {bar}, beat {beat}")

    # --- Score edits -----------------------------------------------------------------------
    def _bpm(self):
        return TEMPO_CHOICES[self.tempo_idx]

    def _score_changed(self):
        # The timeline is rebuilt on the UI thread and handed to the audio thread in one step.
        self.stage.set_score(self.bars)
        self.synth.set_timeline(build_timeline(self.bars, self._bpm(), self.synth.sr))
        self.lbl_tempo.setText(f"{self._bpm()} BPM")
        self.lbl_bars.setText(str(len(self.bars)))

    def _tempo_step(self, d):
        self.tempo_idx = int(clamp(self.tempo_idx + d, 0, len(TEMPO_CHOICES) - 1))
        self._score_changed()

    def _bars_step(self, d):
        n = len(self.bars)
        if d > 0 and n < BAR_MAX:
            self.bars.append(full_rest())
        elif d < 0 and n > BAR_MIN:
            if any(it.kind == "note" for it in self.bars[-1]):
                self._say("The last bar has notes. Erase them first.")
                return
            self.bars.pop()
        self._score_changed()

    def _clear_score(self):
        self.bars[:] = [full_rest() for _ in self.bars]
        self._score_changed()
        self._say("Score cleared.")

    def _play(self):
        if self.synth.stream is None:
            self._start_audio()          # opens the output on the first Play
            if self.synth.stream is None:
                return                   # the status line already says why
        self._score_changed()
        self.synth.request_play()

    def _stop_play(self):
        self.synth.request_stop()

    def _set_volume(self, v):
        self.vol_lbl.setText(f"{v} %")
        self.synth.set_volume(v / 100.0)

    # --- Camera, model and audio (only on button press or pinch) -----------------------------
    def _start_camera(self):
        if self.worker is not None:
            return
        if not os.path.exists(MODEL_PATH):
            self._download_model()
            return
        self.worker = VideoWorker()
        self.worker.frame_ready.connect(self._on_frame)
        self.worker.hands_ready.connect(self._on_hands)
        self.worker.status.connect(self._say)
        self.worker.finished.connect(self._on_worker_finished)
        self.worker.start()
        self.cam_status.setText("Camera: on")

    def _download_model(self):
        if self.downloader is not None:
            return
        os.makedirs(MODEL_DIR, exist_ok=True)
        self.cam_status.setText("Downloading the model…")
        self.downloader = ModelDownloader(MODEL_URL, MODEL_PATH, MODEL_SHA256)
        self.downloader.progress.connect(
            lambda pc: self.cam_status.setText(f"Downloading the model: {pc} %"))
        self.downloader.done.connect(self._model_ready)
        self.downloader.failed.connect(self._model_failed)
        self.downloader.start()

    def _model_ready(self):
        d, self.downloader = self.downloader, None
        if d is not None:
            d.wait()
        self._say("Model ready.")
        self._start_camera()

    def _model_failed(self, text):
        d, self.downloader = self.downloader, None
        if d is not None:
            d.wait()
        self.cam_status.setText("Camera: off")
        self._say(text)

    def _stop_camera(self):
        w, self.worker = self.worker, None
        if w is not None:
            w.stop()
            w.wait(3000)
        self.hand_present = False
        self.hand_pt = None
        self.pinched = False
        self.stage.set_frame(None)
        self.stage.set_hand(None)
        if self.grab is not None and self.grab["src"] == "hand":
            self.grab = None
        self.cam_status.setText("Camera: off")

    def _on_worker_finished(self):
        if self.worker is not None and not self.worker.isRunning():
            self._stop_camera()

    def _start_audio(self):
        ok, text = self.synth.start()
        self.audio_status.setText(f"Audio: {text}")
        if ok:
            self._score_changed()

    def _say(self, text):
        self.msg.setText(text)

    # --- Shutdown ---------------------------------------------------------------------------
    def closeEvent(self, event):
        self.ui_timer.stop()
        self._stop_camera()
        self.synth.stop()
        if self.downloader is not None:
            self.downloader.wait()           # a download cannot be cancelled; wait for it
            self.downloader = None
        event.accept()


# =============================================================================
# Style sheet and entry point
# =============================================================================

STYLE = f"""
QMainWindow, QWidget {{ background: {COL_BG}; color: #d1d5db; }}
QLabel#title {{ font-size: 20px; font-weight: bold; color: #e5e7eb; }}
QLabel#muted {{ color: {COL_MUTED}; font-size: 11px; }}
QLabel#section {{ color: {COL_MUTED}; font-size: 11px; letter-spacing: 1px; padding-top: 6px; }}
QLabel#message {{ color: {COL_WARM}; min-height: 18px; }}
QPushButton {{ background: #1b1b27; color: #d1d5db; border: 1px solid #2a2a3a;
               border-radius: 6px; padding: 6px 10px; }}
QPushButton:hover {{ border-color: {COL_ACCENT}; }}
QToolButton {{ color: #9ca3af; border: none; text-align: left; padding: 4px 0; }}
QSlider::groove:horizontal {{ height: 4px; background: #2a2a3a; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {COL_WARM}; width: 14px; margin: -6px 0; border-radius: 7px; }}
QProgressBar {{ background: {COL_PANEL}; border: 1px solid #2a2a3a; height: 8px; border-radius: 4px; }}
QProgressBar::chunk {{ background: {COL_GREEN}; border-radius: 4px; }}
QScrollArea {{ border: none; background: transparent; }}
"""


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(COL_BG))
    palette.setColor(QPalette.ColorRole.WindowText, QColor("#d1d5db"))
    palette.setColor(QPalette.ColorRole.Base, QColor(COL_PANEL))
    palette.setColor(QPalette.ColorRole.Text, QColor("#d1d5db"))
    palette.setColor(QPalette.ColorRole.Button, QColor("#1b1b27"))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor("#d1d5db"))
    app.setPalette(palette)
    app.setStyleSheet(STYLE)
    music_ok = load_music_font()
    window = MainWindow()
    window.show()
    if not music_ok:
        window._say("Music font missing: put Bravura.otf in the fonts folder.")
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())

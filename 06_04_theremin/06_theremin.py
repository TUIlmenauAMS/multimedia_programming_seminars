# =============================================================================
# 06_theremin.py — Demo 06.4: Two-Hand Scale Theremin (revised)
# =============================================================================
# Author   : Renato Fera P.
# LinkedIn : https://www.linkedin.com/in/renato-profeta/
# Course   : Multimediaprogrammierung, Chapter 06 (MediaPipe)
# Institute: Institut für Medientechnik, Technische Universität Ilmenau
# -----------------------------------------------------------------------------
# Run from inside the 06_mm_theremin/ folder:
#     uv run 06_theremin.py
# uv creates .venv, installs the dependencies from pyproject.toml and starts the
# app. Nothing starts by itself: the camera, the audio and the models are opened
# only when you press the matching button or turn on the matching switch.
#
# Pitch hand:   the index fingertip plays the note (left-right, locked to the scale).
# Volume hand:  the palm sets the volume (up-down). Both hands are needed for sound.
# Effects:      Pitch Shift, Harmonizer (original plus shifted note) and Whammy.
#               Every effect works with the camera off, using the sliders.
# Face (opt.):  cheek puff is the whammy pedal; eyebrow lift is a kill switch.
# Voices:       voice 1 and voice 2 each have their own waveform.
# =============================================================================

# --- Imports -----------------------------------------------------------------
import bisect                     # binary search in the sorted list of scale notes
import colorsys                   # hue wheel for the pitch-class colours
import json                       # preset files
import math                       # log2 and log10 for cents and decibels
import os                         # paths next to this file
import random                     # particle drift
import sys                        # application entry point, platform check
import time                       # monotonic clock for MediaPipe timestamps
import urllib.request             # model download
from collections import deque     # ring buffer for the note-history strip
from dataclasses import asdict, dataclass, fields

import cv2                        # camera capture, mirroring, colour conversion
import mediapipe as mp            # MediaPipe framework (Tasks API)
import numpy as np                # block-wise audio maths and landmark arrays
import sounddevice as sd          # real-time audio output with a stream callback
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from PySide6.QtCore import QPointF, QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QPainter,
    QPalette,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

# --- Constants: paths and models ----------------------------------------------
APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(APP_DIR, "models")
PRESET_DIR = os.path.join(APP_DIR, "presets")
LOGO_PATH = os.path.join(os.path.dirname(APP_DIR), "ams_group_tui.png")   # repo root, as in the other demos
HAND_MODEL = os.path.join(MODEL_DIR, "hand_landmarker.task")
FACE_MODEL = os.path.join(MODEL_DIR, "face_landmarker.task")
HAND_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/1/hand_landmarker.task")
FACE_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
            "face_landmarker/float16/1/face_landmarker.task")

# --- Constants: camera and detection -------------------------------------------
CAMERA_INDEX = 0
CAMERA_W, CAMERA_H, CAMERA_FPS = 640, 480, 30
DETECT_CONF = 0.5
SMOOTH_ALPHA = 0.3                # exponential smoothing of the hand positions
PALM_IDX = [0, 5, 9, 13, 17]      # wrist and the four finger bases: a steady palm centre
TIP_IDX = 8                       # index fingertip: the pitch hand plays with this point
DEBOUNCE_FRAMES = 5               # frames a role may be missing before the sound fades
ROLE_TIE_X = 0.05                 # horizontal tie margin for role assignment
FACE_FRESH_S = 0.5                # face data older than this is ignored

# --- Constants: layout (screen coordinates, 0 = left, 1 = right) --------------
# The camera image is mirrored, so "right on screen" is the student's right.
PITCH_AREA_NORMAL = (0.24, 0.94)  # pitch zones, default layout (strip on the left)
STRIP_NORMAL = (0.00, 0.18)       # volume strip, default layout
PITCH_AREA_SWAP = (0.06, 0.76)    # pitch zones, swapped layout (strip on the right)
STRIP_SWAP = (0.82, 1.00)         # volume strip, swapped layout
VOL_TOP, VOL_BOTTOM = 0.15, 0.85  # comfortable vertical range of the volume hand
ZONE_HYSTERESIS = 0.18            # fraction of one zone width (boundary margin)
VOL_DB_MIN = -50.0                # bottom of the volume range (true silence below it)
MAX_FREQ_HZ = 2000.0              # the top note is kept below this frequency
WHAMMY_MARGIN = 0.15              # fraction of one degree before the whammy target moves
KILL_HYST = 0.05                  # eyebrow kill switch: gap between switch-on and switch-off

# --- Constants: audio ----------------------------------------------------------
SAMPLE_RATE = 44100               # requested; the opened stream's real rate is used
BLOCK = 512                       # frames per callback block
TAU_AMP = 0.03                    # seconds: normal amplitude smoothing
TAU_FADE = 0.02                   # seconds: faster fade-out (hand loss, kill switch)
TAU_DEPTH = 0.05                  # seconds: depth ramps for vibrato and tremolo
MAIN_LEVEL = 0.6                  # level of voice 1 before the soft clip
TAU = 2.0 * math.pi
WAVES = ["sine", "triangle", "sawtooth", "square"]

# --- Constants: musical data ---------------------------------------------------
LETTERS = "CDEFGAB"
LETTER_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
ROOT_SPELL = ["C", "D♭", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"]
NAMES_SHARP = ["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"]
NAMES_FLAT = ["C", "D♭", "D", "E♭", "E", "F", "G♭", "G", "A♭", "A", "B♭", "B"]
FLAT_ROOTS = {1, 3, 5, 8, 10}     # keys written with flats (D♭, E♭, F, A♭, B♭)
# Spelling of each pitch class for the scale on screen. Set by set_spelling().
SPELL = list(NAMES_SHARP)

# Each scale is a list of semitone steps between successive degrees (sums to 12).
SCALES = {
    "Major": [2, 2, 1, 2, 2, 2, 1],
    "Natural minor": [2, 1, 2, 2, 1, 2, 2],
    "Harmonic minor": [2, 1, 2, 2, 1, 3, 1],
    "Melodic minor (ascending)": [2, 1, 2, 2, 2, 2, 1],
    "Major pentatonic": [2, 2, 3, 2, 3],
    "Minor pentatonic": [3, 2, 2, 3, 2],
    "Blues": [3, 2, 1, 1, 3, 2],
    "Dorian": [2, 1, 2, 2, 2, 1, 2],
    "Phrygian": [1, 2, 2, 2, 1, 2, 2],
    "Lydian": [2, 2, 2, 1, 2, 2, 1],
    "Mixolydian": [2, 2, 1, 2, 2, 1, 2],
    "Whole tone": [2, 2, 2, 2, 2, 2],
    "Chromatic": [1] * 12,
}
INTERVAL_NAMES = {
    1: "minor second", 2: "major second", 3: "minor third", 4: "major third",
    5: "fourth", 6: "tritone", 7: "fifth", 8: "minor sixth", 9: "major sixth",
    10: "minor seventh", 11: "major seventh", 12: "octave",
}
FACE_KEYS = ["cheekPuff", "browInnerUp", "browOuterUpLeft", "browOuterUpRight"]
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
    (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
    (18, 19), (19, 20), (0, 17),
]

# --- Constants: colours ---------------------------------------------------------
COL_BG = "#0a0a0e"
COL_PANEL = "#12121a"
COL_ACCENT = "#4fc3f7"            # pitch hand and its elements
COL_WARM = "#ff9800"              # volume hand and the volume strip
COL_GREEN = "#76ff03"             # detected / active
COL_FACE = "#a78bfa"              # face values and face bars
COL_MUTED = "#6b7280"

# --- Constants: info text -------------------------------------------------------
INFO_TEXT = (
    "A theremin is an instrument played without touching it. The original senses "
    "your hand distance with two antennas; here the camera does the sensing.\n\n"
    "The index fingertip of the right hand sets the pitch, locked to the chosen scale. "
    "The palm of the left hand sets the volume. Both hands are needed to make sound.\n\n"
    "Effects (one at a time): Pitch Shift moves the note by a scale interval. The "
    "Harmonizer plays the original note and a second voice shifted by the interval. "
    "The Whammy bends the note through the scale.\n\n"
    "With Face Control on, cheek puff is the whammy pedal: the note bends toward the "
    "top of the whammy range as you puff. Without the camera, the pedal slider does "
    "the same. Eyebrow lift is a kill switch: above the threshold, the sound stops.\n\n"
    "Vibrato wobbles the pitch and tremolo wobbles the loudness. Each voice has its own "
    "waveform.\n\nMediaPipe (Google, Apache 2.0)."
)


# =============================================================================
# Musical helpers (pure Python, no audio, no Qt)
# =============================================================================

def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def midi_to_hz(m):
    # CONCEPT: equal temperament. Each semitone is a factor of 2**(1/12); A4 = MIDI 69 = 440 Hz.
    return 440.0 * 2.0 ** ((m - 69) / 12.0)


def scale_pitch_classes(root, scale_name):
    pcs, cur = [], root
    for step in SCALES[scale_name]:
        pcs.append(cur % 12)
        cur += step
    return pcs


def spell_scale(root, scale_name):
    # CONCEPT: note names follow the scale. A seven-note scale is spelled letter by letter
    # (F major gives B♭, not A♯). Other scales use the flat or sharp table of the key.
    pcs = scale_pitch_classes(root, scale_name)
    names = {}
    if len(pcs) == 7:
        start = LETTERS.index(ROOT_SPELL[root][0])
        ok = True
        for i, pc in enumerate(pcs):
            letter = LETTERS[(start + i) % 7]
            acc = (pc - LETTER_PC[letter]) % 12
            if acc == 0:
                names[pc] = letter
            elif acc == 1:
                names[pc] = letter + "♯"
            elif acc == 11:
                names[pc] = letter + "♭"
            else:
                ok = False            # double sharp or flat: use the table instead
                break
        if ok:
            return names
    table = NAMES_FLAT if root in FLAT_ROOTS else NAMES_SHARP
    return {pc: table[pc] for pc in pcs}


def set_spelling(root, scale_name):
    # Every on-screen note name is taken from here, so only the scale's notes are named.
    global SPELL
    names = spell_scale(root, scale_name)
    SPELL = [names.get(pc, NAMES_SHARP[pc]) for pc in range(12)]


def note_name(m):
    m = int(m)
    return f"{SPELL[m % 12]}{m // 12 - 1}"


def pitch_class_colour(pc, alpha=255):
    # CONCEPT: pitch classes repeat every octave, so the same note name gets the same colour
    # in every octave: a 12-step hue wheel.
    r, g, b = colorsys.hsv_to_rgb(pc / 12.0, 0.6, 1.0)
    return QColor(int(r * 255), int(g * 255), int(b * 255), alpha)


def scale_midi_list(root, scale_name):
    # Every MIDI note (0..127) that belongs to the scale: used for scale-step arithmetic.
    pcs = set(scale_pitch_classes(root, scale_name))
    return [m for m in range(128) if m % 12 in pcs]


def zone_notes(root, scale_name, base_octave, octaves):
    # Playable notes: from the root in the base octave up through the chosen number of
    # octaves, including the top root. The base octave is lowered while the top note
    # is above MAX_FREQ_HZ.
    pcs = set(scale_pitch_classes(root, scale_name))
    octave = base_octave
    while True:
        base = 12 * (octave + 1) + root
        top = base + 12 * octaves
        notes = [m for m in range(base, top + 1) if m % 12 in pcs]
        if octave <= 1 or midi_to_hz(notes[-1]) <= MAX_FREQ_HZ:
            return notes
        octave -= 1


def snap_to(zones, m):
    # The scale note nearest to m (used when the scale changes under a held note).
    return float(min(zones, key=lambda z: abs(z - m)))


def steps_semitones(scale_name, steps):
    pattern = SCALES[scale_name]
    return sum(pattern[i % len(pattern)] for i in range(steps))


def interval_label(scale_name, steps):
    # CONCEPT: an interval is stored as scale steps; its name comes from the semitone size,
    # so the same step count can have different names in different scales.
    semis = steps_semitones(scale_name, steps)
    name = INTERVAL_NAMES.get(semis, f"{semis} semitones")
    return f"{name}, {semis} st, {steps} steps"


def shift_steps(all_notes, midi, steps, up):
    # CONCEPT: scale-step arithmetic. A shift is a count of scale degrees, so the result is
    # always a scale note. Clamped to the list ends (never chromatic, never fractional).
    i = bisect.bisect_left(all_notes, round(midi))
    i = clamp(i, 0, len(all_notes) - 1)
    j = i + steps if up else i - steps
    j = clamp(j, 0, len(all_notes) - 1)
    return float(all_notes[j])


def db_to_lin(db):
    return 10.0 ** (db / 20.0)


def volume_fraction(y):
    # CONCEPT: image Y grows downward, so a high hand has a small y. Inverted here.
    return clamp((VOL_BOTTOM - y) / (VOL_BOTTOM - VOL_TOP), 0.0, 1.0)


def eyebrow_value(f):
    # The eyebrow lift: the mean of the three brow shapes from the face model.
    return float(np.mean([f["browInnerUp"], f["browOuterUpLeft"], f["browOuterUpRight"]]))


def dist(p, q):
    return float(np.hypot(p[0] - q[0], p[1] - q[1]))


# =============================================================================
# Settings: every control in one dataclass. Presets store exactly these fields.
# =============================================================================

@dataclass
class Settings:
    root: int = 0
    scale: str = "Major"
    base_octave: int = 3
    octaves: int = 2
    portamento_ms: float = 70.0
    swap: bool = False
    camera_bg: bool = True
    detail: str = "Normal"
    # Voice 1 (main oscillator)
    wave1: str = "sine"
    v1_db: float = 0.0
    v1_attack_ms: float = 20.0
    v1_decay_ms: float = 150.0
    v1_sustain: float = 1.0
    v1_release_ms: float = 200.0
    # Pitch effects: one dropdown and one on/off checkbox beside it
    effect: str = "Pitch Shift"       # Pitch Shift, Harmonizer, Whammy
    fx_on: bool = False               # the checkbox: the selected effect runs
    # Pitch Shift: moves the one note by the interval
    ps_steps: int = 7                 # scale steps
    ps_up: bool = True
    # Harmonizer: voice 1 keeps the note, voice 2 plays it shifted by its own interval
    harm_steps: int = 7
    harm_up: bool = True
    wave2: str = "triangle"
    harm_db: float = -12.0
    attack_ms: float = 20.0
    decay_ms: float = 150.0
    sustain: float = 0.7
    release_ms: float = 200.0
    # Whammy: the pedal. Cheek puff drives it with the face; the slider drives it without
    whammy_range: int = 4
    whammy_amt: int = 0               # pedal position without the face
    whammy_up: bool = True
    # Face: all optional
    face_on: bool = False
    puff_floor: float = 0.05          # cheek puff at rest: the note sits on the original
    puff_max: float = 0.35            # cheek puff at full: the note is at the top of the range
    brow_kill: float = 0.50           # eyebrow lift above this silences the sound
    # Modulation
    vib_on: bool = False
    vib_rate: float = 5.5
    vib_depth: float = 30.0           # cents
    trem_on: bool = False
    trem_rate: float = 5.0
    trem_depth: float = 40.0          # percent
    master: float = 0.5               # conservative: students use headphones


DEFAULTS = Settings()

RANGES = {
    "root": (0, 11), "base_octave": (1, 5), "octaves": (1, 3), "portamento_ms": (0, 300),
    "ps_steps": (1, 12), "harm_steps": (1, 12), "v1_db": (-60, 0), "v1_attack_ms": (1, 500), "v1_decay_ms": (1, 1000), "v1_sustain": (0, 1), "v1_release_ms": (1, 1000), "harm_db": (-60, 0), "attack_ms": (1, 500),
    "decay_ms": (1, 1000), "sustain": (0, 1), "release_ms": (1, 1000),
    "whammy_range": (1, 12), "whammy_amt": (0, 12), "puff_floor": (0, 1), "puff_max": (0, 1),
    "brow_kill": (0, 1), "vib_rate": (2, 10), "vib_depth": (0, 100), "trem_rate": (0.5, 12),
    "trem_depth": (0, 100), "master": (0, 1),
}
CHOICES = {
    "scale": list(SCALES),
    "detail": ["Minimal", "Normal", "High"],
    "effect": ["Pitch Shift", "Harmonizer", "Whammy"],
    "wave1": WAVES,
    "wave2": WAVES,
}


def coerce(name, value, default):
    # Returns (clean value, was_valid). Used for presets and for every UI change.
    if isinstance(default, bool):
        return (value, True) if isinstance(value, bool) else (default, False)
    if isinstance(default, str):
        return (value, True) if value in CHOICES[name] else (default, False)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default, False
    lo, hi = RANGES[name]
    clamped = clamp(float(value), lo, hi)
    if isinstance(default, int):
        return int(round(clamped)), clamped == float(value)
    return clamped, clamped == float(value)


def settings_from_dict(data):
    # CONCEPT: presets are data. Missing or out-of-range values fall back to defaults and are counted.
    values, corrected = {}, 0
    for f in fields(Settings):
        default = getattr(DEFAULTS, f.name)
        if f.name not in data:
            corrected += 1
            continue
        value, ok = coerce(f.name, data[f.name], default)
        if not ok:
            corrected += 1
        values[f.name] = value
    return Settings(**values), corrected


# =============================================================================
# Synth engine: the audio callback runs on its own thread.
# =============================================================================

def approach(cur, target, tau, n, sr):
    # CONCEPT: exponential approach in closed form. The target is constant within a block,
    # so numpy evaluates the whole block at once; no per-sample Python loop.
    if tau <= 1e-6:
        return np.full(n, float(target)), float(target)
    k = np.exp(-np.arange(1, n + 1) / (sr * tau))
    vec = target + (cur - target) * k
    return vec, float(vec[-1])


def wave_shape(p, kind):
    # One oscillator with a chosen waveform. Phase p in [0, 1).
    # These waveforms are not band-limited: high harmonics alias at high pitches.
    if kind == "sine":
        return np.sin(TAU * p)
    if kind == "sawtooth":
        return 2.0 * p - 1.0
    if kind == "square":
        return np.where(p < 0.5, 1.0, -1.0)
    return 4.0 * np.abs(p - 0.5) - 1.0   # triangle


class Envelope:
    # CONCEPT: one ADSR envelope. Attack, decay and sustain while the gate is open, release
    # after it closes. Each voice has its own envelope, so the two never interfere.
    def __init__(self):
        self.gate = False
        self.t = 0.0
        self.base = 0.0
        self.level = 0.0

    def block(self, n, sr, req, a, d, s_lvl, r):
        if self.gate != req:
            # A gate change starts a new stage from the current level, so the envelope never
            # restarts from a non-zero level without an attack.
            self.gate = req
            self.base = self.level
            self.t = 0.0
        t_env = self.t + np.arange(n) / sr
        if self.gate:
            env = np.where(
                t_env < a, self.base + (1.0 - self.base) * t_env / a,
                np.where(t_env < a + d, 1.0 + (s_lvl - 1.0) * (t_env - a) / d, s_lvl))
        else:
            env = self.base * np.clip(1.0 - t_env / r, 0.0, 1.0)
        self.level = float(env[-1])
        t_end = self.t + n / sr
        self.t = t_end
        if self.gate:
            stage = "attack" if t_end < a else "decay" if t_end < a + d else "sustain"
        else:
            stage = "release" if self.level > 1e-4 else "idle"
        return env, stage


class ThereminSynth:
    # CONCEPT: real-time rules. The callback has a hard deadline: no I/O, no printing, no
    # Qt calls, no locks, no exceptions escaping. Targets are plain numbers written by the UI
    # thread and read once per block. Published values flow back the same way.

    def __init__(self):
        self.sr = float(SAMPLE_RATE)
        self.stream = None
        self.error = ""
        # Targets (written by the UI thread)
        self.target_semi = 60.0
        self.target_amp = 0.0
        self.harm_semi = 60.0
        self.harm_level_target = 0.0
        self.harm_gate_req = False
        self.glide_tau = 0.07
        self.attack, self.decay, self.sustain, self.release = 0.02, 0.15, 0.7, 0.2
        self.wave1 = "sine"
        self.wave2 = "triangle"
        self.vib_on, self.vib_rate, self.vib_depth_cents = False, 5.5, 30.0
        self.trem_on, self.trem_rate, self.trem_depth = False, 5.0, 0.4
        self.master = 0.5
        # Persistent state (survives block boundaries)
        self.cur_semi = 60.0
        self.cur_hsemi = 60.0
        self.cur_amp = 0.0
        self.cur_master = 0.5
        self.cur_harm_level = 0.0
        self.cur_vib_depth = 0.0
        self.cur_trem_depth = 0.0
        self.ph_main = 0.0
        self.ph_harm = 0.0
        self.ph_vib = 0.0
        self.ph_trem = 0.0
        self.env1 = Envelope()
        self.env2 = Envelope()
        self.v1_gate_req = False
        self.v1_level_target = 1.0
        self.cur_v1_level = 1.0
        self.v1_attack, self.v1_decay, self.v1_sustain, self.v1_release = 0.02, 0.15, 1.0, 0.2
        # Published for the UI (written once per block, read by the UI timer)
        self.pub_semi = 60.0
        self.pub_freq = midi_to_hz(60)
        self.pub_harm_freq = 0.0
        self.pub_gain = 0.0
        self.pub_peak = 0.0
        self.pub_vib_cents = 0.0
        self.pub_vib_lfo = 0.0
        self.pub_vib_depth = 0.0
        self.pub_trem_lfo = 0.0
        self.pub_trem_depth = 0.0
        self.pub_env_stage = "idle"

    def configure(self, s):
        # Copies plain numbers from the settings. Read by the callback at the next block.
        self.glide_tau = s.portamento_ms / 1000.0 / 3.0   # 3 time constants ≈ 95 % arrived
        self.vib_on = s.vib_on
        self.vib_rate = s.vib_rate
        self.vib_depth_cents = s.vib_depth
        self.trem_on = s.trem_on
        self.trem_rate = s.trem_rate
        self.trem_depth = s.trem_depth / 100.0
        self.master = s.master
        self.wave1 = s.wave1
        self.wave2 = s.wave2
        self.attack = max(s.attack_ms / 1000.0, 1e-3)
        self.decay = max(s.decay_ms / 1000.0, 1e-3)
        self.sustain = s.sustain
        self.release = max(s.release_ms / 1000.0, 1e-3)
        self.v1_level_target = db_to_lin(s.v1_db)
        self.v1_attack = max(s.v1_attack_ms / 1000.0, 1e-3)
        self.v1_decay = max(s.v1_decay_ms / 1000.0, 1e-3)
        self.v1_sustain = s.v1_sustain
        self.v1_release = max(s.v1_release_ms / 1000.0, 1e-3)

    # --- Callback ---------------------------------------------------------------
    def _callback(self, outdata, frames, time_info, status):
        try:
            outdata[:, 0] = self._render(frames).astype(np.float32)
        except Exception as exc:          # never raise inside the callback
            self.error = f"Audio error: {exc}"
            outdata[:, 0] = 0.0

    def _render(self, n):
        sr = self.sr
        t_block = np.arange(1, n + 1) / sr

        # 1. Pitch glide (closed form, in the semitone domain)
        semi, self.cur_semi = approach(self.cur_semi, self.target_semi, self.glide_tau, n, sr)

        # 2. Vibrato: an LFO that changes the frequency before the phase is accumulated
        vib_ph = (self.ph_vib + t_block * self.vib_rate) % 1.0
        self.ph_vib = float(vib_ph[-1])
        lfo_v = np.sin(TAU * vib_ph)
        vdepth_target = self.vib_depth_cents if self.vib_on else 0.0
        vdepth, self.cur_vib_depth = approach(self.cur_vib_depth, vdepth_target, TAU_DEPTH, n, sr)
        cents = vdepth * lfo_v
        freq = 440.0 * 2.0 ** ((semi + cents / 100.0 - 69.0) / 12.0)

        # 3. Voice 1: one oscillator with its own waveform.
        # CONCEPT: phase is accumulated from the instantaneous frequency, so the wave
        # stays continuous when the pitch glides or wobbles.
        ph = (self.ph_main + np.cumsum(freq / sr)) % 1.0
        self.ph_main = float(ph[-1])
        v1_env, _ = self.env1.block(n, sr, self.v1_gate_req, self.v1_attack, self.v1_decay,
                                    self.v1_sustain, self.v1_release)
        v1_lvl, self.cur_v1_level = approach(self.cur_v1_level, self.v1_level_target,
                                             TAU_AMP, n, sr)
        voice1 = wave_shape(ph, self.wave1) * v1_env * v1_lvl

        # 4. Voice 2 (harmonizer): its own phase, pitch, waveform, level and ADSR gate
        env, stage = self.env2.block(n, sr, self.harm_gate_req, self.attack, self.decay,
                                     self.sustain, self.release)


        hsemi, self.cur_hsemi = approach(self.cur_hsemi, self.harm_semi, self.glide_tau, n, sr)
        hfreq = 440.0 * 2.0 ** ((hsemi - 69.0) / 12.0)
        hph = (self.ph_harm + np.cumsum(hfreq / sr)) % 1.0
        self.ph_harm = float(hph[-1])
        lvl, self.cur_harm_level = approach(self.cur_harm_level, self.harm_level_target, TAU_AMP, n, sr)
        voice2 = wave_shape(hph, self.wave2) * env * lvl

        # 5. Tremolo: an LFO on the amplitude, after the voices are summed
        tph = (self.ph_trem + t_block * self.trem_rate) % 1.0
        self.ph_trem = float(tph[-1])
        trem_lfo = 0.5 + 0.5 * np.sin(TAU * tph)
        tdepth_target = self.trem_depth if self.trem_on else 0.0
        tdepth, self.cur_trem_depth = approach(self.cur_trem_depth, tdepth_target, TAU_DEPTH, n, sr)
        trem_gain = 1.0 - tdepth * trem_lfo          # never below 1 - depth, so never negative

        # 6. Volume (the kill switch and hand loss go through target_amp), master, soft clip
        tau_amp = TAU_FADE if self.target_amp < self.cur_amp else TAU_AMP
        amp, self.cur_amp = approach(self.cur_amp, self.target_amp, tau_amp, n, sr)
        master, self.cur_master = approach(self.cur_master, self.master, TAU_AMP, n, sr)
        mix = (MAIN_LEVEL * voice1 + voice2) * trem_gain * amp * master
        out = np.tanh(mix)

        # Publish one set of values per block
        self.pub_semi = float(semi[-1])
        self.pub_freq = float(freq[-1])
        self.pub_harm_freq = float(hfreq[-1])
        self.pub_gain = float((amp * trem_gain * master)[-1])
        self.pub_peak = float(np.max(np.abs(out)))
        self.pub_vib_cents = float(cents[-1])
        self.pub_vib_lfo = float(lfo_v[-1])
        self.pub_vib_depth = float(vdepth[-1])
        self.pub_trem_lfo = float(trem_lfo[-1])
        self.pub_trem_depth = float(tdepth[-1])
        self.pub_env_stage = stage
        return out

    # --- Start and stop (UI thread) ---------------------------------------------
    def start(self):
        if self.stream is not None:
            return True, "Audio already running"
        last_error = ""
        for rate in (SAMPLE_RATE, None):
            try:
                if rate is None:
                    # CONCEPT: if the device refuses 44.1 kHz, use its default rate. All timing
                    # then comes from the actual rate of the opened stream.
                    rate = int(sd.query_devices(kind="output")["default_samplerate"])
                stream = sd.OutputStream(samplerate=rate, channels=1, dtype="float32",
                                         blocksize=BLOCK, latency="low",
                                         callback=self._callback)
                stream.start()
                self.stream = stream
                self.sr = float(stream.samplerate)
                self.error = ""
                return True, f"Audio running at {self.sr:.0f} Hz"
            except Exception as exc:
                last_error = str(exc)
        return False, f"Audio could not start: {last_error}"

    def stop(self):
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None
        self.cur_amp = 0.0


# =============================================================================
# Gesture and face mapping (UI thread). Turns landmarks into synth targets.
# =============================================================================

class GestureMapper:
    # CONCEPT: roles are assigned by screen position, not by MediaPipe's left/right label,
    # because the labels can flip when hands cross or when a hand is partly visible.
    # The labels are used only as a tie-break when the hands are at nearly the same x.
    # CONCEPT: the mapper reads the same Settings object as the window. The window keeps
    # mapper.s pointing at its current settings on every change (see _after_change).

    def __init__(self, synth, settings):
        self.synth = synth
        self.s = settings
        self.face = None              # latest blendshape dict, or None
        self.face_time = 0.0
        self.roles = {}               # role -> landmark array, for drawing the skeletons
        self.prev_pitch = None
        self.prev_vol = None
        self.pitch_sm = None          # smoothed index fingertip (x, y), normalised
        self.vol_sm = None            # smoothed palm centre (x, y), normalised
        self.pitch_miss = 0
        self.vol_miss = 0
        self.zone_k = None            # current zone index (with hysteresis)
        self.zones = []
        self.all_notes = []
        self.n_per_oct = 7
        self.played = 60.0            # the scale note the pitch hand is on
        self.amp = 0.0
        self.killed = False           # eyebrow kill switch is active
        self.wk = 0                   # whammy pedal position (scale steps, with hysteresis)
        self.out = {"played": 60.0, "main": 60.0, "harm": None, "harm_k": None}
        self.rebuild()

    # --- Settings-derived data ----------------------------------------------------
    def rebuild(self):
        s = self.s
        self.zones = zone_notes(s.root, s.scale, s.base_octave, s.octaves)
        self.all_notes = scale_midi_list(s.root, s.scale)
        self.n_per_oct = len(SCALES[s.scale])
        set_spelling(s.root, s.scale)
        self.zone_k = None
        self.played = snap_to(self.zones, self.played)

    def refresh_note(self):
        # CONCEPT: after a scale or range change, the note under the hand is recalculated at
        # once, not at the next hand movement. Without a hand, the nearest scale note is used.
        if self.pitch_sm is not None:
            self.zone_k = self._zone_index(self.pitch_sm[0])
            self.played = float(self.zones[self.zone_k])
        else:
            self.played = snap_to(self.zones, self.played)
        self.recompute()

    def steps(self, n):
        return clamp(n, 1, self.n_per_oct)

    def whammy_range(self):
        return clamp(self.s.whammy_range, 1, self.n_per_oct)

    def pitch_area(self):
        return PITCH_AREA_SWAP if self.s.swap else PITCH_AREA_NORMAL

    def strip(self):
        return STRIP_SWAP if self.s.swap else STRIP_NORMAL

    def reset_tracking(self):
        self.roles = {}
        self.prev_pitch = self.prev_vol = None
        self.pitch_sm = self.vol_sm = None
        self.pitch_miss = self.vol_miss = DEBOUNCE_FRAMES + 1
        self.zone_k = None
        self.recompute()

    # --- Hands -----------------------------------------------------------------------
    def update_hands(self, hands):
        palms, tips, pts, labels = [], [], [], []
        for h in hands[:2]:
            p = h["pts"]
            palms.append(p[PALM_IDX].mean(axis=0))   # palm centre: role assignment, volume
            tips.append(p[TIP_IDX].copy())           # index fingertip: the pitch
            pts.append(p)
            labels.append(h["label"])
        roles = self._assign(palms, labels)
        self.roles = {}
        pitch_raw = vol_raw = None
        for i, role in roles.items():
            self.roles[role] = pts[i]
            if role == "pitch":
                pitch_raw = tips[i]
            else:
                vol_raw = palms[i]
        self.update_raw(pitch_raw, vol_raw)

    def _assign(self, palms, labels):
        # CONCEPT: sticky tracking. Keep the roles while both hands stay tracked by matching
        # each hand to its previous position, so briefly crossing the hands does not swap them.
        if not palms:
            self.prev_pitch = self.prev_vol = None
            return {}
        s0, s1 = self.strip()
        if len(palms) == 1:
            self.prev_pitch = self.prev_vol = None
            inside = s0 <= palms[0][0] <= s1
            return {0: "volume" if inside else "pitch"}
        a, b = palms
        if self.prev_pitch is not None and self.prev_vol is not None:
            keep = dist(a, self.prev_pitch) + dist(b, self.prev_vol)
            crossed = dist(b, self.prev_pitch) + dist(a, self.prev_vol)
            a_is_pitch = keep <= crossed
        else:
            cx = (s0 + s1) / 2.0
            da, db = abs(a[0] - cx), abs(b[0] - cx)
            if abs(da - db) > ROLE_TIE_X:
                a_is_pitch = da > db          # the hand farther from the strip is the pitch hand
            else:
                # Tie-break with the handedness label. The volume hand is the student's left
                # hand by default.
                wanted = "Right" if self.s.swap else "Left"
                a_is_pitch = labels[0] != wanted
        if a_is_pitch:
            self.prev_pitch, self.prev_vol = a, b
            return {0: "pitch", 1: "volume"}
        self.prev_pitch, self.prev_vol = b, a
        return {0: "volume", 1: "pitch"}

    # --- Mouse fallback (camera off only) ---------------------------------------------
    def process_mouse(self, x, y, pressed):
        if pressed:
            raw = np.array([x, y], dtype=float)
            self.update_raw(raw, raw)
        else:
            # Release: both roles go missing at once, so the sound fades out quickly
            self.pitch_sm = self.vol_sm = None
            self.pitch_miss = self.vol_miss = DEBOUNCE_FRAMES + 1
            self.recompute()

    # --- Smoothing, zones and volume ----------------------------------------------------
    def update_raw(self, pitch_raw, vol_raw):
        self.pitch_sm, self.pitch_miss = self._track(self.pitch_sm, pitch_raw, self.pitch_miss)
        self.vol_sm, self.vol_miss = self._track(self.vol_sm, vol_raw, self.vol_miss)
        if self.pitch_sm is not None:
            self.zone_k = self._zone_index(self.pitch_sm[0])
            self.played = float(self.zones[self.zone_k])
        self.recompute()

    def _track(self, sm, raw, miss):
        if raw is not None:
            sm = raw.copy() if sm is None else SMOOTH_ALPHA * raw + (1.0 - SMOOTH_ALPHA) * sm
            return sm, 0
        miss += 1
        if miss > DEBOUNCE_FRAMES:
            sm = None                 # role lost for too long: forget its position
        return sm, miss

    def _zone_index(self, x):
        # CONCEPT: hysteresis. A note changes only after the position has moved past the
        # boundary by a margin, so a hand resting on a boundary does not flicker.
        x0, x1 = self.pitch_area()
        n = len(self.zones)
        u = clamp((x - x0) / (x1 - x0) * n, 0.0, n - 1e-6)
        k = self.zone_k
        if k is None or k >= n:
            return int(u)
        if u < k - ZONE_HYSTERESIS or u > k + 1 + ZONE_HYSTERESIS:
            return int(u)
        return k

    def _volume_amp(self, y):
        # CONCEPT: loudness is logarithmic. Map the height to decibels, then to amplitude.
        t = volume_fraction(y)
        if t <= 0.0:
            return 0.0                # the very bottom of the range is true silence
        return 10.0 ** (VOL_DB_MIN * (1.0 - t) / 20.0)

    # --- Face: whammy pedal and kill switch ------------------------------------------------
    def _pedal_steps(self, fresh):
        # CONCEPT: the whammy pedal. Face on: cheek puff from its rest level (puff floor) to its
        # full level (puff max) moves the note from the original to the top of the range.
        # Face off or camera off: the pedal slider sets the same position.
        s = self.s
        rng = self.whammy_range()
        if fresh:
            puff = self.face["cheekPuff"]
            span = max(s.puff_max - s.puff_floor, 1e-3)
            frac = clamp((puff - s.puff_floor) / span, 0.0, 1.0)
            u = frac * rng
        else:
            u = float(min(s.whammy_amt, rng))
        # The target degree changes only when the value passes its boundary by a margin
        if abs(u - self.wk) > 0.5 + WHAMMY_MARGIN:
            self.wk = int(round(u))
        self.wk = min(self.wk, rng)
        return self.wk

    def _update_kill(self, brow):
        # CONCEPT: the kill switch has two thresholds. It switches on above brow_kill and off
        # below brow_kill minus a small margin, so the sound does not flicker at the threshold.
        if brow is None:
            self.killed = False
        elif brow > self.s.brow_kill + KILL_HYST:
            self.killed = True
        elif brow < self.s.brow_kill - KILL_HYST:
            self.killed = False
        return self.killed

    # --- Targets for the synth -----------------------------------------------------------
    def recompute(self):
        s = self.s
        both = (self.pitch_sm is not None and self.vol_sm is not None
                and self.pitch_miss <= DEBOUNCE_FRAMES and self.vol_miss <= DEBOUNCE_FRAMES)
        fresh = (s.face_on and self.face is not None
                 and (time.monotonic() - self.face_time) < FACE_FRESH_S)
        killed = self._update_kill(eyebrow_value(self.face) if fresh else None)
        self.amp = 0.0 if (not both or killed) else self._volume_amp(self.vol_sm[1])

        played = self.played
        main, harm, harm_level, gate = played, None, 0.0, False
        if s.fx_on and s.effect == "Pitch Shift":
            main = shift_steps(self.all_notes, played, self.steps(s.ps_steps), s.ps_up)
        elif s.fx_on and s.effect == "Harmonizer":
            # The original note stays in voice 1; voice 2 plays the shifted note.
            harm = shift_steps(self.all_notes, played, self.steps(s.harm_steps), s.harm_up)
            harm_level = db_to_lin(s.harm_db)
            gate = both
        elif s.fx_on and s.effect == "Whammy":
            steps = self._pedal_steps(fresh)
            if steps:
                main = shift_steps(self.all_notes, played, steps, s.whammy_up)

        syn = self.synth
        syn.target_semi = main
        syn.target_amp = self.amp
        syn.harm_semi = harm if harm is not None else played
        syn.harm_level_target = harm_level
        syn.harm_gate_req = gate
        syn.v1_gate_req = both
        harm_k = None
        if harm is not None and gate:
            i = bisect.bisect_left(self.zones, harm)
            if i < len(self.zones) and self.zones[i] == harm:
                harm_k = i
        self.out = {"played": played, "main": main,
                    "harm": harm if gate else None, "harm_k": harm_k}


# =============================================================================
# Background threads
# =============================================================================

def camera_backend():
    # CONCEPT: each operating system has its own capture API. OpenCV is told which one to use.
    if sys.platform.startswith("win"):
        return cv2.CAP_DSHOW
    if sys.platform == "darwin":
        return cv2.CAP_AVFOUNDATION
    return cv2.CAP_V4L2


class DownloadWorker(QThread):
    # CONCEPT: downloads run on a background thread, into a .part file that is renamed
    # when complete, so a half-written model is never used.
    progress = Signal(str)
    done = Signal(str)
    failed = Signal(str)

    def __init__(self, url, dest):
        super().__init__()
        self.url = url
        self.dest = dest

    def run(self):
        part = self.dest + ".part"
        name = os.path.basename(self.dest)
        try:
            os.makedirs(os.path.dirname(self.dest), exist_ok=True)

            def hook(block, block_size, total):
                if total > 0:
                    pct = min(100, int(block * block_size * 100 / total))
                    self.progress.emit(f"Downloading {name}: {pct} %")

            urllib.request.urlretrieve(self.url, part, reporthook=hook)
            os.replace(part, self.dest)
            self.done.emit(self.dest)
        except Exception as exc:
            try:
                os.remove(part)
            except OSError:
                pass
            self.failed.emit(f"Download failed: {exc}. URL: {self.url}. "
                             f"Target folder: {MODEL_DIR}")


class VideoWorker(QThread):
    # CONCEPT: the worker owns the camera and both MediaPipe landmarkers. MediaPipe is
    # never called on the UI thread. Frames and results leave the thread through signals.
    frame_ready = Signal(QImage)
    hands_ready = Signal(object)
    face_ready = Signal(object)
    status = Signal(str)

    def __init__(self):
        super().__init__()
        self._stop = False
        self._face_wanted = False

    def set_face(self, on):
        self._face_wanted = bool(on)

    def stop(self):
        self._stop = True
        self.wait()

    def _make_face(self):
        try:
            return vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=FACE_MODEL),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
                output_face_blendshapes=True,
                min_face_detection_confidence=DETECT_CONF,
                min_face_presence_confidence=DETECT_CONF,
                min_tracking_confidence=DETECT_CONF))
        except Exception as exc:
            self._face_wanted = False
            self.status.emit(f"Face model could not be loaded: {exc}")
            return None

    def run(self):
        cap = None
        hand = None
        face = None
        try:
            hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=HAND_MODEL),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=DETECT_CONF,
                min_hand_presence_confidence=DETECT_CONF,
                min_tracking_confidence=DETECT_CONF))
            cap = cv2.VideoCapture(CAMERA_INDEX, camera_backend())
            if not cap.isOpened():
                self.status.emit("Camera could not be opened (check the camera and its permission)")
                return
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_W)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_H)
            cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
            self.status.emit("Camera running")
            last_ts = -1
            while not self._stop:
                if self._face_wanted and face is None:
                    face = self._make_face()
                elif not self._face_wanted and face is not None:
                    face.close()
                    face = None
                    self.face_ready.emit(None)

                ok, frame = cap.read()
                if not ok:
                    self.msleep(10)
                    continue
                # CONCEPT: mirror before detection (selfie view), so the student's right hand
                # appears on the right of the screen. OpenCV gives BGR; MediaPipe and Qt want RGB.
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w = rgb.shape[:2]
                # CONCEPT: QImage crosses threads; copy() gives it its own memory, because the
                # numpy buffer is reused for the next frame. QPixmap is made on the UI thread.
                self.frame_ready.emit(QImage(rgb.data, w, h, 3 * w,
                                             QImage.Format.Format_RGB888).copy())

                # CONCEPT: VIDEO mode needs increasing millisecond timestamps.
                ts = max(int(time.monotonic() * 1000), last_ts + 1)
                last_ts = ts
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                result = hand.detect_for_video(mp_image, ts)
                hands = []
                for lms, cats in zip(result.hand_landmarks, result.handedness):
                    pts = np.array([[p.x, p.y] for p in lms], dtype=float)
                    hands.append({"pts": pts, "label": cats[0].category_name,
                                  "score": cats[0].score})
                self.hands_ready.emit(hands)

                if face is not None:
                    fres = face.detect_for_video(mp_image, ts)
                    values = None
                    if fres.face_blendshapes:
                        scores = {c.category_name: c.score for c in fres.face_blendshapes[0]}
                        values = {k: float(scores.get(k, 0.0)) for k in FACE_KEYS}
                    self.face_ready.emit(values)
        except Exception as exc:
            self.status.emit(f"Video error: {exc}")
        finally:
            if cap is not None:
                cap.release()
            if face is not None:
                face.close()
            if hand is not None:
                hand.close()
            self.status.emit("Camera stopped")


# =============================================================================
# Custom widgets
# =============================================================================

class StageWidget(QWidget):
    # The main picture: camera (dimmed), scale bands, volume strip, skeletons, cursor and particles.
    # CONCEPT: the frame was mirrored before detection, so landmark coordinates map directly
    # onto the stage. Right on screen means higher pitch.
    mouse_changed = Signal(float, float, bool)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(560, 420)
        sp = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        sp.setHeightForWidth(True)            # keep the 4:3 aspect ratio
        self.setSizePolicy(sp)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.frame = None
        self.state = {}
        self.particles = []
        self.mouse_down = False
        self.last_t = time.monotonic()

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, w):
        return int(w * 3 / 4)

    def set_frame(self, pixmap):
        self.frame = pixmap

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        st = self.state
        detail = st.get("detail", "Normal")
        now = time.monotonic()
        dt = min(now - self.last_t, 0.1)
        self.last_t = now

        p.fillRect(self.rect(), QColor(COL_BG))
        if st.get("camera_on") and st.get("camera_bg") and self.frame is not None:
            p.drawPixmap(self.rect(), self.frame)
            p.fillRect(self.rect(), QColor(0, 0, 0, 170))     # dim the camera image

        font = QFont()
        font.setPointSize(9)
        font.setStyleHint(QFont.StyleHint.Monospace)
        p.setFont(font)

        # Scale bands: one per playable note, named with the scale's own spelling
        zones = st.get("zones", [])
        x0, x1 = st.get("pitch_area", PITCH_AREA_NORMAL)
        s0, s1 = st.get("strip", STRIP_NORMAL)
        px0, px1 = x0 * w, x1 * w
        n = max(len(zones), 1)
        bw = (px1 - px0) / n
        active = st.get("active_k")
        amp = st.get("amp", 0.0)
        root = st.get("root", 0)
        for i, m in enumerate(zones):
            rect = QRectF(px0 + i * bw, 0, bw, h)
            p.fillRect(rect, pitch_class_colour(m % 12, 38))
            if active == i and amp > 0:
                p.fillRect(rect, pitch_class_colour(m % 12, int(40 + 150 * min(amp, 1.0))))
            p.setPen(QPen(QColor(255, 255, 255, 30), 1))
            p.drawLine(QPointF(rect.left(), 0), QPointF(rect.left(), h))
            is_root = (m % 12) == root
            p.setPen(pitch_class_colour(m % 12, 255 if is_root else 170))
            p.drawText(QRectF(rect.left(), h - 24, bw, 20), Qt.AlignmentFlag.AlignCenter,
                       note_name(m))

        # Volume strip with level, marker and divider
        sa, sb = s0 * w, s1 * w
        p.fillRect(QRectF(sa, 0, sb - sa, h), QColor(255, 152, 0, 22))
        level = st.get("vol_level", 0.0)
        if level > 0:
            p.fillRect(QRectF(sa, h * (1 - level), sb - sa, h * level), QColor(255, 152, 0, 110))
        divider_x = sb if s0 < 0.5 else sa
        p.setPen(QPen(QColor(COL_WARM), 1))
        p.drawLine(QPointF(divider_x, 0), QPointF(divider_x, h))
        vol_pt = st.get("vol_pt")
        if vol_pt is not None:
            y = vol_pt[1] * h
            p.setPen(QPen(QColor(COL_WARM), 2))
            p.drawLine(QPointF(sa, y), QPointF(sb, y))
        p.setPen(QColor(COL_WARM))
        p.drawText(QRectF(sa, 6, sb - sa, 20), Qt.AlignmentFlag.AlignCenter, "VOLUME")

        # Hand skeletons with role labels
        for role, pts in st.get("roles", {}).items():
            col = QColor(COL_ACCENT) if role == "pitch" else QColor(COL_WARM)
            p.setPen(QPen(QColor(col.red(), col.green(), col.blue(), 150), 2))
            for a, b in HAND_CONNECTIONS:
                p.drawLine(QPointF(pts[a][0] * w, pts[a][1] * h),
                           QPointF(pts[b][0] * w, pts[b][1] * h))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(col)
            for lx, ly in pts:
                p.drawEllipse(QPointF(lx * w, ly * h), 3, 3)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(col)
            p.drawText(QPointF(pts[0][0] * w + 12, pts[0][1] * h + 14), role.upper())

        # Second voice marker (harmonizer), drawn at the position of its note in the zones
        if zones and st.get("harm_semi") is not None:
            xh = px0 + (np.interp(st["harm_semi"], zones, np.arange(n)) + 0.5) * bw
            p.setPen(QPen(QColor(255, 255, 255, 200), 1, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QPointF(xh, h - 60), 10, 10)

        # Pitch cursor (index fingertip), glow and particles
        pitch_pt = st.get("pitch_pt")
        played = st.get("played")
        gain = st.get("gain", 0.0)
        if pitch_pt is not None and played is not None:
            cx, cy = pitch_pt[0] * w, pitch_pt[1] * h
            col = pitch_class_colour(int(round(played)) % 12)
            if detail != "Minimal":
                if gain > 0.01 and len(self.particles) < (400 if detail == "High" else 200):
                    for _ in range(2):
                        self.particles.append({
                            "x": cx + st.get("vib_cents", 0.0) * 0.4, "y": cy,
                            "vx": random.uniform(-0.6, 0.6), "vy": random.uniform(-1.2, -0.3),
                            "life": random.uniform(0.6, 1.0), "col": QColor(col)})
                radii = ((46, 40), (26, 70)) if detail == "High" else ((34, 60),)
                for radius, alpha in radii:
                    glow = QRadialGradient(QPointF(cx, cy), radius)
                    glow.setColorAt(0.0, QColor(col.red(), col.green(), col.blue(), alpha))
                    glow.setColorAt(1.0, QColor(0, 0, 0, 0))
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QBrush(glow))
                    p.drawEllipse(QPointF(cx, cy), radius, radius)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(COL_ACCENT), 2))
            p.drawEllipse(QPointF(cx, cy), 7 + 8 * min(gain, 1.0), 7 + 8 * min(gain, 1.0))

        # Sounding-note marker: slides between bands during portamento and whammy glide
        if zones and st.get("sound_semi") is not None and gain > 0.001:
            xs = px0 + (np.interp(st["sound_semi"], zones, np.arange(n)) + 0.5) * bw
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(col_or(played, 230))
            p.drawRoundedRect(QRectF(xs - bw * 0.3, h - 44, bw * 0.6, 5), 2, 2)

        # Particles: a fixed-size pool, updated once per paint
        alive = []
        for pa in self.particles:
            pa["x"] += pa["vx"] * dt * 60
            pa["y"] += pa["vy"] * dt * 60
            pa["life"] -= dt
            if pa["life"] > 0:
                alive.append(pa)
        self.particles = alive
        p.setPen(Qt.PenStyle.NoPen)
        for pa in self.particles:
            c = QColor(pa["col"])
            c.setAlpha(int(255 * clamp(pa["life"], 0.0, 1.0) * 0.8))
            p.setBrush(c)
            p.drawEllipse(QPointF(pa["x"], pa["y"]), 3, 3)

        # Face bars (violet): live values with their marks
        face = st.get("face")
        if face is not None:
            puff_marks = (st.get("puff_floor", 0.05), st.get("puff_max", 0.35))
            rows = (("PUFF", face.get("cheekPuff", 0.0), puff_marks),
                    ("EYEBROW", eyebrow_value(face), (st.get("brow_kill", 0.5),)))
            for i, (label, value, marks) in enumerate(rows):
                bx, by = w - 170, 40 + i * 22
                p.fillRect(QRectF(bx, by, 160, 16), QColor("#1b1b27"))
                p.fillRect(QRectF(bx, by, 160 * clamp(value, 0.0, 1.0), 16),
                           QColor(167, 139, 250, 150))
                p.setPen(QPen(QColor("#ffffff"), 1))
                for mark in marks:
                    p.drawLine(QPointF(bx + 160 * mark, by), QPointF(bx + 160 * mark, by + 16))
                p.setPen(QColor(COL_FACE))
                p.drawText(QRectF(bx + 4, by, 156, 16), Qt.AlignmentFlag.AlignVCenter,
                           f"{label} {value:.2f}")

        # Hints and the camera-off placeholder
        hint = st.get("hint", "")
        if not st.get("camera_on"):
            p.setPen(QColor(COL_MUTED))
            big = QFont(font)
            big.setPointSize(14)
            p.setFont(big)
            p.drawText(QRectF(0, h * 0.42, w, 40), Qt.AlignmentFlag.AlignCenter, "Camera off")
            p.setFont(font)
        if hint:
            p.setPen(QColor(COL_ACCENT))
            p.drawText(QRectF(0, 34, w, 24), Qt.AlignmentFlag.AlignCenter, hint)
        p.end()

    # Mouse fallback: press and hold while the camera is off
    def _emit_mouse(self, event, pressed):
        pos = event.position()
        x = clamp(pos.x() / max(self.width(), 1), 0.0, 1.0)
        y = clamp(pos.y() / max(self.height(), 1), 0.0, 1.0)
        self.mouse_changed.emit(x, y, pressed)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.state.get("mouse_mode"):
            self.mouse_down = True
            self._emit_mouse(event, True)

    def mouseMoveEvent(self, event):
        if self.mouse_down:
            self._emit_mouse(event, True)

    def mouseReleaseEvent(self, event):
        if self.mouse_down:
            self.mouse_down = False
            self._emit_mouse(event, False)


def col_or(midi, alpha):
    c = pitch_class_colour(int(round(midi)) % 12, alpha)
    return QBrush(c)


class NoteHistory(QWidget):
    # CONCEPT: a ring buffer of recent samples. Glides show as slopes, vibrato as wiggles,
    # tremolo as a pulsing thickness, silence as a gap.
    WINDOW_S = 9.0

    def __init__(self):
        super().__init__()
        self.setFixedHeight(170)
        self.samples = deque(maxlen=900)      # (time, semitone, gain, harmony semitone or None)
        self.zones = []

    def push(self, semi, gain, harm):
        self.samples.append((time.monotonic(), semi, gain, harm))

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor(COL_PANEL))
        now = time.monotonic()
        if not self.samples:
            p.setPen(QColor(COL_MUTED))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                       "Note history: start the audio and play. Your notes appear here over time")
        lo = min(self.zones) - 1 if self.zones else 59
        hi = max(self.zones) + 1 if self.zones else 72

        def ypos(m):
            return h - (m - lo) / (hi - lo) * h

        font = QFont()
        font.setPointSize(8)
        p.setFont(font)
        for m in self.zones:
            p.setPen(QPen(QColor(255, 255, 255, 25), 1))
            p.drawLine(QPointF(0, ypos(m)), QPointF(w, ypos(m)))
            p.setPen(pitch_class_colour(m % 12, 170))
            p.drawText(QPointF(4, ypos(m) - 2), note_name(m))

        prev = None
        for t, semi, gain, harm in self.samples:
            x = w * (1.0 - (now - t) / self.WINDOW_S)
            if x < 0:
                prev = None
                continue
            if gain > 0.005:
                if prev is not None and prev[2] > 0.005:
                    col = pitch_class_colour(int(round(semi)) % 12)
                    p.setPen(QPen(col, 1 + 4 * min(gain, 1.0)))
                    p.drawLine(QPointF(prev[0], ypos(prev[1])), QPointF(x, ypos(semi)))
                if harm is not None:
                    p.setPen(QPen(QColor(229, 231, 235, 170), 1))
                    p.drawPoint(QPointF(x, ypos(harm)))
            prev = (x, semi, gain)
        p.end()


class LFOWidget(QWidget):
    # CONCEPT: the LFO indicator shows the wave the synth is actually using, at its current phase.
    def __init__(self):
        super().__init__()
        self.setFixedHeight(28)
        self.phase = 0.0
        self.depth = 0.0
        self.unipolar = False

    def set_values(self, phase, depth, unipolar=False):
        self.phase = phase
        self.depth = depth
        self.unipolar = unipolar
        self.update()

    def _value(self, theta):
        s = math.sin(TAU * theta)
        return 0.5 + 0.5 * s if self.unipolar else s

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        p.setPen(QPen(QColor(COL_MUTED), 1))
        steps = 60
        for i in range(steps):
            x_a, x_b = w * i / steps, w * (i + 1) / steps
            ya = self._y(i / steps, h)
            yb = self._y((i + 1) / steps, h)
            p.drawLine(QPointF(x_a, ya), QPointF(x_b, yb))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(COL_ACCENT))
        p.drawEllipse(QPointF(self.phase * w, self._y(self.phase, h)), 3.5, 3.5)
        p.end()

    def _y(self, theta, h):
        if self.unipolar:
            return h - 3 - self.depth * self._value(theta) * (h - 6)
        return h / 2 - self.depth * self._value(theta) * (h / 2 - 3)


class BarWidget(QWidget):
    # A live 0..1 bar with white marks (thresholds or calibration points).
    def __init__(self, label, colour):
        super().__init__()
        self.label = label
        self.colour = QColor(colour)
        self.value = 0.0
        self.marks = ()
        self.setFixedHeight(24)

    def set_values(self, value, marks=()):
        self.value = clamp(value, 0.0, 1.0)
        self.marks = tuple(clamp(m, 0.0, 1.0) for m in marks)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        r = self.rect()
        p.fillRect(r, QColor("#1b1b27"))
        p.fillRect(QRectF(0, 0, r.width() * self.value, r.height()),
                   QColor(self.colour.red(), self.colour.green(), self.colour.blue(), 140))
        p.setPen(QPen(QColor("#ffffff"), 1))
        for m in self.marks:
            x = r.width() * m
            p.drawLine(QPointF(x, 0), QPointF(x, r.height()))
        p.setPen(QColor("#e5e7eb"))
        p.drawText(r.adjusted(6, 0, 0, 0),
                   Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                   f"{self.label}  {self.value:.2f}")
        p.end()


# =============================================================================
# Main window
# =============================================================================

STYLE = f"""
QMainWindow, QWidget {{ background: {COL_BG}; color: #d1d5db; font-size: 11px; }}
QLabel {{ background: transparent; }}
QTabWidget::pane {{ border: 1px solid #262633; border-radius: 8px; top: -1px; }}
QTabBar::tab {{ background: #1b1b27; color: #9ca3af; padding: 5px 12px; border-top-left-radius: 6px; border-top-right-radius: 6px; margin-right: 2px; }}
QTabBar::tab:selected {{ background: {COL_PANEL}; color: {COL_ACCENT}; }}
QFrame#panel {{ background: {COL_PANEL}; border: 1px solid #262633; border-radius: 10px; }}
QLabel#panelTitle {{ color: {COL_ACCENT}; font-weight: bold; }}
QLabel#sectionTitle {{ color: #9ca3af; font-weight: bold; margin-top: 6px; }}
QLabel#title {{ color: #f3f4f6; font-size: 16px; font-weight: bold; }}
QLabel#note {{ color: {COL_GREEN}; font-size: 30px; font-weight: bold; }}
QPushButton {{ background: #1b1b27; border: 1px solid #33334a; border-radius: 6px; padding: 6px 10px; }}
QPushButton:hover {{ border-color: {COL_ACCENT}; }}
QComboBox, QSpinBox {{ background: #1b1b27; border: 1px solid #33334a; border-radius: 4px; padding: 3px; }}
QSlider::groove:horizontal {{ height: 4px; background: #2a2a3a; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {COL_ACCENT}; width: 12px; margin: -5px 0; border-radius: 6px; }}
QToolButton {{ background: transparent; color: {COL_ACCENT}; border: none; padding: 2px; }}
QScrollArea {{ border: none; }}
QToolTip {{ background: #1b1b27; color: #e5e7eb; border: 1px solid #33334a; }}
"""


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Multimediaprogrammierung — Chapter 06: MediaPipe — Theremin")
        self.setMinimumSize(1100, 700)
        self.resize(1280, 820)
        self.s = Settings()
        self.synth = ThereminSynth()
        self.mapper = GestureMapper(self.synth, self.s)
        self.worker = None
        self.downloader = None
        self.pending = None
        self.pushers = []
        self._build_ui()
        self._sync_widgets()
        self._after_change("scale")
        self.synth.configure(self.s)

        self.ui_timer = QTimer(self)
        self.ui_timer.timeout.connect(self._tick)
        self.ui_timer.start(16)

    # --- Layout -----------------------------------------------------------------------
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)

        left = QVBoxLayout()
        root.addLayout(left, 1)
        self.stage = StageWidget()
        self.stage.mouse_changed.connect(self._on_mouse)
        left.addWidget(self.stage, 1)
        self.history = NoteHistory()
        left.addWidget(self.history)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(370)
        host = QWidget()
        col = QVBoxLayout(host)
        col.setSpacing(6)
        scroll.setWidget(host)
        # ── Header, always visible above the scrolling controls: logo and text side by side ──
        logo_label = QLabel()
        logo_label.setAlignment(Qt.AlignmentFlag.AlignTop)
        if os.path.exists(LOGO_PATH):
            logo_label.setPixmap(QPixmap(LOGO_PATH).scaledToHeight(
                72, Qt.TransformationMode.SmoothTransformation))
        else:
            logo_label.setText("AMS Group – TU Ilmenau")
            logo_label.setStyleSheet("color: #4f9cf9; font-size: 10px;")
        title = QLabel("Two-Hand Scale Theremin")
        title.setObjectName("title")
        institute = QLabel(
            'Institut für Medientechnik – <a href="https://www.tu-ilmenau.de/universitaet/'
            'fakultaeten/fakultaet-elektrotechnik-und-informationstechnik/profil/'
            'institute-und-fachgebiete/fachgebiet-angewandte-mediensysteme" '
            'style="color:#4f9cf9; text-decoration:none;">AMS Group</a>')
        institute.setOpenExternalLinks(True)
        institute.setStyleSheet("color: #9ca3af; font-size: 11px;")
        university = QLabel("Technische Universität Ilmenau")
        university.setStyleSheet("color: #9ca3af; font-size: 11px;")
        author = QLabel("Renato Fera P.")
        author.setStyleSheet("color: #5a6175; font-size: 10px; letter-spacing: 0.5px;")
        text = QVBoxLayout()
        text.setSpacing(2)
        text.addWidget(title)
        text.addWidget(institute)
        text.addWidget(university)
        text.addWidget(author)
        text.addStretch(1)
        header = QHBoxLayout()
        header.setSpacing(12)
        header.addWidget(logo_label)
        header.addLayout(text, 1)
        right = QVBoxLayout()
        right.setSpacing(8)
        right.addLayout(header)
        right.addWidget(scroll, 1)
        root.addLayout(right)

        col.addWidget(self._status_panel())
        col.addWidget(self._readout_panel())
        tabs = QTabWidget()
        tabs.addTab(self._tab(self._scale_panel()), "Scale")
        tabs.addTab(self._tab(self._effects_panel()), "Effects")
        tabs.addTab(self._tab(self._face_panel()), "Face")
        tabs.addTab(self._tab(self._master_panel(), self._preset_panel(), self._info_panel()),
                    "Setup")
        col.addWidget(tabs, 1)


    def _tab(self, *frames):
        # Each tab is a scroll area as a safety net; the compact layout normally fits.
        host = QWidget()
        lay = QVBoxLayout(host)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(6)
        for f in frames:
            lay.addWidget(f)
        lay.addStretch(1)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setWidget(host)
        return area

    def _panel(self, title):
        frame = QFrame()
        frame.setObjectName("panel")
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(4)
        label = QLabel(title.upper())
        label.setObjectName("panelTitle")
        lay.addWidget(label)
        return frame, lay

    def _group(self, parent_layout):
        # A group of controls that is shown or hidden as one unit (for example, per effect).
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        parent_layout.addWidget(w)
        return w, lay

    def _section(self, lay, text):
        label = QLabel(text)
        label.setObjectName("sectionTitle")
        lay.addWidget(label)

    # --- Widget helpers: each control writes to the settings and reads back on sync ---
    def _add_slider(self, form, field, label, lo, hi, scale=1.0, tip=""):
        w = QSlider(Qt.Orientation.Horizontal)
        w.setRange(round(lo * scale), round(hi * scale))
        w.setToolTip(tip)

        def push(w=w, field=field, scale=scale):
            w.blockSignals(True)
            w.setValue(round(getattr(self.s, field) * scale))
            w.blockSignals(False)

        self.pushers.append(push)
        w.valueChanged.connect(lambda v, field=field, scale=scale: self._set(field, v / scale))
        form.addRow(label, w)
        return w

    def _add_combo(self, form, field, label, items, tip=""):
        w = QComboBox()
        w.setToolTip(tip)
        for text, data in items:
            w.addItem(text, data)

        def push(w=w, field=field):
            w.blockSignals(True)
            w.setCurrentIndex(max(w.findData(getattr(self.s, field)), 0))
            w.blockSignals(False)

        self.pushers.append(push)
        w.currentIndexChanged.connect(lambda _i, w=w, field=field: self._set(field, w.currentData()))
        form.addRow(label, w)
        return w

    def _add_check(self, layout, field, label, tip=""):
        w = QCheckBox(label)
        w.setToolTip(tip)

        def push(w=w, field=field):
            w.blockSignals(True)
            w.setChecked(getattr(self.s, field))
            w.blockSignals(False)

        self.pushers.append(push)
        w.toggled.connect(lambda v, field=field: self._set(field, v))
        layout.addWidget(w)
        return w

    def _add_spin(self, form, field, label, lo, hi, tip=""):
        w = QSpinBox()
        w.setRange(lo, hi)
        w.setToolTip(tip)

        def push(w=w, field=field):
            w.blockSignals(True)
            w.setValue(getattr(self.s, field))
            w.blockSignals(False)

        self.pushers.append(push)
        w.valueChanged.connect(lambda v, field=field: self._set(field, v))
        form.addRow(label, w)
        return w

    def _fill_combo(self, combo, items, selected):
        combo.blockSignals(True)
        combo.clear()
        for text, data in items:
            combo.addItem(text, data)
        combo.setCurrentIndex(max(combo.findData(selected), 0))
        combo.blockSignals(False)

    def _sync_widgets(self):
        for push in self.pushers:
            push()
        self._rebuild_scale_widgets()

    # --- Panels -----------------------------------------------------------------------------
    def _status_panel(self):
        frame, lay = self._panel("Status")
        row = QHBoxLayout()
        self.btn_cam = QPushButton("Start Camera")
        self.btn_cam.setToolTip("Loads the hand model (downloads it only if missing), opens the camera")
        self.btn_cam.clicked.connect(self._toggle_camera)
        self.btn_audio = QPushButton("Start Audio")
        self.btn_audio.setToolTip("Opens the audio output. Does not start the camera")
        self.btn_audio.clicked.connect(self._toggle_audio)
        row.addWidget(self.btn_cam)
        row.addWidget(self.btn_audio)
        lay.addLayout(row)
        self.cam_status = QLabel("Camera: off")
        self.audio_status = QLabel("Audio: off")
        self.face_status = QLabel("Face model: off")
        self.msg = QLabel("")
        self.msg.setWordWrap(True)
        self.msg.setStyleSheet(f"color: {COL_WARM};")
        for w in (self.cam_status, self.audio_status, self.face_status, self.msg):
            lay.addWidget(w)
        self.face_check = self._add_check(lay, "face_on", "Face Control (cheek puff, eyebrows)",
                                          "Runs the Face Landmarker. Downloads its model on first use")
        return frame

    def _readout_panel(self):
        frame, lay = self._panel("Readout")
        self.lbl_note = QLabel("—")
        self.lbl_note.setObjectName("note")
        self.lbl_freq = QLabel("—")
        self.lbl_cents = QLabel("—")
        self.lbl_vol = QLabel("—")
        self.lbl_second = QLabel("—")
        form = QFormLayout()
        form.addRow("Note", self.lbl_note)
        form.addRow("Frequency", self.lbl_freq)
        form.addRow("Deviation", self.lbl_cents)
        form.addRow("Volume", self.lbl_vol)
        form.addRow("Second voice", self.lbl_second)
        lay.addLayout(form)
        return frame

    def _scale_panel(self):
        frame, lay = self._panel("Scale")
        form = QFormLayout()
        self.scale_box = self._add_combo(form, "scale", "Scale",
                                         [(name, name) for name in SCALES],
                                         "The notes the pitch hand can reach")
        self.root_box = self._add_combo(form, "root", "Key",
                                        [(ROOT_SPELL[i], i) for i in range(12)],
                                        "Key of the scale. Note names follow the scale")
        self.base_box = self._add_spin(form, "base_octave", "Base octave", 1, 5,
                                       "The top note is limited to about 2 kHz")
        self.octaves_box = self._add_spin(form, "octaves", "Range (octaves)", 1, 3)
        self._add_slider(form, "portamento_ms", "Portamento (ms)", 0, 300, 1.0,
                         "Glide time between notes")
        lay.addLayout(form)
        self.scale_info = QLabel("")
        self.scale_info.setWordWrap(True)
        self.scale_info.setStyleSheet(f"color: {COL_MUTED};")
        lay.addWidget(self.scale_info)
        self._add_check(lay, "swap", "Swap hand roles (left-handed players)")
        self._add_check(lay, "camera_bg", "Camera background")
        form2 = QFormLayout()
        self._add_combo(form2, "detail", "Visual detail", [(d, d) for d in CHOICES["detail"]])
        lay.addLayout(form2)
        return frame

    def _effects_panel(self):
        frame, lay = self._panel("Effects")
        form = QFormLayout()
        # The effect dropdown with the on/off checkbox beside it, like Vibrato and Tremolo
        self.effect_box = QComboBox()
        self.effect_box.setToolTip("Pitch Shift, Harmonizer or Whammy")
        for e in CHOICES["effect"]:
            self.effect_box.addItem(e, e)

        def push_effect():
            self.effect_box.blockSignals(True)
            self.effect_box.setCurrentIndex(max(self.effect_box.findData(self.s.effect), 0))
            self.effect_box.blockSignals(False)

        self.pushers.append(push_effect)
        self.effect_box.currentIndexChanged.connect(
            lambda _i: self._set("effect", self.effect_box.currentData()))
        self.fx_check = QCheckBox()
        self.fx_check.setToolTip("Turns the selected effect on or off")

        def push_fx():
            self.fx_check.blockSignals(True)
            self.fx_check.setChecked(self.s.fx_on)
            self.fx_check.blockSignals(False)

        self.pushers.append(push_fx)
        self.fx_check.toggled.connect(lambda v: self._set("fx_on", v))
        row = QHBoxLayout()
        row.addWidget(self.fx_check)
        row.addWidget(self.effect_box, 1)
        form.addRow("Effect", row)
        lay.addLayout(form)

        # Voice 1: its own oscillator, always visible
        self._section(lay, "Voice 1 oscillator")
        f1 = QFormLayout()
        self._add_combo(f1, "wave1", "Waveform", [(w, w) for w in WAVES],
                        "The waveform of the main voice")
        self._add_slider(f1, "v1_db", "Level (dB)", -60, 0, 1.0,
                         "Level of the main voice")
        self._add_slider(f1, "v1_attack_ms", "Attack (ms)", 1, 500, 1.0)
        self._add_slider(f1, "v1_decay_ms", "Decay (ms)", 1, 1000, 1.0)
        self._add_slider(f1, "v1_sustain", "Sustain", 0, 1, 100)
        self._add_slider(f1, "v1_release_ms", "Release (ms)", 1, 1000, 1.0)
        lay.addLayout(f1)

        # Pitch Shift: the interval and direction move the one note
        self.g_ps, lay_p = self._group(lay)
        fp = QFormLayout()
        lay_p.addLayout(fp)
        self.ps_interval_box = QComboBox()
        self.ps_interval_box.currentIndexChanged.connect(
            lambda _i: self._set("ps_steps", self.ps_interval_box.currentData()))
        fp.addRow("Interval", self.ps_interval_box)
        self._add_combo(fp, "ps_up", "Direction", [("Up", True), ("Down", False)])

        # Harmonizer: voice 2 is the shifted note, so its interval belongs to voice 2
        self.g_harm, lay_h = self._group(lay)
        self._section(lay_h, "Voice 2 oscillator (harmonizer)")
        fh = QFormLayout()
        lay_h.addLayout(fh)
        self.harm_interval_box = QComboBox()
        self.harm_interval_box.currentIndexChanged.connect(
            lambda _i: self._set("harm_steps", self.harm_interval_box.currentData()))
        fh.addRow("Interval", self.harm_interval_box)
        self._add_combo(fh, "harm_up", "Direction", [("Up", True), ("Down", False)])
        self._add_combo(fh, "wave2", "Waveform", [(w, w) for w in WAVES],
                        "The waveform of the second voice")
        self._add_slider(fh, "harm_db", "Level (dB)", -60, 0, 1.0,
                         "Level of the second voice")
        self._add_slider(fh, "attack_ms", "Attack (ms)", 1, 500, 1.0)
        self._add_slider(fh, "decay_ms", "Decay (ms)", 1, 1000, 1.0)
        self._add_slider(fh, "sustain", "Sustain", 0, 1, 100)
        self._add_slider(fh, "release_ms", "Release (ms)", 1, 1000, 1.0)

        # Whammy: the pedal
        self.g_whammy, lay_w = self._group(lay)
        fw = QFormLayout()
        lay_w.addLayout(fw)
        self.range_box = QComboBox()
        self.range_box.currentIndexChanged.connect(
            lambda _i: self._set("whammy_range", self.range_box.currentData()))
        fw.addRow("Whammy range", self.range_box)
        self._add_combo(fw, "whammy_up", "Whammy direction", [("Up", True), ("Down", False)])
        self.amt_slider = self._add_slider(
            fw, "whammy_amt", "Pedal (no face)", 0, 12, 1.0,
            "Pedal position when the face is not driving it. Cheek puff overrides it")

        # Modulation: always visible
        self._section(lay, "Modulation")
        self._add_check(lay, "vib_on", "Vibrato (pitch)")
        vform = QFormLayout()
        self._add_slider(vform, "vib_rate", "Rate (Hz)", 2, 10, 10)
        self._add_slider(vform, "vib_depth", "Depth (cents)", 0, 100, 1.0)
        lay.addLayout(vform)
        self.vib_lfo = LFOWidget()
        lay.addWidget(self.vib_lfo)

        self._add_check(lay, "trem_on", "Tremolo (loudness)")
        tform = QFormLayout()
        self._add_slider(tform, "trem_rate", "Rate (Hz)", 0.5, 12, 10)
        self._add_slider(tform, "trem_depth", "Depth (%)", 0, 100, 1.0)
        lay.addLayout(tform)
        self.trem_lfo = LFOWidget()
        lay.addWidget(self.trem_lfo)
        return frame

    def _face_panel(self):
        frame, lay = self._panel("Face")
        self.bar_puff = BarWidget("cheek puff: whammy pedal", COL_FACE)
        self.bar_brow = BarWidget("eyebrow lift: kill switch", COL_FACE)
        lay.addWidget(self.bar_puff)
        lay.addWidget(self.bar_brow)
        form = QFormLayout()
        self._add_slider(form, "puff_floor", "Puff at rest", 0, 1, 100,
                         "Puff value where the note sits on the original pitch")
        self._add_slider(form, "puff_max", "Puff full", 0, 1, 100,
                         "Puff value where the note reaches the top of the whammy range")
        self._add_slider(form, "brow_kill", "Eyebrow kill point", 0, 1, 100,
                         "Eyebrow lift above this value silences the sound")
        lay.addLayout(form)
        row = QHBoxLayout()
        rest = QPushButton("Set rest from puff")
        rest.setToolTip("Sets 'Puff at rest' to the current cheek puff value")
        rest.clicked.connect(lambda _c=False: self._calibrate("puff_floor"))
        full = QPushButton("Set full from puff")
        full.setToolTip("Sets 'Puff full' to the current cheek puff value")
        full.clicked.connect(lambda _c=False: self._calibrate("puff_max"))
        row.addWidget(rest)
        row.addWidget(full)
        lay.addLayout(row)
        hint = QLabel("To calibrate: relax your face and press 'Set rest'. Puff as hard as "
                      "comfortable and press 'Set full'. Face Control must be on and the camera running.")
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {COL_MUTED};")
        lay.addWidget(hint)
        reset = QPushButton("Reset face settings")
        reset.clicked.connect(self._reset_face)
        lay.addWidget(reset)
        return frame

    def _master_panel(self):
        frame, lay = self._panel("Master")
        form = QFormLayout()
        self._add_slider(form, "master", "Master volume", 0, 1, 100, "Start low: headphones")
        lay.addLayout(form)
        self.meter = QProgressBar()
        self.meter.setRange(0, 1000)
        self.meter.setTextVisible(False)
        self.meter.setFixedHeight(8)
        lay.addWidget(self.meter)
        return frame

    def _preset_panel(self):
        frame, lay = self._panel("Presets")
        row = QHBoxLayout()
        save = QPushButton("Save preset")
        save.clicked.connect(self._save_preset)
        load = QPushButton("Load preset")
        load.clicked.connect(self._load_preset)
        reset = QPushButton("Reset to defaults")
        reset.clicked.connect(self._reset_all)
        row.addWidget(save)
        row.addWidget(load)
        row.addWidget(reset)
        lay.addLayout(row)
        return frame

    def _info_panel(self):
        frame, lay = self._panel("Info")
        btn = QToolButton()
        btn.setText("Show info ▸")
        btn.setCheckable(True)
        text = QLabel(INFO_TEXT)
        text.setWordWrap(True)
        text.setVisible(False)

        def toggle(on):
            text.setVisible(on)
            btn.setText("Hide info ▾" if on else "Show info ▸")

        btn.toggled.connect(toggle)
        lay.addWidget(btn)
        lay.addWidget(text)
        return frame

    # --- Settings changes -------------------------------------------------------------------
    def _set(self, field, value):
        v, _ = coerce(field, value, getattr(DEFAULTS, field))
        setattr(self.s, field, v)
        self._after_change(field)

    def _after_change(self, field):
        # The mapper must always read the window's current settings object.
        self.mapper.s = self.s
        if field in ("scale", "root", "base_octave", "octaves", "swap"):
            self.mapper.rebuild()
            self.history.zones = self.mapper.zones
            self._rebuild_scale_widgets()
        if field == "face_on":
            self._apply_face()
        self.synth.configure(self.s)
        self.mapper.refresh_note()
        self._update_visibility()
        self.stage.update()

    def _update_visibility(self):
        # Each effect shows only its own controls. Voice 1 and modulation are always visible.
        e = self.s.effect
        self.g_ps.setVisible(e == "Pitch Shift")
        self.g_harm.setVisible(e == "Harmonizer")
        self.g_whammy.setVisible(e == "Whammy")

    def _rebuild_scale_widgets(self):
        s = self.s
        n = len(SCALES[s.scale])
        s.ps_steps = clamp(s.ps_steps, 1, n)
        s.harm_steps = clamp(s.harm_steps, 1, n)
        s.whammy_range = clamp(s.whammy_range, 1, n)
        s.whammy_amt = min(s.whammy_amt, s.whammy_range)
        items = [(interval_label(s.scale, k), k) for k in range(1, n + 1)]
        self._fill_combo(self.ps_interval_box, items, s.ps_steps)
        self._fill_combo(self.harm_interval_box, items, s.harm_steps)
        self._fill_combo(self.range_box, items, s.whammy_range)
        self.amt_slider.blockSignals(True)
        self.amt_slider.setRange(0, s.whammy_range)
        self.amt_slider.setValue(s.whammy_amt)
        self.amt_slider.blockSignals(False)
        pattern = " ".join("W" if x == 2 else "H" if x == 1 else str(x) for x in SCALES[s.scale])
        self.scale_info.setText(f"{n} notes per octave · {pattern} · "
                                f"{len(self.mapper.zones)} playable notes")
        self.history.zones = self.mapper.zones

    def _reset_face(self):
        for field in ("puff_floor", "puff_max", "brow_kill"):
            self._set(field, getattr(DEFAULTS, field))
        self._sync_widgets()

    def _calibrate(self, field):
        f = self.mapper.face
        if f is None or not self.s.face_on:
            self._message("Turn on Face Control and start the camera first")
            return
        self._set(field, f["cheekPuff"])
        self._sync_widgets()
        self._message(f"{'Rest' if field == 'puff_floor' else 'Full'} puff set to "
                      f"{f['cheekPuff']:.2f}")

    def _reset_all(self):
        self.s = Settings()
        self._sync_widgets()
        self._after_change("scale")
        self._message("Reset to defaults")

    # --- Presets --------------------------------------------------------------------------
    def _save_preset(self):
        os.makedirs(PRESET_DIR, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(
            self, "Save preset", os.path.join(PRESET_DIR, "my_setup.theremin.json"),
            "Theremin preset (*.theremin.json)")
        if not path:
            return
        if not path.endswith(".theremin.json"):
            path += ".theremin.json"
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"version": 1, "settings": asdict(self.s)}, f, indent=2)
            self._message(f"Preset saved: {os.path.basename(path)}")
        except OSError as exc:
            self._message(f"Could not save preset: {exc}")

    def _load_preset(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load preset", PRESET_DIR, "Theremin preset (*.theremin.json)")
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            self._message(f"Could not read preset: {exc}")
            return
        if not isinstance(data, dict) or data.get("version") != 1:
            self._message("Unknown preset format")
            return
        raw = data.get("settings", {})
        if not isinstance(raw, dict):
            raw = {}
        self.s, corrected = settings_from_dict(raw)
        self._sync_widgets()
        self._after_change("scale")
        text = f"Preset loaded: {os.path.basename(path)}"
        if corrected:
            text += f" — {corrected} value(s) corrected to defaults"
        self._message(text)

    # --- Models, camera, audio ---------------------------------------------------------------
    def _message(self, text):
        self.msg.setText(text)

    def _ensure_model(self, path, url, then):
        if os.path.exists(path):
            then()
            return
        if self.downloader is not None:
            self._message("A model download is already running")
            return
        self.pending = then
        self.downloader = DownloadWorker(url, path)
        self.downloader.progress.connect(self._message)
        self.downloader.done.connect(self._download_done)
        self.downloader.failed.connect(self._download_failed)
        self.downloader.start()
        self._message(f"Downloading {os.path.basename(path)} …")

    def _download_done(self, path):
        self._message(f"Model ready: {os.path.basename(path)}")
        if self.downloader is not None:
            self.downloader.wait()
            self.downloader = None
        then, self.pending = self.pending, None
        if then is not None:
            then()

    def _download_failed(self, text):
        self._message(text)
        if self.downloader is not None:
            self.downloader.wait()
            self.downloader = None
        self.pending = None

    def _toggle_camera(self):
        if self.worker is not None:
            self._stop_camera()
            return
        self._ensure_model(HAND_MODEL, HAND_URL, self._start_camera_now)

    def _start_camera_now(self):
        if self.worker is not None:
            return
        self.worker = VideoWorker()
        self.worker.frame_ready.connect(self._on_frame)
        self.worker.hands_ready.connect(self._on_hands)
        self.worker.face_ready.connect(self._on_face)
        self.worker.status.connect(self.cam_status.setText)
        self.worker.set_face(self.s.face_on)
        self.mapper.reset_tracking()
        self.worker.start()
        self.btn_cam.setText("Stop Camera")

    def _stop_camera(self):
        worker, self.worker = self.worker, None
        if worker is not None:
            worker.stop()
        self.mapper.reset_tracking()
        self.stage.set_frame(None)
        self.btn_cam.setText("Start Camera")
        self.cam_status.setText("Camera: off")

    def _apply_face(self):
        if self.s.face_on and not os.path.exists(FACE_MODEL):
            self._ensure_model(FACE_MODEL, FACE_URL, self._apply_face)
            return
        if self.worker is not None:
            self.worker.set_face(self.s.face_on)
        self.face_status.setText("Face model: on" if self.s.face_on else "Face model: off")
        if not self.s.face_on:
            self.mapper.face = None

    def _toggle_audio(self):
        if self.synth.stream is not None:
            self.synth.stop()
            self.btn_audio.setText("Start Audio")
            self.audio_status.setText("Audio: off")
            return
        ok, text = self.synth.start()
        self.audio_status.setText(f"Audio: {text}")
        if ok:
            self.btn_audio.setText("Stop Audio")
            self.synth.configure(self.s)

    # --- Signals from the worker and the stage ------------------------------------------------
    def _on_frame(self, image):
        if self.worker is not None:
            self.stage.set_frame(QPixmap.fromImage(image))   # QPixmap is made on the UI thread

    def _on_hands(self, hands):
        if self.worker is not None:
            self.mapper.update_hands(hands)

    def _on_face(self, values):
        if self.worker is None:
            return
        if values is None:
            self.mapper.face = None
        else:
            self.mapper.face = values
            self.mapper.face_time = time.monotonic()

    def _on_mouse(self, x, y, pressed):
        self.mapper.process_mouse(x, y, pressed)

    # --- Repaint and readout timer (about 60 Hz) -----------------------------------------------
    def _tick(self):
        self.mapper.recompute()          # face freshness, kill switch and targets, every tick
        gain = self.synth.pub_gain
        self.history.push(self.synth.pub_semi, gain, self.mapper.out.get("harm"))
        self.history.update()            # the strip must be redrawn, or it keeps its first picture
        self._update_readouts()
        self.stage.state = self._stage_state()
        self.stage.update()
        if self.synth.error:
            self._message(self.synth.error)
        self.vib_lfo.set_values(self.synth.ph_vib,
                                self.synth.pub_vib_depth / max(self.s.vib_depth, 1.0)
                                if self.s.vib_on else 0.0)
        self.trem_lfo.set_values(self.synth.ph_trem, self.synth.pub_trem_depth, unipolar=True)
        if self.mapper.face is not None and self.s.face_on:
            f = self.mapper.face
            self.bar_puff.set_values(f["cheekPuff"], (self.s.puff_floor, self.s.puff_max))
            self.bar_brow.set_values(eyebrow_value(f), (self.s.brow_kill,))
        else:
            self.bar_puff.set_values(0.0, (self.s.puff_floor, self.s.puff_max))
            self.bar_brow.set_values(0.0, (self.s.brow_kill,))
        self.meter.setValue(int(min(self.synth.pub_peak, 1.0) * 1000))
        self.ui_timer.setInterval(33 if self.s.detail == "Minimal" else 16)

    def _stage_state(self):
        m = self.mapper
        s = self.s
        cam = self.worker is not None
        pitch_pt = m.pitch_sm if m.pitch_sm is not None else None
        vol_pt = m.vol_sm if m.vol_sm is not None else None
        if not cam:
            hint = ("Camera off: press and hold the mouse on the stage. "
                    "Left–right = note, up–down = volume")
        elif len(m.roles) < 2:
            hint = "Show both hands"
        elif self.synth.stream is None:
            hint = "Press Start Audio"
        elif m.killed:
            hint = "Eyebrows up: sound silenced"
        else:
            hint = ""
        sounding = self.synth.pub_gain > 1e-4
        return {
            "camera_on": cam, "camera_bg": s.camera_bg, "detail": s.detail,
            "mouse_mode": not cam, "zones": m.zones, "root": s.root,
            "pitch_area": m.pitch_area(), "strip": m.strip(),
            "pitch_pt": pitch_pt, "vol_pt": vol_pt,
            "vol_level": volume_fraction(vol_pt[1]) if vol_pt is not None else 0.0,
            "roles": m.roles if cam else {},
            "active_k": m.zone_k if m.pitch_sm is not None else None,
            "amp": m.amp, "played": m.out.get("played"),
            "sound_semi": self.synth.pub_semi if sounding else None,
            "harm_semi": (12 * math.log2(self.synth.pub_harm_freq / 440.0) + 69)
            if m.out.get("harm") is not None and sounding else None,
            "gain": self.synth.pub_gain, "vib_cents": self.synth.pub_vib_cents,
            "face": m.face if (s.face_on and m.face is not None) else None,
            "puff_floor": s.puff_floor, "puff_max": s.puff_max,
            "brow_kill": s.brow_kill, "hint": hint,
        }

    def _update_readouts(self):
        syn = self.synth
        if syn.pub_gain > 1e-4:
            m = int(round(self.mapper.out.get("main", syn.pub_semi)))
            cents = 1200.0 * math.log2(max(syn.pub_freq, 1e-3) / midi_to_hz(m))
            self.lbl_note.setText(note_name(m))
            self.lbl_freq.setText(f"{syn.pub_freq:,.1f} Hz")
            self.lbl_cents.setText(f"{cents:+.0f} cents")
            self.lbl_vol.setText(f"{20.0 * math.log10(syn.pub_gain):+.1f} dB")
        else:
            self.lbl_note.setText("—")
            self.lbl_freq.setText("—")
            self.lbl_cents.setText("—")
            self.lbl_vol.setText("silent")
        harm = self.mapper.out.get("harm")
        if harm is not None and syn.pub_gain > 1e-4:
            self.lbl_second.setText(note_name(harm))
        else:
            self.lbl_second.setText("—")

    # --- Shutdown -----------------------------------------------------------------------------
    def closeEvent(self, event):
        self.ui_timer.stop()
        self._stop_camera()
        self.synth.stop()
        if self.downloader is not None:
            self.downloader.wait()          # a download cannot be cancelled; wait for it
            self.downloader = None
        event.accept()


# =============================================================================
# Entry point
# =============================================================================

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
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
Pharmacy Shelf Availability Monitor -- medicine-bay availability board
======================================================================

A fixed camera watches the medicine bays of a pharmacy. Each bay is
measured every frame with two plain pixel quantities -- no model, no
training data, no product database, no OCR:

* EDGE DENSITY: a stocked bay is full of bottle shoulders, caps, box
  corners and label edges; an empty bay is one flat back panel with
  almost no edges (Canny edge pixels / bay pixels).
* COLOUR COVERAGE: medicine packaging is printed and coloured; an
  empty bay's back panel is plain, low-saturation board (saturated
  pixels / bay pixels).

The two combine into one fill score per bay. The first 1.5 s of a run
calibrate the "stocked" baseline for every bay (median fill over
those frames, so the run must start with the bays stocked), and
everything after that is reported as an AVAILABILITY percentage
relative to that baseline:

    availability >= 75%          STOCKED
    45% <= availability < 75%    LOW          (sustained 1 s)
    availability < 45%           OUT OF STOCK (sustained 3 s)

A bay returns to STOCKED when its availability recovers to >= 75%
for 1 s (a restock). The bottom board ranks all six bays worst-first
so staff see which medicine bay needs restocking first, plus the
overall shelf availability (mean of the six bays, each capped at
100% so one over-full bay cannot hide an empty one). Availability is
exponentially smoothed (alpha 0.10) so a hand passing through a bay
or a reflection flicker does not swing the reading frame to frame;
the board caps the displayed percentage at "100%+" while the summary
keeps the exact uncapped value. Every alert and
restock is written to a timestamped event log, and the run ends with
a counters summary.

The bay names (PAIN RELIEF, VITAMINS, ...) are ZONE NAMES chosen for
the demo camera layout -- the code does not recognise products,
brands or label text, and it does not know which medicine is in a
bay. It measures how full each bay LOOKS compared with how it looked
at calibration. This is a prototype availability board for staff,
NOT an inventory ledger and NOT a dispensing record.

Simulation mode (``--simulate``) renders a pharmacy cabinet with the
same six bays. One bay empties and stays empty (OUT OF STOCK), one
partly empties and is then restocked, the rest stay stocked. The
rendered frames go through the exact same pixel pipeline -- the
detector never sees the simulation's ground truth. Simulation is an
internal logic check only; the delivered demo is real footage (see
README).

Examples
--------
    python pharmacy_shelf_availability_monitor.py            (file picker)
    python pharmacy_shelf_availability_monitor.py --source pick
    python pharmacy_shelf_availability_monitor.py --source pharmacy.mp4
    python pharmacy_shelf_availability_monitor.py --source 0  (webcam)
    python pharmacy_shelf_availability_monitor.py --source pharmacy.mp4 --loop --duration 30 --out demo.mp4
    python pharmacy_shelf_availability_monitor.py --simulate --duration 30 --no-display

Press Q to quit. The video is written to ``output.mp4`` (960x540
video over a 180 px availability board), the timestamped event log
to ``output_events.log`` and the final counters to
``output_summary.txt`` next to it.

Author: Abdul Hanan -- Computer Vision & AI Developer
"""

from __future__ import annotations

import argparse
import os
import random
import sys

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Layout: 1280x720 working frame, drawn as 960x540 video + 180 px board
# ---------------------------------------------------------------------------
WORK_W, WORK_H = 1280, 720
VIDEO_W, VIDEO_H = 960, 540
STRIP_H = 180
CANVAS_W, CANVAS_H = VIDEO_W, VIDEO_H + STRIP_H
FPS = 30

BG = (24, 26, 32)
PANEL_BG = (32, 35, 46)
WHITE = (255, 255, 255)
GREY = (160, 166, 178)
GREEN = (90, 200, 90)
AMBER = (60, 170, 255)
RED = (60, 60, 235)

# ---------------------------------------------------------------------------
# Medicine bays: (code, zone name, x0, y0, x1, y1) as fractions of the
# 1280x720 working frame. Laid over the demo clip's medicine cabinet:
# column A is the glass-front cabinet on the left of frame, column B
# the open cabinet next to it, rows 1-3 are its three shelf levels.
# The pharmacist and the room to the right are not a bay, so a person
# standing there cannot trip an alert (a hand reaching INTO a bay
# still occludes it -- see README limits). Redraw these fractions for
# your own pharmacy camera. The names are zone labels only.
# ---------------------------------------------------------------------------
BAYS = [
    ("A1", "PAIN RELIEF", 0.005, 0.010, 0.190, 0.160),
    ("A2", "VITAMINS",    0.005, 0.300, 0.190, 0.620),
    ("A3", "FIRST AID",   0.005, 0.680, 0.190, 0.990),
    ("B1", "COLD & FLU",  0.215, 0.010, 0.390, 0.190),
    ("B2", "SKIN CARE",   0.215, 0.320, 0.390, 0.640),
    ("B3", "DIGESTION",   0.215, 0.700, 0.390, 0.990),
]

# ---------------------------------------------------------------------------
# Detection tuning (all thresholds are on measured pixel quantities)
# ---------------------------------------------------------------------------
CALIBRATE_FRAMES = 45             # 1.5 s at 30 fps: learn stocked baseline
EDGE_NORM = 0.10                  # edge density of a typical stocked bay
SAT_NORM = 0.30                   # saturated-pixel share of a stocked bay
EDGE_W = 0.5                      # fill = EDGE_W * edge/EDGE_NORM
SAT_W = 0.5                       #      + SAT_W * sat/SAT_NORM
LOW_REL = 0.75                    # availability below 75% -> LOW
EMPTY_REL = 0.45                  # availability below 45% -> OUT OF STOCK
LOW_FRAMES = 30                   # 1.0 s sustained before LOW
EMPTY_FRAMES = 90                 # 3.0 s sustained before OUT OF STOCK
RECOVER_FRAMES = 30               # 1.0 s at/above 75% before STOCKED again
SMOOTH_ALPHA = 0.10               # EMA on availability: absorbs a hand
                                  # passing through a bay / reflection
                                  # flicker (~0.3 s time constant)

def pct_label(rel):
    """Availability for display: capped at 100%+ (fuller than baseline)."""
    pct = rel * 100
    return "100%+" if pct > 100 else f"{pct:.0f}%"


STATE_COLOUR = {"STOCKED": GREEN, "LOW": AMBER, "OUT OF STOCK": RED,
                "CALIBRATING": GREY}
SEV = {"CALIBRATING": 0, "STOCKED": 0, "LOW": 1, "OUT OF STOCK": 2}


# ---------------------------------------------------------------------------
# Detection pipeline -- identical for real and simulated frames
# ---------------------------------------------------------------------------
class AvailabilityMonitor:
    """Per-bay availability % vs stocked baseline, with an alert ladder."""

    def __init__(self):
        self.frames = 0
        self.loops = 0
        self.calib = {code: [] for code, *_ in BAYS}
        self.baseline = {}
        self.calibrated = False
        self.state = {code: "CALIBRATING" for code, *_ in BAYS}
        self.low_streak = {code: 0 for code, *_ in BAYS}
        self.empty_streak = {code: 0 for code, *_ in BAYS}
        self.recover_streak = {code: 0 for code, *_ in BAYS}
        self.rel = {code: 1.0 for code, *_ in BAYS}      # availability ratio
        self.min_rel = {code: 1.0 for code, *_ in BAYS}
        self.events = []                                  # (t, text)
        self.low_alerts = 0
        self.out_alerts = 0
        self.restocks = 0
        self.first_out_t = None
        self.state_seconds = {code: {"STOCKED": 0.0, "LOW": 0.0,
                                     "OUT OF STOCK": 0.0}
                              for code, *_ in BAYS}

    def _log(self, t, text):
        self.events.append((t, text))

    def note_loop(self, t):
        """Source wrapped: log it; baseline is NOT recalibrated."""
        self.loops += 1
        self._log(t, f"source looped (wrap {self.loops}); "
                     "baseline kept from run start")

    @staticmethod
    def _bay_fill(frame, box):
        """Fill score of one bay: edge density + colour coverage."""
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = (int(box[0] * w), int(box[1] * h),
                          int(box[2] * w), int(box[3] * h))
        bay = frame[y0:y1, x0:x1]
        if bay.size == 0:
            return 0.0
        gray = cv2.cvtColor(bay, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        edge_d = float((edges > 0).mean())
        hsv = cv2.cvtColor(bay, cv2.COLOR_BGR2HSV)
        sat = cv2.inRange(hsv, np.array([0, 70, 50]),
                          np.array([179, 255, 255]))
        sat_d = float((sat > 0).mean())
        return EDGE_W * edge_d / EDGE_NORM + SAT_W * sat_d / SAT_NORM

    def _set_state(self, code, name, new, t):
        old = self.state[code]
        if old == new:
            return
        self.state[code] = new
        pct = self.rel[code] * 100
        if new == "OUT OF STOCK":
            self.out_alerts += 1
            if self.first_out_t is None:
                self.first_out_t = t
            self._log(t, f"ALERT bay {code} {name}: OUT OF STOCK "
                         f"(availability {pct:.0f}% of stocked baseline) "
                         "-- restock needed")
        elif new == "LOW":
            self.low_alerts += 1
            self._log(t, f"ALERT bay {code} {name}: LOW "
                         f"(availability {pct:.0f}% of stocked baseline)")
        elif new == "STOCKED" and old in ("LOW", "OUT OF STOCK"):
            self.restocks += 1
            self._log(t, f"RESTOCK bay {code} {name}: back to STOCKED "
                         f"(availability {pct:.0f}% of stocked baseline)")
        else:
            self._log(t, f"bay {code} {name}: {old} -> {new} "
                         f"(availability {pct:.0f}%)")

    def overall(self):
        """Mean availability %, each bay capped at 100%."""
        if not self.calibrated:
            return 100.0
        return float(np.mean([min(self.rel[c], 1.0) for c, *_ in BAYS])) * 100

    def ranked(self):
        """Bays worst-first: by state severity, then lowest availability."""
        return sorted(BAYS, key=lambda b: (-SEV[self.state[b[0]]],
                                           self.rel[b[0]]))

    # -- per-frame --------------------------------------------------------
    def analyse(self, frame, t):
        """Run one 1280x720 frame. Returns a dict the renderer draws from."""
        self.frames += 1
        for code, name, *box in BAYS:
            f = self._bay_fill(frame, box)
            if not self.calibrated:
                self.calib[code].append(f)
                if self.frames >= CALIBRATE_FRAMES:
                    base = float(np.median(self.calib[code]))
                    self.baseline[code] = base if base > 0 else 1.0
                    self._set_state(code, name, "STOCKED", t)
                continue
            raw_rel = f / self.baseline[code]
            # Exponential smoothing of availability (see SMOOTH_ALPHA).
            rel = SMOOTH_ALPHA * raw_rel + (1 - SMOOTH_ALPHA) * self.rel[code]
            self.rel[code] = rel
            self.min_rel[code] = min(self.min_rel[code], rel)
            if rel < EMPTY_REL:
                self.empty_streak[code] += 1
                self.low_streak[code] += 1
                self.recover_streak[code] = 0
            elif rel < LOW_REL:
                self.low_streak[code] += 1
                self.empty_streak[code] = 0
                self.recover_streak[code] = 0
            else:
                self.recover_streak[code] += 1
                self.empty_streak[code] = 0
                self.low_streak[code] = 0
            if self.empty_streak[code] >= EMPTY_FRAMES:
                self._set_state(code, name, "OUT OF STOCK", t)
            elif self.low_streak[code] >= LOW_FRAMES:
                if self.state[code] == "STOCKED":
                    self._set_state(code, name, "LOW", t)
            elif (self.state[code] != "STOCKED"
                    and self.recover_streak[code] >= RECOVER_FRAMES):
                self._set_state(code, name, "STOCKED", t)
            self.state_seconds[code][self.state[code]] += 1.0 / FPS
        if self.frames == CALIBRATE_FRAMES:
            self.calibrated = True
            self._log(t, "baseline calibrated (median fill of first 1.5 s; "
                         "bays assumed stocked at run start)")
        worst = max((self.state[c] for c, *_ in BAYS), key=lambda s: SEV[s])
        return {"worst": worst, "overall": self.overall(), "t": t}

    def summary(self):
        lines = [
            "PHARMACY SHELF AVAILABILITY MONITOR -- RUN SUMMARY",
            f"frames processed: {self.frames}",
            f"source loops: {self.loops}",
            f"baseline calibrated: {'yes' if self.calibrated else 'no'}",
            f"overall shelf availability at end: {self.overall():.0f}% "
            "(mean of bays, each capped at 100%)",
            f"LOW alerts: {self.low_alerts}",
            f"OUT OF STOCK alerts: {self.out_alerts}",
            f"restocks (recovery to STOCKED): {self.restocks}",
            ("first OUT OF STOCK at: "
             + (f"{self.first_out_t:.1f} s" if self.first_out_t is not None
                else "never")),
            f"events logged: {len(self.events)}",
            "bays worst-first at end of run:",
        ]
        for code, name, *_ in self.ranked():
            s = self.state_seconds[code]
            lines.append(
                f"  bay {code} {name}: final {self.state[code]}, "
                f"availability {self.rel[code] * 100:.0f}% of baseline, "
                f"min {self.min_rel[code] * 100:.0f}%, "
                + ", ".join(f"{k} {v:.1f}s" for k, v in s.items() if v > 0))
        return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Simulation renderer -- a pharmacy cabinet; one bay empties for good,
# one partly empties then is restocked. Detector sees only pixels.
# ---------------------------------------------------------------------------
class PharmacySim:
    """Renders the six bays; B2 empties, A3 half-empties then restocks."""

    def __init__(self, fps=FPS):
        self.fps = fps
        self.rng = random.Random(20261222)
        # Medicine bottles/boxes per bay, in bay fractions.
        self.items = {}
        palette = [(40, 90, 220), (200, 120, 40), (60, 180, 80),
                   (180, 60, 160), (30, 160, 200), (220, 180, 40),
                   (90, 60, 180), (200, 80, 60)]
        for code, _name, *_box in BAYS:
            items = []
            for i in range(4):
                for r in range(2):
                    items.append({
                        "x": 0.04 + i * 0.24,
                        "y": 0.06 + r * 0.46,
                        "w": 0.19, "h": 0.40,
                        "c": palette[self.rng.randrange(len(palette))],
                        "label": self.rng.random() < 0.8,
                    })
            self.items[code] = items
        self.frame_idx = 0

    def _visible(self, code, t):
        """How many items of a bay are still on the shelf at time t."""
        n = len(self.items[code])
        if code == "B2":
            # SKIN CARE empties steadily 8-12 s and stays empty.
            if t < 8.0:
                return n
            gone = int((t - 8.0) / 4.0 * n)
            return max(0, n - gone)
        if code == "A3":
            # FIRST AID: half the items go 14-17 s, restocked at 24 s.
            if t < 14.0 or t >= 24.0:
                return n
            if t < 17.0:
                gone = int((t - 14.0) / 3.0 * (n // 2))
                return n - gone
            return n // 2
        return n

    def frame(self):
        idx = self.frame_idx
        self.frame_idx += 1
        t = idx / self.fps
        img = np.zeros((WORK_H, WORK_W, 3), dtype=np.uint8)
        img[:] = (74, 78, 84)                        # pharmacy wall
        # Right of frame: counter + plain wall shelves (not bays).
        cv2.rectangle(img, (int(WORK_W * 0.46), int(WORK_H * 0.62)),
                      (WORK_W, WORK_H), (96, 88, 78), -1)
        cv2.rectangle(img, (int(WORK_W * 0.46), int(WORK_H * 0.60)),
                      (WORK_W, int(WORK_H * 0.64)), (150, 140, 126), -1)
        for yy in (0.18, 0.38):
            cv2.rectangle(img, (int(WORK_W * 0.52), int(WORK_H * yy)),
                          (int(WORK_W * 0.96), int(WORK_H * (yy + 0.03))),
                          (120, 112, 100), -1)
        cv2.putText(img, "PHARMACY", (int(WORK_W * 0.58), int(WORK_H * 0.12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (210, 215, 220), 3)
        # Cabinet body behind the bays.
        cv2.rectangle(img, (0, 0), (int(WORK_W * 0.41), WORK_H),
                      (52, 40, 34), -1)
        for code, _name, *box in BAYS:
            x0, y0, x1, y1 = (int(box[0] * WORK_W), int(box[1] * WORK_H),
                              int(box[2] * WORK_W), int(box[3] * WORK_H))
            # Bay back panel (plain, low saturation) + shelf board.
            cv2.rectangle(img, (x0 + 3, y0 + 3), (x1 - 3, y1 - 3),
                          (196, 192, 186), -1)
            cv2.rectangle(img, (x0 + 3, y1 - 12), (x1 - 3, y1 - 3),
                          (90, 66, 46), -1)
            zw, zh = x1 - x0, y1 - y0
            for p in self.items[code][:self._visible(code, t)]:
                px = x0 + int(p["x"] * zw)
                py = y0 + int(p["y"] * zh)
                pw, ph = max(6, int(p["w"] * zw)), max(8, int(p["h"] * zh))
                cv2.rectangle(img, (px, py), (px + pw, py + ph), p["c"], -1)
                cv2.rectangle(img, (px, py), (px + pw, py + ph),
                              (30, 30, 30), 2)
                # Bottle cap.
                cv2.rectangle(img, (px + pw // 3, py - 5),
                              (px + 2 * pw // 3, py), (35, 35, 35), -1)
                if p["label"]:
                    cv2.rectangle(img, (px + 3, py + int(ph * 0.35)),
                                  (px + pw - 3, py + int(ph * 0.75)),
                                  (238, 238, 238), -1)
        return img


# ---------------------------------------------------------------------------
# Rendering -- 960x540 video over a 180 px availability board
# ---------------------------------------------------------------------------
def draw_canvas(work_frame, monitor, res, elapsed, mode_label):
    canvas = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
    canvas[:] = BG
    small = cv2.resize(work_frame, (VIDEO_W, VIDEO_H))
    canvas[:VIDEO_H, :VIDEO_W] = small

    # Bay outlines + code/availability labels on the video.
    sx, sy = VIDEO_W / WORK_W, VIDEO_H / WORK_H
    for code, _name, *box in BAYS:
        x0 = int(box[0] * WORK_W * sx)
        y0 = int(box[1] * WORK_H * sy)
        x1 = int(box[2] * WORK_W * sx)
        y1 = int(box[3] * WORK_H * sy)
        colour = STATE_COLOUR[monitor.state[code]]
        cv2.rectangle(canvas, (x0, y0), (x1, y1), colour, 2)
        label = f"{code} {pct_label(monitor.rel[code])}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                      0.5, 2)
        ly = y0 + 4 if y0 < VIDEO_H - 30 else y1 - 8 - th
        cv2.rectangle(canvas, (x0 + 3, ly), (x0 + 9 + tw, ly + 6 + th),
                      (24, 26, 32), -1)
        cv2.putText(canvas, label, (x0 + 5, ly + th + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 2)

    # Mode label, top right of the video.
    (tw, _th), _ = cv2.getTextSize(mode_label, cv2.FONT_HERSHEY_SIMPLEX,
                                   0.55, 2)
    cv2.rectangle(canvas, (VIDEO_W - tw - 16, 6), (VIDEO_W - 6, 34),
                  (24, 26, 32), -1)
    cv2.putText(canvas, mode_label, (VIDEO_W - tw - 11, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, GREY, 2)

    # Bottom board: overall availability + bays ranked worst-first.
    py = VIDEO_H
    cv2.rectangle(canvas, (0, py), (CANVAS_W, CANVAS_H), PANEL_BG, -1)
    worst = res["worst"]
    cv2.rectangle(canvas, (0, py), (CANVAS_W, py + 6),
                  STATE_COLOUR[worst], -1)
    cv2.putText(canvas, "PHARMACY SHELF AVAILABILITY",
                (14, py + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.72, WHITE, 2)
    cv2.putText(canvas, f"overall {res['overall']:.0f}%",
                (14, py + 78), cv2.FONT_HERSHEY_SIMPLEX, 0.95,
                STATE_COLOUR[worst], 2)
    status = f"STATUS: {worst}"
    if worst == "OUT OF STOCK":
        status += "!"
    cv2.putText(canvas, status, (14, py + 112),
                cv2.FONT_HERSHEY_SIMPLEX, 0.60, STATE_COLOUR[worst], 2)
    cv2.putText(canvas,
                f"t={elapsed:.1f}s  LOW {monitor.low_alerts}  "
                f"OUT {monitor.out_alerts}  restocks {monitor.restocks}",
                (14, py + 146), cv2.FONT_HERSHEY_SIMPLEX, 0.55, GREY, 1)
    cv2.putText(canvas, "bay names are zone labels, not product recognition",
                (14, py + 170), cv2.FONT_HERSHEY_SIMPLEX, 0.45, GREY, 1)

    # Ranked list, two columns of three, worst first.
    ranked = monitor.ranked()
    for i, (code, name, *_box) in enumerate(ranked):
        col, row = divmod(i, 3)
        bx = 430 + col * 268
        by = py + 34 + row * 48
        colour = STATE_COLOUR[monitor.state[code]]
        cv2.putText(canvas, f"{i + 1}. {code} {name}",
                    (bx, by), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 2)
        cv2.putText(canvas, f"{pct_label(monitor.rel[code])} {monitor.state[code]}",
                    (bx, by + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, colour, 2)
        bar_w = int(84 * max(0.0, min(1.0, monitor.rel[code])))
        cv2.rectangle(canvas, (bx + 174, by + 10), (bx + 258, by + 24),
                      (70, 72, 80), -1)
        cv2.rectangle(canvas, (bx + 174, by + 10),
                      (bx + 174 + bar_w, by + 24), colour, -1)
    return canvas


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------
def pick_file():
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        path = filedialog.askopenfilename(
            title="Choose a video file",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"),
                       ("All files", "*.*")])
        root.destroy()
        return path
    except Exception:
        return ""


def open_source(source):
    if source is None or source == "pick":
        path = pick_file()
        if not path:
            print("No file chosen.")
            sys.exit(0)
        source = path
    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
    if not cap.isOpened():
        print(f"Could not open source: {source}")
        sys.exit(1)
    return cap


def to_work_frame(frame):
    """Centre-crop to 16:9 and resize to the 1280x720 working frame."""
    h, w = frame.shape[:2]
    target = WORK_W / WORK_H
    if w / h > target:
        nw = int(h * target)
        x0 = (w - nw) // 2
        frame = frame[:, x0:x0 + nw]
    elif w / h < target:
        nh = int(w / target)
        y0 = (h - nh) // 2
        frame = frame[y0:y0 + nh, :]
    return cv2.resize(frame, (WORK_W, WORK_H))


def main():
    ap = argparse.ArgumentParser(
        description="Pharmacy shelf availability monitor")
    ap.add_argument("--source", default=None,
                    help="video file, webcam index, or 'pick' "
                         "(default: file picker)")
    ap.add_argument("--simulate", action="store_true",
                    help="rendered pharmacy cabinet instead of a "
                         "camera/video (internal logic check only)")
    ap.add_argument("--duration", type=float, default=30.0,
                    help="seconds of output to produce")
    ap.add_argument("--loop", action="store_true",
                    help="loop a short source until --duration is reached "
                         "(baseline is not recalibrated at a wrap)")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--out", default="output.mp4")
    args = ap.parse_args()

    monitor = AvailabilityMonitor()
    sim = PharmacySim(FPS) if args.simulate else None
    cap = None if args.simulate else open_source(args.source)
    src_fps = cap.get(cv2.CAP_PROP_FPS) if cap is not None else FPS
    if not src_fps or src_fps <= 0:
        src_fps = FPS
    step = max(1, round(src_fps / FPS))   # sample the source at ~30 fps

    out_path = os.path.abspath(args.out)
    base, _ = os.path.splitext(out_path)
    events_path = base + "_events.log"
    summary_path = base + "_summary.txt"
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                             FPS, (CANVAS_W, CANVAS_H))
    mode_label = "SIMULATION (logic check)" if args.simulate else "REAL MODE"

    n_out = 0
    max_frames = int(args.duration * FPS)
    src_idx = 0
    while n_out < max_frames:
        t = n_out / FPS
        if args.simulate:
            raw = sim.frame()
        else:
            ok, frame = cap.read()
            src_idx += 1
            if not ok:
                if args.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    monitor.note_loop(t)
                    ok, frame = cap.read()
                    src_idx = 1
                if not ok:
                    break
            if (src_idx - 1) % step != 0:
                continue
            raw = frame
        work = to_work_frame(raw)
        res = monitor.analyse(work, t)
        canvas = draw_canvas(work, monitor, res, t, mode_label)
        writer.write(canvas)
        n_out += 1
        if not args.no_display:
            try:
                cv2.imshow("Pharmacy Shelf Availability Monitor", canvas)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                    break
            except cv2.error:
                pass

    writer.release()
    if cap is not None:
        cap.release()
    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass

    with open(events_path, "w") as f:
        for t, text in monitor.events:
            f.write(f"{t:6.1f}s  {text}\n")
    with open(summary_path, "w") as f:
        f.write(monitor.summary())
    print(monitor.summary())
    print(f"video:   {out_path}")
    print(f"events:  {events_path}")
    print(f"summary: {summary_path}")


if __name__ == "__main__":
    main()

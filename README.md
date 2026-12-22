# Pharmacy Shelf Availability Monitor

Per-bay medicine availability for a pharmacy, from one fixed camera.
Six medicine bays are measured every frame with plain OpenCV pixel
quantities — no model, no training data, no product database, no OCR —
and ranked worst-first on a staff board so the bay that needs
restocking first is always at the top.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green)

## What it does

- **Bay fill measurement** — each bay's fill score combines **edge
  density** (Canny edge pixels / bay pixels: bottle shoulders, caps,
  box corners and label edges) and **colour coverage** (saturated
  pixels / bay pixels: printed medicine packaging vs a plain empty
  back panel).
- **Stocked baseline** — the first 1.5 s of a run calibrate each
  bay's stocked baseline (median fill), so the run must start with
  the bays stocked. Everything after is an **availability % relative
  to that baseline**, exponentially smoothed (alpha 0.10) so a hand
  passing through a bay does not swing the reading frame to frame.
- **Alert ladder** — availability ≥ 75% is **STOCKED**; below 75%
  sustained 1 s is **LOW**; below 45% sustained 3 s is **OUT OF
  STOCK**. A bay returns to STOCKED when availability recovers to
  ≥ 75% for 1 s (logged as a **RESTOCK**).
- **Availability board** — 960×540 video over a 180 px board strip:
  overall shelf availability (mean of the six bays, each capped at
  100% so one over-full bay cannot hide an empty one), worst status,
  alert/restock counters, and all six bays ranked worst-first with
  availability % and state. The board caps the displayed percentage
  at "100%+"; the summary keeps the exact uncapped value.
- **Six labelled bays** — A1 PAIN RELIEF, A2 VITAMINS, A3 FIRST AID
  (glass-front cabinet, left of frame) and B1 COLD & FLU, B2 SKIN
  CARE, B3 DIGESTION (open cabinet). **These names are zone labels
  chosen for the demo layout — the code does not recognise products,
  brands or label text** and does not know which medicine is in a bay.
  Redraw `BAYS` in the script for your own pharmacy camera.
- Timestamped alert/restock event log and end-of-run summary written
  next to the output video.

Typical use: a fixed camera over a pharmacy's medicine bays giving
staff a plain-language restock board — which bay is running low,
which is out, and when it was restocked — not an inventory ledger
and not a dispensing record.

## Demo (honest note)

The demo video is this code running in **real mode** on fresh
free-licence stock footage never used by any earlier project:
**Pexels 8657329, "Woman Putting Medicine Bottles Inside a Cabinet"
by cottonbro studio** (Pexels free licence, no attribution required;
4096×2160, 25 fps, 58.9 s as downloaded). The working copy is the
first 30.0 s, left-cropped to 16:9 and resampled to 1280×720 @
30 fps, so there is **no looping**. Two other pharmacy candidates
from the same search (Pexels 8657334 and 8657654, pharmacist
close-ups) were downloaded, inspected and rejected because the
shelves barely appear in frame.

What the clip actually shows, plainly: a pharmacist in a white coat
putting dark medicine bottles into a wooden pharmacy cabinet. The
six bays cover that cabinet only (left ~40% of frame); the
pharmacist and the room are not a bay. No bay empties in this
footage, so there is **no real OUT OF STOCK event to show** — that
rung of the ladder is verified in simulation only (below).

Exact result: **900 frames, 0 source loops, overall shelf
availability 91% at the end, 7 LOW alerts, 0 OUT OF STOCK alerts,
6 restocks (recoveries to STOCKED), 20 events logged.** Final
per-bay availability (worst-first): **A2 VITAMINS LOW, 79% (min
37%); B2 SKIN CARE STOCKED, 83% (min 83%); A3 FIRST AID STOCKED,
87% (min 43%); B1 COLD & FLU STOCKED, 96% (min 96%); A1 PAIN RELIEF
STOCKED, 132% (min 32%); B3 DIGESTION STOCKED, 278% (min 94%).**
Frames were inspected at 5 s and 20 s; the bay outlines sit on the
cabinet shelves throughout.

Read those numbers with this caveat, stated plainly: **most of the
7 LOW alerts are false alarms caused by the footage, not by empty
shelves.** The bays stay stocked the whole clip, but this is not the
fixed camera the system assumes — the camera drifts slowly, the
A-column bays sit behind reflective glass whose reflections change
as it moves (their readings sag to 32–43% at their lowest), the
pharmacist's hands repeatedly reach into the B-column bays, and
exposure shifts as she moves (B3 ends at 278% of its baseline
because its dark bottom bay reads far "fuller" once lit and
handled). The demo therefore shows the measurement, board, ranking
and alert/restock mechanics running on real pharmacy footage — and
also exactly why the deployment version needs a truly fixed camera
and fixed lighting. It does not show a bay genuinely emptying.

The **simulation mode** was run as an internal logic check only
(rendered pharmacy cabinet with the same six bays — B2 SKIN CARE
empties 8–12 s and stays empty, A3 FIRST AID half-empties 14–17 s
and is restocked at 24 s — judged through the same pixel pipeline,
no ground-truth peeking): **900 frames, overall availability 86% at
the end, 2 LOW alerts, 1 OUT OF STOCK alert (B2 at 14.1 s, final
availability 19%), 1 restock (A3 back to STOCKED at 25.1 s, min
58%), the other four bays STOCKED at 100% throughout.** The
simulation is never presented as the demo.

## Honest limits

- This measures **visible fill relative to a stocked baseline**, not
  stock: it does not count bottles or boxes, does not know SKUs,
  brands, expiry dates or quantities, and reads no label text. It is
  **not an inventory ledger** and must not be used as a dispensing
  or controlled-medicine record.
- The **baseline assumes the bays are stocked** during the first
  1.5 s. Start a run with a half-empty bay and that bay will read
  ~100% until it empties further.
- It assumes a **fixed camera and fixed lighting**. Camera drift,
  auto-exposure changes, sunlight moving across glass-fronted bays,
  or a light switching on/off all shift fill readings with no change
  in stock — the demo clip shows this happening (see above).
- A person **reaching into a bay occludes it**; the 1 s / 3 s sustain
  rules and the smoothing absorb brief pass-throughs, not someone
  standing in front of a bay restocking it for a minute.
- Plain, dark or transparent packaging reads as less "full" than
  bright printed boxes; the per-bay baseline keeps the comparison
  fair for the same products, but swapping a bay to very different
  packaging needs a fresh calibration run.
- Bay zones are flat image rectangles drawn for one camera view;
  redraw `BAYS` for any other pharmacy.

## Run it

```bat
pip install -r requirements.txt
python pharmacy_shelf_availability_monitor.py
python pharmacy_shelf_availability_monitor.py --source pick
python pharmacy_shelf_availability_monitor.py --source 0
python pharmacy_shelf_availability_monitor.py --source pharmacy.mp4 --loop --duration 30 --out demo.mp4
python pharmacy_shelf_availability_monitor.py --simulate --duration 30 --out sim.mp4
```

Running with no arguments (or `--source pick`) opens a file-picker
dialog. Press **Q** to quit. Output video (960×720: 960×540 video +
180 px board) plus `<output>_events.log` and `<output>_summary.txt`
are written next to the chosen output path. With `--loop`, a short
source wraps until `--duration` is reached; wraps are logged and the
baseline is **not** recalibrated at a wrap.

## Files

- `pharmacy_shelf_availability_monitor.py` — the whole system
  (detector, simulation, renderer; pure OpenCV, no model file)
- `requirements.txt` — opencv-python-headless, numpy

## Author

Abdul Hanan — Computer Vision developer (Python, OpenCV, YOLO).

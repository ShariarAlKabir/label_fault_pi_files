"""
app21_onnx.py — ONE self-contained file.

WHAT app21 CHANGES vs app20_onnx.py
===================================
One addition: the ConvNeXt PairNet backbone can run on a GPU box across the
LAN instead of on the Pi 4. Nothing else moves — YOLO cropping, the SSIM
pipeline, the ResNet50 classifier and the whole UI stay local.

WHY ONLY PAIRNET
----------------
convnext_small at 320px over K=3 windows is ~50 GFLOPs of backbone per
candidate. Measured on this Pi 4 (onnxruntime 1.29, 4 threads, fp32):

    encode_golden   5.8 s   once per golden
    score_pair      7.1 s   PER DETECTED LABEL      <- the whole problem

so a frame with four labels spends ~28 s in the backbone alone. best.onnx
(YOLO) and best_model.onnx (ResNet50) are small change next to that, which is
why the offload targets exactly this one hot spot and leaves everything else
local — the app still runs with no network at all.

HOW
---
pairnet_server.py runs on the GPU machine and holds the encoder + head under
CUDAExecutionProvider. pairnet_remote.PairNetRemote is a drop-in for
PairNetComparator: app20 only ever touched a comparator through .available /
.reason / .which / .S / .K / encode_golden() / score_pair(), so the
inspection loop itself is unchanged.

The golden is encoded ONCE and the tokens stay on the server behind a handle
(sha256 of the golden's bytes); only the candidate crop crosses the wire per
inspection, as raw lossless uint8 — never JPEG, which would perturb the exact
pixel differences the model is being asked to judge. Crops are capped at
MAX_DIM=700, so that is ~1 MB worst case — a few ms on the LAN against the
7.1 s of local backbone it replaces.

Set LABEL_PAIRNET_REMOTE_URL (or the field in SETTINGS > Compare) to enable
it. Empty = unchanged app20 behaviour, backbone on the Pi.

FAILURE BEHAVIOUR
-----------------
If the server is unreachable or faults mid-inspection, the run does NOT stall
and does NOT silently swap models: the remaining detections are judged by the
local SSIM pipeline, the status line and the result text both say so, and the
reason string on every affected report is prefixed accordingly. A degraded
verdict is always visible as a degraded verdict.

Everything below this point is app20_onnx.py (identical to app19 except for
this header).


WHAT app19 CHANGES vs app18_onnx.py

===================================
Two changes, and the second only makes sense because of the first.

1. ORB_FAST_THRESHOLD (new, default 5)
--------------------------------------
cv2.ORB_create defaults fastThreshold to 20 and app17/app18 never set it.
It is a CONTRAST threshold, not a count: a corner is kept only if its centre
differs from the ring around it by that many grey levels. On a faint, low
contrast woven label nothing clears 20, so ORB returns almost nothing no
matter how large ORB_FEATURES is -- the 3000 cap was never the binding
constraint. Measured on raw_database/sample5's golden (lowest-texture golden
in the set), through this pipeline's own illumination normalisation,
foreground mask and bucketing:

        fastThreshold 20 (old default)  ->     2 keypoints
        fastThreshold 12                ->    45 keypoints
        fastThreshold  8                ->   208 keypoints
        fastThreshold  5                ->   695 keypoints

and registration across 8 good + 8 faulty captures of that design:

        fastThreshold 20  ->  succeeded  0/16   (H is None every time)
        fastThreshold  8  ->  succeeded 14/16
        fastThreshold  5  ->  succeeded 16/16, 23-72 matches on the good ones

2. UNTRUSTED_REGISTRATION_BLOCKS_METRICS now ships OFF
------------------------------------------------------
app17 added this to stop app16 reporting alignment noise as defect evidence
(app16 gave severity_frac=0.615 and peak_intensity=1.699 for a detection
that was a bare patch of background mat). It works by withdrawing every
Gate-2 score whenever registration is untrusted.

With ORB starved as above, H was None on EVERY capture of a faint label, so
registration_untrusted was permanently True there, every score was
permanently withheld, and such a label could never be judged on its content
at all. Observed live in app17: peak_intensity 1.642 against a 1.5
threshold, drawn red in the debug plot, and still ACCEPTED -- because the
reason string is appended when the value fires, while the withdrawal happens
afterwards and never removes it. The red text was stale; the number had been
taken out of the verdict.

Fixing the starvation removes the reason that block was firing constantly,
so app19 ships it off and lets the scores stand.

WHAT THIS GIVES UP, stated plainly: with it off, a pair whose registration
genuinely failed is scored anyway, and those scores measure the alignment
rather than the label -- app16's exact failure mode. What now stands between
you and that is ORB_FAST_THRESHOLD keeping registration working, and the
weak-registration check. registration_untrusted is still computed and still
printed in the debug plot, so the warning is visible even though it no
longer withdraws anything. If registration starts failing again on some
design, turn this back ON rather than trusting the numbers.

Everything below this point is app18_onnx.py.


WHAT app18 CHANGES vs app17_onnx.py
===================================
One addition: a per-side PRINT-MARGIN check that answers "is the print cut
off?" directly, instead of inferring it from an area score.

Nothing else in the pipeline can state that question properly:

  * missing_content_area_frac counts only pixels the warp left PURE BLACK.
    A label cut short usually brings in dark BACKGROUND rather than the
    border fill, so most of the cut area never reaches it.
  * silhouette_diff_frac compares the two OUTLINES. It sees that the shape
    is wrong, but not whether any PRINT was lost -- a label trimmed through
    a blank margin scores the same as one trimmed through the text.
  * Every severity/diff/hot-spot score is computed inside an INTERSECTION of
    the two silhouettes, so the cut region is excluded by construction.

All three are area fractions judged against one tuned number. The fault
itself is not an area fraction. On the golden the printed content stops a
specific distance short of each of the label's own four edges, and THAT
distance is exactly how far the content may drift toward that edge before
the edge starts clipping it. Measured on the shipped golden (719x295):

    left 167px    top 27px    right 35px    bottom 29px

So the right edge tolerates a 35px drift and the left edge tolerates 167px.
No single global threshold can express both at once; four allowances, each
read off the golden itself, can -- and none of them needs tuning, because
the golden supplies them.

Registration aligns CONTENT to content, so after alignment the golden's
print bounding box locates the candidate's print too. What moves is the
candidate's label OUTLINE around it. The clearance still left on a side is
therefore (candidate's edge) - (print bbox edge), and when that reaches zero
the print has run past the label edge: a cutting error.

Two conditions come off that one measurement:

  print_margin_*          Per side: reject when the clearance is used up.
                          print_margin_safety_px is subtracted from every
                          side's allowance; 0.0 is exactly the rule above,
                          raise it to flag a unit BEFORE the print is
                          physically clipped.
  print_margin_global_*   The backstop the per-side rule cannot provide:
                          content that moved a long way but still sits
                          inside the label, so nothing is clipped and the
                          per-side rule stays silent. Rejects above
                          print_margin_global_shift_px on any side.

Measured over 13 good and 23 faulty captures of that design
(raw_database/sample14), through the full pipeline:

    good     13 clear, 0 flagged. Worst remaining clearance 22-28px;
             content never drifted more than 12px on any side.
    faulty   16 CUT (all on the right edge, clearance down to -33px),
             3 MIS-POSITIONED (drift 19/30/33px, nothing clipped yet),
             4 clear -- confirmed by eye to be uncut labels (rotations and
             one neighbouring-label bleed), so those are correct passes,
             not misses.

The 18px global default sits between the 12px worst good drift and the 19px
smallest near-miss. Both conditions are behind their own SETTINGS switch,
matching the existing "...CHECK_ENABLED" convention.

SCOPE OF THAT 18px, because the two halves of this check do NOT transfer
equally to another label design:

  * The PER-SIDE half needs no retuning ever. Its allowances are read off
    whatever golden is loaded, so a design with a 120px right margin gets a
    120px right allowance automatically.
  * The GLOBAL half is an absolute pixel count and is calibrated for the
    shipped golden (short side 295px, good captures drifting at most 12px,
    i.e. ~4%). Measured on five other designs in raw_database, good-capture
    drift ran ~1-2% of the short side on the largest crops (sample10, short
    side 606-655px) and up to ~14% on the smallest (sample9, short side
    164-199px). 18px is therefore loose on a big crop and tight on a small
    one. Re-check it in SETTINGS when switching design, or switch the
    global half off and rely on the per-side half, which is design-agnostic.

One further caveat that applies to BOTH halves: the golden must be a proper
curated crop. Feeding an arbitrary capture in as the golden makes its own
crop margin and orientation the reference, and measured drift on genuine
captures of one design then swung from 0-8px to 0-96px purely with the
choice of golden. That is a statement about the golden, not the check.

One implementation note worth keeping: cv2.erode's default border value for
erosion is +inf, so a mask running to the edge of the frame is not eroded
there at all. Every crop here is cropped flush to the label, so the naive
call is a no-op exactly where it matters -- it leaves the label's own dark
cut edge in the mask, that edge reads as print, and all four margins come
out 0, silently disabling the check. _erode_inward() pads with zeros first.

Everything below this point is app17_onnx.py.


WHAT app17 CHANGES vs app16_onnx.py
===================================
app16's SSIM anomaly map was dominated by artefacts rather than defects.
Measured across every debug plot in results/debug_plots that actually ran
Gate 2 (25 of them; the other 57 are Gate-1 rejections with no map):

  * 64-68% (median) of ALL anomaly energy sat on the dilated boundary of
    the golden's own print -- i.e. on print EDGES, not on print BODIES.
    A sub-pixel registration residual at a 1-2px glyph stroke decorrelates
    it completely, so solid icons and fine text lit up far brighter than
    real faults. On one frame the clean label peaked at 1.91 while the
    label with an actual loose thread peaked at only 1.61.
  * 12.8% (median, up to 36%) of the energy sat in the outermost 16px
    band -- the warp border, where warpPerspective has no candidate data
    at all. edge_erosion_kernel pulls the GOLDEN's mask in but never knew
    where the CANDIDATE's warped data actually stops.
  * The alignment residual across a single label varied 2.5x more on
    rejected pairs than on accepted ones (median spread 1.82px vs 0.73px,
    p90 10.03px vs 2.06px) -- a global homography cannot absorb a residual
    that is ~0 at one end of the label and several px at the other. On the
    QR/purple-block label 92.1% of the golden's ORB keypoints fell on the
    QR code alone, so RANSAC pinned the fit there and dumped all the error
    on the far end, exactly where the purple block sits.
  * Three consecutive captures of ONE unchanged label scored severity
    0.060 / 0.023 / 0.072 (PASS in the middle). The only thing that
    tracked the verdict was image sharpness: Laplacian variance 101.8 /
    109.3 / 100.4. An 8% swing in high-frequency content flipped the
    verdict, with nothing about the label changing.
  * Gate 2 happily produced "evidence" for a detection that was not a
    label at all (a bare patch of the background mat): Gate 1 mask
    entirely black, 3 ORB matches against a 145 floor, yet it still
    reported severity_frac=0.615 and peak_intensity=1.699 as defect
    evidence.
  * _normalize_illumination divides by a blurred copy of the frame. On a
    near-uniform region (that same background patch) the divisor is the
    signal, so sensor noise is amplified to full contrast -- the anomaly
    map became a solid field of noise.

Each fix below is behind its own on/off switch in SETTINGS, matching the
existing "...CHECK_ENABLED" convention, so any one of them can be backed
out live without a code change:

  warp_validity_*          Mask out pixels the warp had no candidate data
                           for, instead of only eroding the golden's mask.
  orb_bucket_*             Grid-bucketed ORB detection so one high-texture
                           region (a QR code) cannot own 92% of the
                           keypoints and pin the homography to itself.
  local_refine_*           Piecewise translation refinement AFTER the
                           global fit: per-tile phase correlation, capped
                           and gated on correlation response, smoothed
                           into a displacement field. This is NOT the
                           global ECC pass app13 tried and reverted -- a
                           single global affine cannot represent a
                           residual that is 1px at one end and 11px at
                           the other; a per-tile field can.
  blur_match_*             Equalise high-frequency content between golden
                           and candidate before SSIM, so a softer capture
                           is not read as a defect.
  sharpness_gate_*         Report a too-soft capture as its own condition
                           instead of letting it masquerade as severity.
  hotspot_shift_*          Per-hotspot test: if a shift within tolerance
                           explains the hotspot, it is registration slop,
                           not a defect -- drop it from severity
                           accounting. This is the "allow a margin of
                           error in position, but not in content" knob.
  untrusted_registration_* When registration is not trustworthy, say so
                           once instead of reporting meaningless
                           severity/diff/peak numbers as defect evidence.
  illum_noise_guard_*      Stop illumination normalisation amplifying
                           sensor noise on near-uniform regions.
  intensity_percentile     peak_intensity as a percentile of the anomaly
                           map rather than its single brightest pixel.
                           Defaults to 100.0 = exactly app16's behaviour.

DEFAULTS: app16's shipped module defaults did not match the values these
runs were actually using (they had been changed live in SETTINGS). app17
ships the values in use as the defaults:
    SEVERITY_FRAC_REJECT_THRESHOLD   0.5   -> 0.05
    INTENSITY_CHECK_ENABLED          False -> True
    INTENSITY_REJECT_THRESHOLD       0.85  -> 1.5

Everything below this point is app16_onnx.py.


Everything app11_onnx.py has (DETECT FAULTS + CLASSIFY FAULTS modes, the
full two-gate pipeline, the debug-plot viewer), PLUS a SETTINGS window
(button in the header, next to the mode buttons) with three tabs:

    Thresholds     every Gate 1 / Gate 2 tunable this pipeline has — one
                   row each, with its current value and a one-line
                   description of what it does — editable and Applied live
                   (rebuilds the inspector from the current golden, no
                   restart needed). "Reset to Defaults" restores app12's
                   own shipped values. See SETTING_SPECS below for the
                   full registry this tab is generated from.
    Cropper        choose which detector finds/crops labels:
                     - ONNX: best.onnx, the trained YOLO model (unchanged
                       default, same as every app7-11 file).
                     - Classical: detect_labels.py's cv2-only, untrained,
                       recall-first rotated-rect detector for labels on
                       fabric — see detect_classical() below for how its
                       rotated rects are adapted to this app's axis-aligned
                       crop interface.
    Image Preview  a live BEFORE/AFTER preview (of the captured golden, or
                   the live frame if there's no golden yet) for blur,
                   contrast, brightness and a negative/invert view, with
                   sliders that update the AFTER image as you drag them —
                   the "how would this look" comparison view. Only blur is
                   wired into the real pipeline ("Apply blur to pipeline");
                   contrast/brightness/negative are visual-comparison only,
                   to help judge a capture, not pipeline inputs (nothing in
                   Gate 1/Gate 2 currently uses them).

Label inspection GUI for Raspberry Pi 4 with TWO selectable modes:

    DETECT FAULTS    golden-vs-sample comparison — the full two-gate
                     pipeline from app10.py, unchanged.
    CLASSIFY FAULTS  the ResNet50 classifier trained in
                     resnet50-train.ipynb names the defect on each
                     detected label (Cutting / Folding / Non_Faulty /
                     Shade_color / Text_distortion / Weaving_Peak /
                     Yarn_Missing) — no golden reference needed.

Both modes share the same YOLO detector and the same live preview; only
what happens to each detected label crop differs.

The files that must sit next to this one:

    best.onnx        (YOLO, classes: 0 = label, 1 = not_label)   — always
                     loaded at startup regardless of the Cropper setting
                     (only actually called for detection while Cropper =
                     ONNX, but the file still has to exist to start the app)
    best_model.onnx  (ResNet50 classifier exported from best_model.zip)
                     — CLASSIFY mode only
    detect_labels.py (cv2-only classical label detector)
                     — only actually called for detection while Cropper =
                     Classical, but it's imported (not loaded lazily) at
                     startup either way

Everything else — the full two-gate inspection pipeline (pipeline.py), the
image/augmentation helpers (demov2.py), the best-match + adaptive
threshold logic (demov3.py), AND demov2.py's diagnostic ``visualize()``
report (Gate 1 mask, aligned/registered candidate, SSIM anomaly heatmap,
hot-spot crops, full Gate 2 parameter dump) — is embedded below, verbatim,
so this file has no local imports at all.

Unlike app7.py, every CAPTURE SAMPLE inspection also renders the same
multi-panel debug plot demov3.py saves to ``all_case_reports/`` for each
evaluated case (PNG, saved under ``results/debug_plots/``) and opens it in
an in-app viewer so the golden/candidate/SSIM/hot-spot diagnostics are
visible immediately, not just the accept/reject overlay.

INVESTIGATION NOTE (this file, vs app8.py) — wrong-content false accept
========================================================================
A live capture accepted a label with completely different printed numbers
(a different garment size — e.g. golden "38/6/12/40/44" vs candidate
"46/14/20/48/52") as PASS: severity_frac=0.0299, diff_severity_frac=0.0133,
both comfortably under threshold, ssim=0.850.

Without OCR, four non-OCR approaches were tried to catch this and ALL
FAILED, tested against the real captured images:

  1. Per-hotspot binary ink-mask IoU, searching a small local shift for the
     best possible realignment (to be fair to registration slop) — no
     separation: a genuinely clean capture measured a HIGHER "mismatch"
     fraction (0.83) than the actual wrong-content one (0.80).
  2. Per-hotspot grayscale template correlation (NCC), same local-shift
     search — no separation (both ~0.65-0.68 average).
  3. Whole-field NCC (merging each printed field into one region first) —
     INVERTED: the wrong-content candidate scored *more* similar (0.85)
     than a genuinely clean one (0.74).
  4. Real multi-golden leave-one-out severity calibration (3 real photos
     of the correct golden, exactly demov3.py's dataset method, no
     synthetic jitter) — also inverted: a genuinely clean held-out capture
     measured severity_frac=0.0434, HIGHER than the actual wrong-content
     candidate's 0.0299. A metric that scores truth backwards can't be
     fixed by recalibrating its threshold, real data or not.
  5. (control) Upscaling the compared patches via interpolation before
     re-running (1) and (2) — no change at all (as expected: interpolation
     adds no real information), ruling out a "just resize bigger"
     software-only fix.

Root cause: the printed fields here are tiny (1-2 digit numbers, a few
dozen pixels), and at this print scale a *different* digit in the same
font is not reliably distinguishable, by local structure/correlation
statistics, from the *same* digit under normal registration/capture noise
— both perturb the local pixel statistics by a similar amount. Telling
"46" apart from "38" this way requires reading the digits, which is what
OCR does; no non-OCR substitute tested here recovers that signal at this
resolution.

This file is otherwise identical to app8.py — no broken half-fix has been
added. Two honest paths forward if this defect class needs catching
without OCR: (a) capture each label at meaningfully higher native
resolution (closer distance / fewer labels per frame — more raw pixels
per character, not just software upscaling, which was ruled out above),
or (b) reconsider the "no OCR" constraint specifically for this narrow,
fixed/closed vocabulary (single digits 0-9 plus a few field labels) — a
small template-matching digit check is technically OCR but is a very
different (and very small) thing from a full OCR engine dependency.

INVESTIGATION NOTE 2 (this file, app10.py, vs app9.py) — same physical
label, no changes, rejected in some runs and not others
========================================================================
8 consecutive live captures of one unchanged bonprix golden (no defect,
same physical label, just repeated CAPTURE SAMPLE presses) measured
severity_frac ranging from 0.0008 (near-perfect) to 0.0762 — a ~95x swing
with nothing about the label ever changing. Debug-plot inspection of the
worst case found the cause directly: that capture had a 19deg in-frame
skew (a handheld angle/position difference from the better captures, not
a defect), and its SSIM anomaly map showed the classic "good at one end,
bad at the other" gradient this whole investigation kept finding —
residual sub-pixel misregistration that a single global homography/affine
fit doesn't fully correct, worse the more rotation/perspective correction
a shot needs. In short: it's registration noise from ordinary handheld
capture-to-capture variation (angle, distance, focus), not print defects,
and it varies a lot from one press of the button to the next.

Tried and reverted: an ECC (Enhanced Correlation Coefficient) sub-pixel
refinement pass after the initial registration, gated to only keep the
refinement when it measurably improved this pipeline's own SSIM metric.
It helped the one high-skew case it was built around (SSIM 0.41 -> 0.49)
but INCREASED severity_frac on multiple confirmed-clean captures on other
goldens (sparse_clean_1 0.040 -> 0.065, sparse_clean_2 0.031 -> 0.083) —
net worse across the broader test set, so it was removed rather than
shipped with a known regression. See ContentGate.inspect's registration
step for where this was tried.

What app9.py's 0.026 threshold ran into: it was tuned to catch a specific
wrong-printed-size defect, but that defect's own severity (0.026-0.075
across different photos of it) falls INSIDE the clean noise range above
(0.0008-0.1015 across three different goldens) — every threshold tight
enough to catch it also catches confirmed-clean captures, immediately,
not as a later cost of tightening further.

The middle ground in this file: severity_frac_reject_threshold=0.12,
diff_severity_frac_reject_threshold=0.07 — set just above the highest
clean value observed anywhere across 16 confirmed-clean captures spanning
three different goldens (0.1015), so ordinary capture-to-capture noise
(including another 19deg-skew shot) reliably passes, while a large, obvious
defect (the stain, severity 0.19) is still caught with margin. This
deliberately does NOT try to catch the wrong-printed-size case — verified
(app9.py) that trying costs 4 false rejects to catch 1 such defect, which
is a worse trade. See GATE2_KWARGS below for the full data backing this
number.

Folders created next to this file on first run:

    golden/    exactly ONE cropped golden image (wiped on every CAPTURE GOLDEN)
    sample/    the full captured sample frame (wiped on every CAPTURE SAMPLE)
    results/   annotated result image + text report per inspection

Flow
----
CAPTURE GOLDEN : wipes golden/, grabs the live frame, runs the ONNX detector,
                 keeps the single best "label" box, saves ONE cropped image to
                 golden/, shows it in the golden preview, then calibrates the
                 adaptive Gate-2 thresholds from synthetic probes.

CAPTURE SAMPLE : wipes sample/, saves the live frame there, runs the same
                 detector and compares EVERY detected crop against the stored
                 golden crop with LabelInspector via best_match_report. Each box
                 is drawn ACCEPTED (green) or REJECTED (red) on the full frame
                 and saved to results/.

CONTINUE       : back to the live preview. The golden is kept, so one golden can
                 be reused for as many samples as you like.

CLASSIFY       : (CLASSIFY FAULTS mode) grabs the live frame, runs the same
                 ONNX detector, and feeds EVERY detected label crop through
                 the ResNet50 checkpoint using the notebook's own val_transform
                 (grayscale -> aspect-preserving resize+pad to 256x640 ->
                 ImageNet normalization). Each box is drawn with its predicted
                 class and confidence — green for Non_Faulty, red for any
                 fault class — and the annotated frame, the crops and a text
                 report land in results/classification/. No golden is involved.

Run:  python3 app11.py
      LABEL_PROBE_COUNT=8 python3 app11.py          (faster calibration)
      LABEL_APP_MODE=classify python3 app11.py      (start in CLASSIFY mode)

Requires: opencv-python, numpy, scikit-image, onnxruntime, pillow, picamera2
          (picamera2 optional — falls back to cv2.VideoCapture(0) off-Pi)
          ONNX Runtime is used for BOTH YOLO and the ResNet50 classifier.
          No torch / torchvision installation is required to run this app.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import threading
import time
import zlib
from datetime import datetime
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import onnxruntime as ort
from PIL import Image, ImageTk

# ConvNeXt PairNet comparison backend (optional). If pairnet_onnx.py or its ONNX models
# are missing the app still runs on the SSIM backend; convnext just stays unavailable.
try:
    from pairnet_onnx import PairNetComparator
except Exception as _e:                       # noqa: BLE001
    PairNetComparator = None
    print(f"[pairnet] backend import failed, ConvNeXt option disabled: {_e}")

# Remote (GPU-over-LAN) PairNet backend — app21. Same optional treatment: if the
# client module is missing, only the remote option disappears, never the app.
try:
    from pairnet_remote import PairNetRemote, PairNetRemoteError
except Exception as _e:                       # noqa: BLE001
    PairNetRemote = None
    class PairNetRemoteError(RuntimeError):   # so the except clause below still binds
        pass
    print(f"[pairnet] remote client unavailable, GPU offload disabled: {_e}")


# ##########################################################################
# ##########################################################################
# ##                                                                      ##
# ##   SECTION 1 — INSPECTION PIPELINE  (embedded verbatim: pipeline.py)   ##
# ##                                                                      ##
# ##########################################################################
# ##########################################################################

import dataclasses
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np
from collections import OrderedDict
from skimage.metrics import structural_similarity as ssim


# --------------------------------------------------------------------------
# Stage profiler
# --------------------------------------------------------------------------

import contextlib
import functools


class StageProfiler:
    """Nested wall-clock timer for the inspection pipeline.

    Every interesting step is wrapped in `with PROF.stage("name"):`. Stages
    nest, and the name recorded is the full path ("gate2/register/orb"), so
    the report shows both the coarse answer ("gate2 is 70% of the run") and
    the fine one ("...and 80% of gate2 is the ORB detect"). Timing is wall
    clock on purpose: that is what the operator waits through.

    Only one inspection worker thread runs at a time in this app, so a
    single shared stack is enough — but `reset()` takes the lock because
    the GUI thread calls it between runs.

    Overhead is one `time.perf_counter()` pair per stage, i.e. tens of
    microseconds per inspection: irrelevant next to the hundreds of
    milliseconds the stages themselves cost. Set PROFILE_ENABLED = False to
    compile it down to a bare generator yield anyway.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._stack = []
        self.totals = OrderedDict()      # "a/b" -> dict(seconds, calls, depth)
        self.wall = 0.0

    def reset(self):
        with self._lock:
            self._stack = []
            self.totals = OrderedDict()
            self.wall = 0.0

    def _add(self, path: str, depth: int, dt: float):
        slot = self.totals.get(path)
        if slot is None:
            self.totals[path] = {"seconds": dt, "calls": 1, "depth": depth}
        else:
            slot["seconds"] += dt
            slot["calls"] += 1

    @contextlib.contextmanager
    def stage(self, name: str):
        if not PROFILE_ENABLED:
            yield
            return
        parent = self._stack[-1] if self._stack else None
        t0 = time.perf_counter()
        frame = {"name": name, "t0": t0, "last": t0, "child": 0.0, "child_at_last": 0.0}
        self._stack.append(frame)
        path = "/".join(f["name"] for f in self._stack)
        depth = len(self._stack) - 1
        try:
            yield
        finally:
            dt = time.perf_counter() - t0
            self._stack.pop()
            # Charge this stage to the parent's nested-time total so the
            # parent's mark() segments report only their own inline work
            # and do not double-count a decorated call made inside them.
            if parent is not None:
                parent["child"] += dt
            self._add(path, depth, dt)

    def mark(self, name: str):
        """Checkpoint inside the current stage.

        Records the time since the previous mark (or since the stage was
        entered) as a child of the stage. Needed for the long straight-line
        bodies — ContentGate.inspect is ~800 lines of sequential array work
        with no function boundaries to decorate — where a single-line
        `PROF.mark("...")` can split a block that a `with` would otherwise
        force a full reindent to measure.
        """
        if not PROFILE_ENABLED or not self._stack:
            return
        frame = self._stack[-1]
        now = time.perf_counter()
        net = (now - frame["last"]) - (frame["child"] - frame["child_at_last"])
        path = "/".join(f["name"] for f in self._stack) + "/" + name
        self._add(path, len(self._stack), max(0.0, net))
        frame["last"] = now
        frame["child_at_last"] = frame["child"]

    def lines(self, total_wall: Optional[float] = None) -> List[str]:
        """Indented breakdown, insertion-ordered so it reads as the pipeline ran."""
        if not self.totals:
            return ["(profiling produced no stages)"]
        total = total_wall if total_wall else max(
            (v["seconds"] for v in self.totals.values() if v["depth"] == 0), default=0.0)
        roots = sum(v["seconds"] for v in self.totals.values() if v["depth"] == 0)
        total = total or roots or 1.0
        out = [f"{'stage':<44}{'secs':>8}{'%':>7}{'calls':>7}{'ms/call':>10}"]
        out.append("-" * 76)
        for path, v in self.totals.items():
            name = ("  " * v["depth"]) + path.rsplit("/", 1)[-1]
            pct = 100.0 * v["seconds"] / total
            out.append(f"{name:<44}{v['seconds']:>8.3f}{pct:>6.1f}%"
                       f"{v['calls']:>7}{1000.0 * v['seconds'] / v['calls']:>10.1f}")
        out.append("-" * 76)
        out.append(f"{'measured total (depth-0 stages)':<44}{roots:>8.3f}")
        if total_wall:
            out.append(f"{'wall clock':<44}{total_wall:>8.3f}")
            out.append(f"{'unmeasured (glue, GUI, I/O)':<44}{total_wall - roots:>8.3f}")
        return out

    def hotspots(self, total_wall: Optional[float] = None, top: int = 8) -> List[str]:
        """Leaf stages only, sorted by cost — the 'what do I fix' view."""
        if not self.totals:
            return []
        paths = list(self.totals)
        leaves = [p for p in paths
                  if not any(q != p and q.startswith(p + "/") for q in paths)]
        total = total_wall or sum(
            v["seconds"] for v in self.totals.values() if v["depth"] == 0) or 1.0
        ranked = sorted(leaves, key=lambda p: -self.totals[p]["seconds"])[:top]
        out = [f"TOP {len(ranked)} LEAF STAGES BY TOTAL TIME"]
        for i, p in enumerate(ranked, 1):
            v = self.totals[p]
            out.append(f"{i:>2}. {p:<48}{v['seconds']:>7.3f}s "
                       f"{100.0 * v['seconds'] / total:>5.1f}%  x{v['calls']}")
        return out

    def report(self, total_wall: Optional[float] = None) -> str:
        return "\n".join(self.lines(total_wall) + [""] + self.hotspots(total_wall))


PROFILE_ENABLED = True
PROF = StageProfiler()


def timed(label: str):
    """Wrap a pipeline function so its wall time lands in PROF.

    A decorator rather than inline `with` blocks: it keeps the pipeline
    bodies untouched (no reindentation of 800-line methods) and the
    profiler nests by call stack, so decorating both `inspect` and the
    helpers it calls gives the tree for free.

    On a @staticmethod, this must sit BELOW the @staticmethod line.
    """
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with PROF.stage(label):
                return fn(*args, **kwargs)
        return wrapper
    return deco


# --------------------------------------------------------------------------
# Data containers
# --------------------------------------------------------------------------

@dataclass
class Gate1Result:
    passed: bool
    reasons: List[str] = field(default_factory=list)
    width_px: Optional[float] = None
    height_px: Optional[float] = None
    angle_deg: Optional[float] = None
    num_components: Optional[int] = None
    mask: Optional[np.ndarray] = None
    box_points: Optional[np.ndarray] = None
    # app17: the label's own height/width ratio, and that as a fraction of
    # the golden's. Unlike the absolute width/height above, this does not
    # move with camera distance, so it is the dimension a mis-cut shows up
    # in most reliably.
    aspect: Optional[float] = None
    aspect_ratio_to_golden: Optional[float] = None


@dataclass
class HotSpot:
    bbox: Tuple[int, int, int, int]     # x, y, w, h in candidate-image coords
    area: int
    crop: np.ndarray
    defect_class: Optional[str] = None
    confidence: Optional[float] = None
    # app17: True when the shift-explainability test found the same content
    # present, just displaced -- registration slop rather than a defect.
    # Such hotspots are still listed (so nothing is hidden) but are left out
    # of severity_frac / diff_severity_frac / max_hotspot_area_frac.
    shift_explained: Optional[bool] = None


@dataclass
class Gate2Result:
    passed: bool
    reasons: List[str] = field(default_factory=list)
    aligned_candidate: Optional[np.ndarray] = None
    ssim_score: Optional[float] = None
    ssim_map: Optional[np.ndarray] = None
    diff_map: Optional[np.ndarray] = None
    combined_defect_mask: Optional[np.ndarray] = None
    hotspots: List[HotSpot] = field(default_factory=list)
    homography: Optional[np.ndarray] = None
    num_good_matches: Optional[int] = None
    num_golden_keypoints: Optional[int] = None
    hotspot_area_frac: Optional[float] = None
    max_hotspot_area_frac: Optional[float] = None
    severity_frac: Optional[float] = None
    diff_severity_frac: Optional[float] = None
    peak_intensity: Optional[float] = None
    missing_content_area_frac: Optional[float] = None
    hotspot_area_px: Optional[int] = None
    # -- app17 diagnostics -------------------------------------------------
    # Ratio of the aligned candidate's high-frequency energy to the
    # golden's, measured inside the compared region. ~1.0 means the two
    # captures are equally sharp; well under 1.0 means the candidate is a
    # softer photo, which depresses local SSIM everywhere there is fine
    # print and is NOT a defect. See sharpness_gate_enabled.
    sharpness_ratio: Optional[float] = None
    # True when sharpness_ratio fell below sharpness_ratio_min.
    low_sharpness: Optional[bool] = None
    # True when the registration behind every other number here could not
    # be trusted (too few matches, or no label silhouette found). When
    # untrusted_registration_blocks_metrics is on, the severity/diff/peak
    # checks are withheld rather than reported as defect evidence.
    registration_untrusted: Optional[bool] = None
    # How many hotspots the shift-explainability test attributed to
    # registration slop rather than to a real difference, and how much
    # area they covered. These are excluded from severity_frac,
    # diff_severity_frac and max_hotspot_area_frac.
    shift_explained_hotspots: Optional[int] = None
    shift_explained_area_px: Optional[int] = None
    # RMS and peak-to-peak of the per-tile residual translation the local
    # refinement pass measured, in px, before it was applied. Large
    # spread = the global transform could not describe this pair.
    local_refine_rms_px: Optional[float] = None
    local_refine_spread_px: Optional[float] = None
    # Symmetric difference between the golden's outline and the aligned
    # candidate's, as a fraction of the golden's area, beyond a position
    # tolerance. This is the only number here that can see a MIS-CUT: every
    # mask the rest of Gate 2 uses is an intersection of the two
    # silhouettes, which by construction hides any disagreement between
    # them.
    silhouette_diff_frac: Optional[float] = None
    # -- app18: per-side print-margin (cutting) check -----------------------
    # How much clear space the GOLDEN leaves between its printed content and
    # each of its own four edges, and how much of that clearance the
    # CANDIDATE still has once aligned. Both are px on the golden's canvas,
    # keyed "left"/"right"/"top"/"bottom" in the LABEL's own axes (the golden's
    # minAreaRect is deskewed first, so "right" means the same physical end on
    # both, whatever angle either was photographed at).
    print_margin_golden: Optional[dict] = None
    print_margin_candidate: Optional[dict] = None
    # Per-side displacement: golden margin minus candidate margin. Positive
    # means the content moved TOWARD that edge and ate that much clearance.
    print_margin_shift: Optional[dict] = None
    # The side left with the least clearance, and how many px remain there.
    # At or below zero the print runs past the label's edge -- a CUT.
    print_margin_worst_side: Optional[str] = None
    print_margin_worst_px: Optional[float] = None
    # Largest absolute per-side displacement, whichever side it is on. This
    # is what the global check looks at, so a big shift that happens to cut
    # nothing is still reported.
    print_margin_max_shift_px: Optional[float] = None
    print_margin_shift_side: Optional[str] = None
    # Snapshot of the exact thresholds this result was judged against, so a
    # saved report image (or any downstream consumer) can print "value
    # (threshold X)" without needing the ContentGate instance around later.
    thresholds: Optional[dict] = None


@dataclass
class InspectionReport:
    verdict: str                       # "PASS", "REJECT_GATE1", "REJECT_GATE2"
    gate1: Gate1Result
    gate2: Optional[Gate2Result] = None

    def summary(self) -> str:
        lines = [f"VERDICT: {self.verdict}"]
        lines.append("-- Gate 1 (Structural) --")
        lines.append(f"  passed: {self.gate1.passed}")
        if self.gate1.width_px is not None:
            lines.append(f"  size(px): {self.gate1.width_px:.1f} x {self.gate1.height_px:.1f}")
        if self.gate1.angle_deg is not None:
            lines.append(f"  skew angle: {self.gate1.angle_deg:.2f} deg")
        if self.gate1.num_components is not None:
            lines.append(f"  components found: {self.gate1.num_components}")
        for r in self.gate1.reasons:
            lines.append(f"  - {r}")
        if self.gate2 is not None:
            lines.append("-- Gate 2 (Content) --")
            lines.append(f"  passed: {self.gate2.passed}")
            if self.gate2.ssim_score is not None:
                lines.append(f"  SSIM score: {self.gate2.ssim_score:.4f}")
            if self.gate2.num_good_matches is not None:
                lines.append(f"  registration matches used: {self.gate2.num_good_matches}")
            lines.append(f"  hot spots found: {len(self.gate2.hotspots)}")
            if self.gate2.shift_explained_hotspots:
                lines.append(
                    f"  of those, {self.gate2.shift_explained_hotspots} were explained by a small "
                    f"position shift (marked [shift] below) and did NOT count toward the scores"
                )
            if self.gate2.sharpness_ratio is not None:
                lines.append(
                    f"  capture sharpness: {100 * self.gate2.sharpness_ratio:.0f}% of the golden's detail"
                    + ("  << TOO SOFT — re-capture" if self.gate2.low_sharpness else "")
                )
            if self.gate2.registration_untrusted:
                lines.append("  registration UNTRUSTED — this pair is unverifiable, not confirmed-faulty")
            for i, hs in enumerate(self.gate2.hotspots):
                cls = hs.defect_class or "unclassified"
                if hs.shift_explained:
                    cls = f"{cls} [shift]"
                conf = f"{hs.confidence:.2f}" if hs.confidence is not None else "n/a"
                lines.append(f"    [{i}] bbox={hs.bbox} area={hs.area} class={cls} conf={conf}")
        return "\n".join(lines)


# --------------------------------------------------------------------------
# GATE 1 — Structural Integrity
# --------------------------------------------------------------------------

class StructuralGate:
    """
    Verifies physical shape/dimensions of the label before print inspection.

    target_size_px: expected (width, height) in pixels for the *normalized*
        input (see LabelInspector.STANDARD_SIZE). If your camera rig is
        calibrated (px-per-mm known), pass real-world target dims and a
        px_per_mm scale instead, and convert internally.
    """

    def __init__(
        self,
        target_size_px: Tuple[float, float],
        size_tolerance_pct: float = 0.12,
        max_skew_deg: float = 4.0,
        min_area_frac: float = 0.05,
        # See _merge_thin_split_components(): a printed divider line/crease
        # dark enough to binarize as "background" can split one label into
        # two blobs of comparable size — this closing kernel is tried, as a
        # recovery step ONLY when that split is detected, to tell that case
        # apart from an actually-uncut multi-unit ribbon (which has no gap
        # at all, being one continuous piece of fabric, and so never shows
        # up as split blobs in the first place). 41 comfortably clears the
        # ~30px gap measured from a real printed divider stripe.
        ribbon_bridge_kernel_size: int = 41,
        # -- app17: aspect-ratio check -------------------------------------
        # size_tolerance_pct has to stay loose (0.35 as shipped) because
        # absolute pixel size moves with camera distance: the same label
        # photographed a hand closer is legitimately 20% bigger. ASPECT
        # RATIO does not move with distance, so it can carry a tight
        # tolerance that absolute size never could — which is exactly what
        # a mis-cut label needs, because a unit cut short changes its
        # proportions while leaving everything else about it normal.
        #
        # Measured on the 19 comparable captures in results/: the ratio of
        # the candidate's aspect to the golden's ran 0.918-1.018 over 16
        # good labels, and 0.809 / 0.821 / 0.822 over the 3 captures of the
        # mis-cut one. 0.12 puts the cut squarely in the gap between those
        # two clusters, with margin on both sides.
        #
        # Note what this does NOT catch: a cut that is crooked but happens
        # to preserve the proportions. ContentGate's silhouette-difference
        # check covers that case — the two are deliberately complementary.
        aspect_check_enabled: bool = False,
        aspect_tolerance_pct: float = 0.20,
        # The golden's OWN label aspect, measured by running this same gate
        # over the golden. It must be measured the same way the candidate's
        # is, and target_size_px cannot supply it: estimate_target_size()
        # returns the golden CROP'S IMAGE dimensions, which include whatever
        # background margin the detector's bounding box happened to leave
        # around a rotated label, while inspect() below measures the
        # candidate's LABEL CONTOUR. Comparing one against the other comrades
        # a bias that varies with how the golden was cropped -- on the
        # current golden, image aspect 2.310 against its own label aspect
        # 2.378, a 2.9% offset before any candidate variation, which pushed
        # ordinary captures outside the tolerance and rejected them at
        # Gate 1. When None, falls back to the target_size_px ratio.
        target_aspect: Optional[float] = None,
    ):
        self.target_w, self.target_h = target_size_px
        self.size_tolerance_pct = size_tolerance_pct
        self.max_skew_deg = max_skew_deg
        self.min_area_frac = min_area_frac
        self.ribbon_bridge_kernel_size = ribbon_bridge_kernel_size
        self.aspect_check_enabled = aspect_check_enabled
        self.aspect_tolerance_pct = float(aspect_tolerance_pct)
        self.target_aspect = (float(target_aspect) if target_aspect else None)

    @staticmethod
    def _binarize(gray: np.ndarray) -> np.ndarray:
        # Otsu threshold; label fabric is usually lighter than background
        # (or vice versa) — try both polarities and keep the one whose
        # largest connected component is closer to filling a sane fraction
        # of the frame (avoids picking up the whole background as "label").
        _, th1 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        th2 = cv2.bitwise_not(th1)

        def largest_component_frac(mask):
            n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            if n <= 1:
                return 0.0
            areas = stats[1:, cv2.CC_STAT_AREA]
            return areas.max() / mask.size

        f1, f2 = largest_component_frac(th1), largest_component_frac(th2)
        chosen = th1 if 0.05 < f1 and f1 >= f2 else th2
        # Clean up small noise / holes
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        chosen = cv2.morphologyEx(chosen, cv2.MORPH_CLOSE, kernel, iterations=2)
        chosen = cv2.morphologyEx(chosen, cv2.MORPH_OPEN, kernel, iterations=1)
        return chosen

    def _select_main_contour(self, significant: List[np.ndarray]) -> np.ndarray:
        """Which contour represents the label. Default: simply the largest
        by area — overridable by subclasses that want a smarter pick (e.g.
        preferring aspect-ratio match over raw area to avoid picking up
        background clutter)."""
        return max(significant, key=cv2.contourArea)

    def _skew_is_reliable(self, mask: np.ndarray, main_contour: np.ndarray) -> bool:
        """Whether this contour has enough margin from the crop boundary for
        its minAreaRect angle to reflect a real physical slant rather than
        jagged/anti-aliased crop-edge noise. Default: always reliable —
        overridable by subclasses that see a lot of edge-to-edge tight
        crops (no background margin at all)."""
        return True

    def _merge_thin_split_components(self, gray: np.ndarray, img_area: float):
        """Recover from a label being split into two (or more) comparable-
        sized blobs by a printed element that happens to binarize as
        "background" — e.g. a dark divider stripe/line printed across the
        label, or a fold-shadow/crease — none of which are the "continuous
        ribbon / uncut units" defect that check exists to catch. A genuinely
        uncut multi-unit ribbon is one continuous piece of fabric with NO
        gap at all, so it never produces two separate blobs in the first
        place — it shows up as one oversized blob and fails the width/height
        check on its own. So: re-binarize with a much wider closing kernel
        (self.ribbon_bridge_kernel_size) and check whether that reunites the
        blobs into a single component roughly the size of their union. If it
        does, the "split" was cosmetic (thin gap) and the merged contour is
        returned to use as if the mask had never split; if a real, wide
        physical gap remains, this returns None and the caller keeps the
        original multi-component reading (and its ribbon-defect reject).
        """
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (self.ribbon_bridge_kernel_size,) * 2
        )
        bridged = cv2.morphologyEx(self._binarize(gray), cv2.MORPH_CLOSE, kernel, iterations=1)
        contours, _ = cv2.findContours(bridged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        merged = [c for c in contours if cv2.contourArea(c) > self.min_area_frac * img_area]
        if len(merged) != 1:
            return None
        return merged[0]

    @timed("gate1_structural")
    def inspect(self, image_bgr: np.ndarray) -> Gate1Result:
        reasons: List[str] = []
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) #Converts the full-color image (which OpenCV loads as Blue-Green-Red) into a single-channel grayscale image
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        mask = self._binarize(gray)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return Gate1Result(passed=False, reasons=["No label contour detected."], mask=mask)

        img_area = image_bgr.shape[0] * image_bgr.shape[1]
        significant = [c for c in contours if cv2.contourArea(c) > self.min_area_frac * img_area]

        # --- Continuous Ribbon check: are there multiple significant,
        # similarly-sized blobs (i.e. an uncut roll / un-separated units)?
        num_components = len(significant)
        if num_components == 0:
            return Gate1Result(passed=False, reasons=["Label region too small / not found."], mask=mask)
        if num_components > 1:
            areas = sorted([cv2.contourArea(c) for c in significant], reverse=True)
            if areas[1] > 0.5 * areas[0]:
                merged_contour = self._merge_thin_split_components(gray, img_area)
                if merged_contour is not None:
                    significant = [merged_contour]
                    num_components = 1
                else:
                    reasons.append(
                        f"Continuous ribbon / uncut units detected ({num_components} "
                        f"comparable-sized components; expected a single separated label)."
                    )

        main_contour = self._select_main_contour(significant)

        # --- Length & Width + Corner Angles via minAreaRect
        rect = cv2.minAreaRect(main_contour)         # ((cx,cy),(w,h),angle)
        (rw, rh) = rect[1]
        angle = rect[2]
        box_points = cv2.boxPoints(rect)

        # Normalize angle to "deviation from nearest axis" in [0, 45]
        skew = angle % 90
        skew = min(skew, 90 - skew)

        # Orient (w,h) consistently: shorter side = width, longer = height
        # (labels are typically tall ribbons); adjust if your labels differ.
        width_px, height_px = min(rw, rh), max(rw, rh)

        # if skew > self.max_skew_deg and self._skew_is_reliable(mask, main_contour):
        #     reasons.append(f"Slanted cut detected: corner skew {skew:.2f} deg "
        #                     f"(tolerance {self.max_skew_deg} deg).")

        w_lo = self.target_w * (1 - self.size_tolerance_pct)
        w_hi = self.target_w * (1 + self.size_tolerance_pct)
        h_lo = self.target_h * (1 - self.size_tolerance_pct)
        h_hi = self.target_h * (1 + self.size_tolerance_pct)

        if not (w_lo <= width_px <= w_hi):
            reasons.append(
                f"Width out of spec: {width_px:.1f}px not in "
                f"[{w_lo:.1f}, {w_hi:.1f}]px (chopped/oversized unit)."
            )
        if not (h_lo <= height_px <= h_hi):
            reasons.append(
                f"Height out of spec: {height_px:.1f}px not in "
                f"[{h_lo:.1f}, {h_hi:.1f}]px (chopped/oversized unit)."
            )

        # app17: aspect ratio, which (unlike the two absolute checks above)
        # does not move with camera distance and so can be held tight. See
        # the constructor comment for the measured separation.
        aspect = height_px / max(1e-6, width_px)
        # Prefer the golden's own LABEL aspect (measured by this same code
        # path) over the golden CROP'S IMAGE ratio -- see target_aspect in
        # the constructor for why the two are not interchangeable.
        if self.target_aspect:
            target_aspect = self.target_aspect
        else:
            target_aspect = (max(self.target_w, self.target_h)
                             / max(1e-6, min(self.target_w, self.target_h)))
        aspect_ratio = aspect / max(1e-6, target_aspect)
        if self.aspect_check_enabled and abs(aspect_ratio - 1.0) > self.aspect_tolerance_pct:
            how = "short/squat" if aspect_ratio < 1.0 else "long/narrow"
            reasons.append(
                f"Aspect ratio out of spec: {aspect:.3f} vs the golden's {target_aspect:.3f} "
                f"({100 * aspect_ratio:.1f}% of it, tolerance "
                f"+/-{100 * self.aspect_tolerance_pct:.0f}%) — this unit is {how} for its own "
                f"proportions, i.e. cut in the wrong place. Aspect is used here rather than "
                f"absolute size because it does not change with camera distance."
            )

        passed = len(reasons) == 0
        return Gate1Result(
            passed=passed,
            reasons=reasons,
            width_px=width_px,
            height_px=height_px,
            angle_deg=skew,
            num_components=num_components,
            mask=mask,
            box_points=box_points,
            aspect=float(aspect),
            aspect_ratio_to_golden=float(aspect_ratio),
        )


# --------------------------------------------------------------------------
# GATE 2 — Content & Print Analysis
# --------------------------------------------------------------------------

class ContentGate:
    """
    Step 1: registers (aligns) the candidate image onto the golden reference
             using ORB features + homography + warping.
    Step 2: compares aligned candidate vs. golden using SSIM (heatmap) AND
             plain pixel-subtraction (deterministic backup), then fuses the
             two anomaly masks into a single set of "Hot Spot" ROIs.
    """

    def __init__(
        self,
        ssim_win_size: int = 7,
        ssim_defect_threshold: float = 0.55,   # local SSIM below this -> anomalous
        diff_noise_floor: int = 28,            # 0-255 abs-diff below this -> ignore
        min_hotspot_area: int = 40,
        overall_ssim_reject_threshold: float = 0.75,
        min_good_matches: int = 4,
        orb_features: int = 3000,
        # -- app19: ORB FAST contrast threshold -----------------------------
        # cv2.ORB_create defaults fastThreshold to 20, and app17/app18 never
        # set it. That is a CONTRAST threshold, not a count: a corner is only
        # accepted if its centre differs from the ring around it by at least
        # this many grey levels. On a faint, low-contrast woven label nothing
        # clears 20, so ORB returns almost nothing no matter how high
        # orb_features is -- the cap was never the binding constraint.
        #
        # Measured on raw_database/sample5's golden (the lowest-texture
        # golden in the set), through this pipeline's own illumination
        # normalisation, foreground mask and bucketing:
        #     fastThreshold 20 (the old default) ->     2 keypoints
        #     fastThreshold 12                   ->    45 keypoints
        #     fastThreshold  8                   ->   208 keypoints
        #     fastThreshold  5                   ->   695 keypoints
        # and registration over 8 good + 8 faulty captures of that design:
        #     fastThreshold 20 -> succeeded  0/16   (H is None every time)
        #     fastThreshold  8 -> succeeded 14/16
        #     fastThreshold  5 -> succeeded 16/16, 23-72 matches on the good
        #
        # This matters far beyond match counts. With H always None,
        # registration_untrusted is True on EVERY capture of such a design,
        # so every Gate-2 score is withheld and the label can never be judged
        # on its content at all. Restoring the keypoints is what makes the
        # scores legitimate rather than merely un-withheld.
        #
        # 5 is low enough to work on the faint labels that motivated this and
        # has no downside on a text-dense one, where ORB still stops at
        # orb_features. Raise it toward 20 to go back to the old behaviour.
        orb_fast_threshold: int = 5,
        # -- Severity-based reject (independent of global SSIM / hotspot count) --
        # Real localized defects (missing stitch, blur patch, ink bleed) push local
        # SSIM strongly negative over a solid area; registration/lighting noise from
        # handheld photography only nudges local SSIM just under ssim_defect_threshold
        # over scattered/thin regions. Weighting hotspot area by (1 - local SSIM) and
        # normalizing by the label's foreground area gives a scale-invariant score
        # that separates the two far better than raw area, hotspot count, or global
        # SSIM alone (see the "severity_frac" analysis backing this default).
        severity_frac_reject_threshold: float = 0.05,
        max_hotspot_frac_reject_threshold: float = 0.45,
        # Complementary to severity_frac: weights hotspot area by raw pixel-value
        # difference (0-1) instead of (1 - local SSIM). SSIM is a structural/
        # variance-covariance measure, so a "flat" defect (a missing printed
        # character, a solid patch swapped for a differently-shaped-but-equally-
        # smooth icon) can keep local SSIM only moderately depressed even though
        # the raw pixel values are clearly wrong. diff_severity_frac catches
        # exactly that case; severity_frac catches textured/chaotic defects
        # (torn stitching, blur, ink bleed). Kept as two separate signals
        # (OR'd at reject time) rather than merged, so the report can tell you
        # which kind of evidence fired.
        diff_severity_frac_reject_threshold: float = 0.05,
        # Fraction of the golden's own label area that must have zero
        # corresponding candidate data (post a *confident* ORB+homography
        # alignment) before it's treated as a decisive reject on its own
        # rather than folded into severity_frac as one more hotspot. See
        # the long comment at its use site in inspect() for why.
        missing_content_frac_reject_threshold: float = 0.2,
        # Registration-confidence reject: too few good ORB matches means the
        # alignment itself can't be trusted, so neither can Gate 2's other
        # numbers computed against it (a defect can hide behind a bad
        # alignment's noise, exactly as a coincidentally-low severity/diff
        # reading did on a real stained label here — see
        # weak_registration_match_ratio's docstring below for that case).
        #
        # A FIXED absolute floor (this started at 180) turned out wrong: it
        # implicitly assumes every golden has roughly the same number of ORB
        # keypoints to draw matches from, and plenty of real labels don't —
        # a sparse, mostly-blank size-chart label measured only ~329 golden
        # keypoints, and its genuinely clean candidates (confirmed by
        # severity_frac 0.0001-0.041 and ssim 0.86-0.98) landed only 25-129
        # good matches, all well under 180. A fixed floor tuned for a
        # feature-rich label false-rejects every capture of a sparse one.
        #
        # Fix: require a MATCH RATIO relative to how many keypoints the
        # golden itself actually has (self-scaling: a sparse golden's own
        # low keypoint count lowers what's demanded of its candidates too),
        # floored at a small absolute count so a golden with almost no
        # keypoints at all doesn't make the ratio check trivially easy to
        # pass off 2-3 coincidental matches.
        #
        # Verified against both real cases: stained multi-language label
        # (golden ~2016 kp downsampled-proxy; candidate matches 51 vs.
        # 434/145/446 for 3 genuinely clean captures of the same golden) —
        # ratio 0.06 cleanly separates 0.025 (defect) from 0.072-0.221
        # (clean). Sparse size-chart label (golden 329 kp; 3 genuinely clean
        # candidates at 25/31/129 matches, ratios 0.076/0.094/0.392) — the
        # 20-match floor (not the ratio) is what's binding there, and all
        # three now correctly clear it. See demov9.py for the full
        # side-by-side test against both cases.
        weak_registration_match_ratio: float = 0.06,
        weak_registration_absolute_floor: int = 20,
        # -- Per-check on/off switches (app13) --------------------------
        # Each mirrors one reject condition below. False removes that
        # condition from passed's OR entirely (it also can't reject
        # on its own and stops appearing in "reasons") rather than merely
        # making its threshold permissive — see the module-level
        # "...CHECK_ENABLED" globals' comment for why this exists.
        overall_ssim_check_enabled: bool = True,
        severity_frac_check_enabled: bool = True,
        max_hotspot_frac_check_enabled: bool = True,
        diff_severity_frac_check_enabled: bool = True,
        missing_content_frac_check_enabled: bool = True,
        weak_registration_check_enabled: bool = True,
        # -- Peak-intensity reject (app13, default off) -----------------
        # Independent axis from severity_frac: the single brightest point
        # of the anomaly map (1 - local SSIM at its most anomalous pixel),
        # not weighted by how much area that point covers. See the
        # module-level INTENSITY_CHECK_ENABLED comment for the rationale
        # and why it defaults off.
        intensity_reject_threshold: float = 1.5,
        intensity_check_enabled: bool = True,
        # Keep every intermediate mask/map from the last inspect() on the
        # instance for debug plotting. Off by default: it pins ~15
        # full-frame arrays (several MB) per instance, which is pure
        # overhead in production and enough to matter on a memory-tight
        # machine.
        capture_debug: bool = False,
        # -- Foreground-mask mode (the SSIM/diff comparison region) --------
        # False (default): per-pixel Otsu on the CLAHE-equalised frame. On
        #   dark low-contrast ribbon this classifies the label's own faint
        #   print as BACKGROUND, so the print is excluded from comparison --
        #   measured on Primark: golden_fg covered 6.7% of the frame and 0%
        #   of the "S" glyph, so a genuine S-vs-M substitution was detected
        #   by the pixel-diff channel and then deleted by the mask.
        # True: fill the label's own silhouette (largest connected contour),
        #   which puts the whole label interior -- print included -- inside
        #   the compared region. Strictly more correct as a segmentation,
        #   but it also exposes registration error along every print edge:
        #   measured cost on the full sweep was FP 53 -> 72 (sample1
        #   10 -> 20, sample2 3 -> 12), because clean pairs then differ
        #   wherever alignment is off by a stroke width. Worth switching on
        #   once registration is good enough (zara/zara_narrow, with ~400
        #   and ~230 ORB matches and severity ~0.002, are already there).
        use_contour_mask: bool = False,
        # Gaussian blur (px, forced odd) applied to both images right before
        # the SSIM comparison. Was a hardcoded (9,9) — a woven fabric's own
        # weave texture is fine, high-frequency content, and any sub-pixel
        # registration residual (ordinary handheld re-photographing noise,
        # not a defect) makes local SSIM disagree across the whole weave,
        # not just at a real defect. Bigger suppresses more of that noise
        # but also more of a genuinely small defect; see app12's SETTINGS
        # window for a live before/after preview of what a given value does
        # to an actual golden image before committing to it.
        pre_ssim_blur_kernel: int = 9,
        # How far (px, forced odd) the compared region is eroded in from the
        # label's own outer edge before hotspot/severity accounting uses it.
        # Was a hardcoded (13,13) — the outermost fabric margin is where a
        # registration residual displaces pixels the most (never perfectly
        # zero), which reads as a false defect right at the border,
        # especially on smaller crops (e.g. several labels detected in one
        # frame). Bigger excludes more border noise but also shrinks the
        # area actually being checked.
        edge_erosion_kernel: int = 13,
        # -- Periodicity suppression (app13) ------------------------------
        # A woven/satin fabric label's own background is periodic or
        # semi-periodic (regularly spaced weave threads, a directional
        # sheen pattern) even when it carries no print at all. Any
        # registration residual left behind by the ORB->homography fit (or,
        # worse, the coarse minAreaRect fallback used when ORB can't find
        # enough matches on a low-texture label — see register()/
        # _geometric_align()) desyncs that periodic texture between golden
        # and candidate by a fraction of a pixel/degree, which SSIM reads
        # as a moire-like anomaly smeared across the ENTIRE label — not a
        # real defect, just the weave grain beating against a
        # slightly-shifted copy of itself. A real defect (missing stitch,
        # ink smudge, scuff) is spatially irregular, not periodic, and
        # spreads its energy broadly across spatial frequencies rather than
        # concentrating it in one narrow band, so it survives this
        # untouched.
        #
        # Implementation: before SSIM/diff ever see golden_gray/
        # aligned_gray, both are FFT'd, and any narrow radial frequency
        # band where the GOLDEN's own azimuthally-averaged spectrum sits
        # well above its local (smooth, natural-image) trend is notched out
        # of both — see _build_periodicity_mask/_suppress_periodic_pair.
        # The mask is derived from the golden alone (never the candidate),
        # so a real periodic-looking defect in the candidate can't talk the
        # filter into erasing itself.
        deperiodize_enabled: bool = True,
        # Tukey-window edge taper (0-1 fraction of each axis) applied
        # before the FFT, purely to avoid the label crop's own hard
        # boundary leaking spurious low-frequency energy across the
        # spectrum (a plain rectangular window would smear a "+" shaped
        # artifact through the origin). Small on purpose: only the outer
        # edge is touched, the interior — where hotspots/severity actually
        # get measured — passes through this step with zero attenuation of
        # its own, beyond whatever the notch itself removes.
        deperiodize_edge_taper: float = 0.1,
        # Frequency-domain radii below this (in FFT bins, i.e. large-scale/
        # near-DC content: overall shading, the print/logo's own coarse
        # shape) are never touched, however "peaky" they look — only
        # fine-grained, genuinely repetitive texture should ever be
        # suppressed.
        deperiodize_min_radius_px: float = 3.0,
        # Size (px, FFT bins) of the 2D local-neighborhood blur used to
        # estimate each individual frequency bin's "natural image" baseline
        # before comparing the golden's actual energy there against it —
        # per-bin, not averaged around a whole radial ring, so a
        # directional (e.g. twill/satin diagonal weave) peak isn't diluted
        # away by the rest of its ring the way an azimuthal average would.
        deperiodize_baseline_window: int = 9,
        # A radius is treated as "periodic background" once its energy
        # exceeds this multiple of its own local baseline. Lower = more
        # aggressive (suppresses milder periodicity too, more risk of
        # touching real content); higher = more conservative.
        deperiodize_peak_ratio: float = 1.5,
        # Ceiling on how much of a flagged radius's energy gets removed
        # (never a hard/full notch to zero — keeps the filter numerically
        # gentle and avoids ringing).
        deperiodize_max_suppression: float = 0.95,
        # -- Illumination (background-shading) normalization (app15) -----
        # Flattens uneven SCENE lighting across the frame (a lighting
        # gradient, vignetting, a shadow falling across one side of the
        # label) before anything else touches golden_bgr/candidate_bgr —
        # registration, masking, CLAHE, and SSIM/diff all inherit it
        # automatically since they all read the (reassigned) local names.
        # See _normalize_illumination()'s docstring for the technique and
        # why it improves on a plain "divide by a blurred copy" version.
        # On by default per explicit request.
        illum_normalize_enabled: bool = True,
        # Fixed resolution the background estimate is built at, regardless
        # of the input crop's own size — keeps the blur kernel's effective
        # radius (relative to the image) constant whether the crop is
        # 300px or 3000px, rather than needing a different kernel size per
        # input resolution.
        illum_normalize_bg_size: int = 250,
        # Gaussian blur kernel (px, forced odd) applied at that fixed
        # resolution to estimate the smooth background/shading field.
        # Large relative to 250px on purpose: fine print/texture must be
        # averaged away entirely, leaving only the slow-varying lighting
        # gradient behind — anything sharper than that would get divided
        # back out as if it were shading, erasing real content.
        illum_normalize_blur_kernel: int = 101,
        # Target output brightness for a pixel that exactly matches its
        # own local background estimate (ratio == 1.0) — fixed, not
        # exposure-dependent, since the ratio itself already cancels out
        # the photo's overall brightness (a background pixel's ratio to
        # its own local estimate is ~1.0 whether the photo is bright or
        # dim); this just picks what grey level "that's background" maps
        # to on the way back to 0-255.
        illum_normalize_target_scale: float = 110.0,
        # -- app17: illumination-normalisation noise guard ----------------
        # _normalize_illumination divides the frame by a blurred copy of
        # itself. Where the region is nearly uniform (bare background, an
        # unprinted margin, a mis-detected patch of the mat) the divisor
        # IS the signal, so the division amplifies pure sensor noise up to
        # full contrast and the anomaly map becomes a solid field of it --
        # observed on a false-positive detection of the background mat,
        # which then reported severity_frac=0.615 as "defect evidence".
        # With this on, the correction is faded out wherever the local
        # standard deviation of the background estimate falls below
        # illum_min_local_contrast grey levels, leaving those areas as
        # plain (uncorrected, unamplified) pixels.
        illum_noise_guard_enabled: bool = True,
        illum_min_local_contrast: float = 6.0,
        # -- app17: warp-validity mask ------------------------------------
        # warpPerspective/warpAffine leave every pixel outside the
        # candidate's actual field of view at the border fill value. app16
        # only eroded the GOLDEN's foreground mask inward by
        # edge_erosion_kernel, which has no idea where the CANDIDATE's
        # real data stops -- so the compared region routinely included a
        # band of pure warp border. Measured across app16's own debug
        # plots: a median 12.8% (up to 36%) of all anomaly energy sat in
        # the outermost 16px of the frame. This warps an all-ones image
        # through the SAME transform, erodes it by warp_validity_erosion,
        # and intersects it into the comparison mask, so "the candidate
        # has no data here" is excluded explicitly rather than
        # approximated by a fixed inward erosion.
        warp_validity_enabled: bool = True,
        warp_validity_erosion: int = 9,
        # -- app17: grid-bucketed ORB detection ---------------------------
        # ORB returns the strongest N corners in the whole image, which on
        # a label carrying one very high-texture element is not a spatial
        # sample of the label at all. Measured on the QR/purple-block
        # golden: 2586 of 2809 keypoints (92.1%) landed on the QR code,
        # 69 on the purple block, 0 on the blank ribbon. RANSAC then fits
        # the transform almost entirely to the QR and leaves the far end
        # unconstrained, which is precisely where the false hotspots
        # appeared. Bucketing detects per grid cell and caps each cell's
        # share, so a sparse region still contributes points.
        orb_bucket_enabled: bool = True,
        orb_bucket_grid: int = 6,
        # -- app17: local (piecewise) registration refinement --------------
        # A single global homography cannot represent a residual that is
        # ~1px at one end of the label and several px at the other, which
        # is what a slightly different camera distance, a small tilt, or a
        # ribbon that is not lying flat all produce. Measured across
        # app16's debug plots, the spread of that residual across one
        # label was 2.5x larger on rejected pairs than on accepted ones
        # (median 1.82px vs 0.73px; p90 10.03px vs 2.06px).
        #
        # This estimates a small translation per grid tile by phase
        # correlation, keeps only tiles whose correlation response clears
        # local_refine_min_response and whose shift is within
        # local_refine_max_shift, fills in the rejected tiles from their
        # neighbours, smooths the result into a continuous displacement
        # field and remaps the aligned candidate through it.
        #
        # NOTE this is deliberately NOT the ECC refinement app13 tried and
        # reverted. That fitted ONE global affine correction, which by
        # construction cannot fix a residual that varies across the label,
        # and it measurably worsened clean captures elsewhere. A capped,
        # response-gated, per-tile field can, and the cap is what stops a
        # genuine defect being "aligned away": a real missing stitch has
        # no matching content to slide onto, so its correlation response
        # stays low and its tile is discarded rather than trusted.
        local_refine_enabled: bool = True,
        local_refine_grid: int = 6,
        local_refine_max_shift: float = 12.0,
        local_refine_min_response: float = 0.25,
        # -- app17: blur (sharpness) matching ------------------------------
        # Three consecutive captures of ONE unchanged label scored
        # severity_frac 0.060 / 0.023 / 0.072 -- PASS in the middle, with
        # nothing about the label changing. The only measurement that
        # tracked the verdict was sharpness: Laplacian variance 101.8 /
        # 109.3 / 100.4. An 8% swing in high-frequency content flipped the
        # verdict. On a label whose print is 1-2px strokes, a sub-pixel
        # focus difference is a total structural mismatch to SSIM.
        #
        # With this on, whichever of the two images carries more
        # high-frequency energy inside the compared region is softened
        # until the two match, so only the DIFFERENCE in content is left
        # for SSIM to find, not the difference in focus.
        blur_match_enabled: bool = True,
        blur_match_max_sigma: float = 2.0,
        blur_match_tolerance: float = 0.05,
        # -- app17: sharpness gate -----------------------------------------
        # Complementary to blur matching: blur matching removes a soft
        # capture's systematic penalty, but a capture that is soft ENOUGH
        # has genuinely lost the detail the comparison needs, and the
        # honest answer is "re-capture", not "defect". This records the
        # ratio and raises its own condition below sharpness_ratio_min.
        # It is reported, not used as a reject trigger, so turning it on
        # cannot by itself change a verdict.
        sharpness_gate_enabled: bool = True,
        sharpness_ratio_min: float = 0.55,
        # -- app17: per-hotspot shift-explainability test -------------------
        # The "allow a margin of error in POSITION but not in CONTENT"
        # knob, and the most direct answer to what was actually wrong with
        # app16's map: 64-68% of its anomaly energy sat on the boundary of
        # the golden's own print rather than on any defect.
        #
        # For each candidate hotspot, the golden patch and the aligned
        # patch are compared at every integer offset within
        # hotspot_shift_tolerance_px. If some offset inside that tolerance
        # raises normalised cross-correlation above
        # hotspot_shift_min_ncc, then the SAME content is present, merely
        # displaced -- registration slop, not a defect -- and the hotspot
        # is excluded from severity_frac / diff_severity_frac /
        # max_hotspot_area_frac. Genuinely different content (a wrong
        # character, a missing stitch, a stain) has no offset that makes
        # it match, so it survives untouched.
        #
        # hotspot_shift_tolerance_px IS the positional margin of error, in
        # pixels on the golden's normalised canvas. Raise it to tolerate
        # sloppier alignment; lower it to demand tighter positioning.
        hotspot_shift_test_enabled: bool = True,
        hotspot_shift_tolerance_px: float = 6.0,
        hotspot_shift_min_ncc: float = 0.80,
        # Below this sharpness ratio the shift test is switched off rather
        # than trusted. On a soft enough capture everything correlates with
        # everything, so the test stops discriminating and starts dismissing
        # hot spots wholesale: observed on a capture at sharpness_ratio
        # 0.144, where it explained away ALL 18 hot spots and drove
        # severity_frac, diff_severity_frac and max_hotspot_area_frac to
        # exactly 0.000 — which would have masked a texture defect as
        # thoroughly as it masked the registration slop. Set below the
        # normal working range (measured 0.39-0.72 across captures that
        # were fine) so it only trips on genuinely unusable frames.
        hotspot_shift_min_sharpness: float = 0.25,
        # -- app17: silhouette-difference (mis-cut) check -------------------
        # THE check for "the label is the wrong shape", which nothing else
        # here can see. comparison_mask is golden_fg AND aligned_fg, so by
        # construction every region where the two silhouettes DISAGREE is
        # excluded from the comparison — a shape defect is invisible to a
        # mask defined as the intersection of the two shapes. Observed: a
        # label cut short passed with severity_frac / diff_severity_frac /
        # max_hotspot_area_frac all exactly 0.000, the only signal being
        # missing_content_area_frac at 0.156 against a 0.2 threshold.
        #
        # missing_content cannot be leaned on for this either: it counts
        # only pixels the warp left PURE BLACK, and a short label usually
        # brings in dark background rather than the border fill, so most of
        # the mis-cut area never reaches it.
        #
        # This compares the two silhouettes directly (symmetric difference,
        # as a fraction of the golden's own area), ignoring a tolerance band
        # along the golden's boundary so ordinary registration slop at the
        # edge does not accumulate into a false positive. Measured over 19
        # captures: 0.006-0.072 across 16 good labels, 0.166 / 0.173 / 0.175
        # across 3 captures of the mis-cut one.
        #
        # Deliberately its own axis with its own threshold: a shape defect
        # has nothing to do with texture, so it must not have to clear a
        # bar that was tuned for texture on other samples.
        silhouette_check_enabled: bool = True,
        silhouette_diff_reject_threshold: float = 0.11,
        silhouette_edge_tolerance_px: int = 6,
        # -- app18: per-side print-margin (cutting) check --------------------
        # The direct test for "is the print cut off?", stated the way the
        # fault actually works rather than as an area score.
        #
        # On the golden, the printed content stops some distance short of
        # each of the label's own four edges. That distance IS the amount the
        # content is allowed to move toward that edge before it starts being
        # cut. Measured on the shipped golden (719x295): left 166px, top 26px,
        # right 34px, bottom 28px -- so the right edge tolerates a 34px drift
        # and the left edge tolerates 166px. One global number cannot express
        # that; four per-side numbers, each read off the golden itself, can.
        #
        # Registration aligns CONTENT to content, so after alignment the
        # golden's print bbox also locates the candidate's print. What moves
        # is the candidate's label OUTLINE. The clearance still left on each
        # side is therefore (candidate's edge) - (print bbox edge), and when
        # that reaches zero the print has run past the edge: a cutting error.
        #
        # Measured over 13 good and 23 faulty captures of that design
        # (raw_database/sample14):
        #     good   worst remaining clearance 21..27px  (never negative)
        #     cut    worst remaining clearance down to -33px
        # 16 of the 23 faulty captures were genuine cuts and every one of them
        # went negative; no good capture came within 21px of doing so.
        #
        # print_margin_safety_px is subtracted from every side's allowance, so
        # 0.0 is exactly the rule above ("cut when the clearance is gone") and
        # raising it flags a label BEFORE the print is physically clipped.
        print_margin_check_enabled: bool = True,
        print_margin_safety_px: float = 0.0,
        # The global backstop the per-side rule cannot provide: content that
        # has moved a long way but happens to still sit inside the label.
        # Nothing is cut, yet the unit is plainly mis-registered and should
        # not pass. Measured on the same set: good captures never exceeded
        # 13px of drift on any side, while near-miss cuts sat at 20/29/32px,
        # so 18.0 separates them with headroom on both sides.
        print_margin_global_check_enabled: bool = True,
        print_margin_global_shift_px: float = 18.0,
        # How far inside the label's outline to look for print, and the
        # smallest ink blob worth believing. The erosion exists to keep the
        # label's own cut edge (a dark 3-4px ring on a JPEG crop) from being
        # read as print, which would peg every margin at 0 and disable the
        # whole check. Measured stable from 4px to 14px on the shipped golden.
        print_margin_ink_erosion_px: int = 6,
        print_margin_min_ink_blob_px: int = 20,
        # -- app17: untrusted-registration handling -------------------------
        # app16 computed and reported severity/diff/peak even when the
        # registration underneath them was known to be worthless. Observed:
        # a detection that was not a label at all (a bare patch of the
        # background mat) -- Gate 1 mask entirely black, 3 ORB matches
        # against a 145 floor -- still reported severity_frac=0.615 and
        # peak_intensity=1.699 as defect evidence, which is not a finding
        # about the label, it is a finding about the alignment.
        #
        # With this on, when registration is untrusted the pair is still
        # rejected (it cannot be verified), but it is rejected for that
        # reason alone and the meaningless metrics are not offered as
        # independent evidence.
        untrusted_registration_blocks_metrics: bool = True,
        # -- app17: peak-intensity percentile -------------------------------
        # peak_intensity is the anomaly map's single brightest PIXEL, which
        # makes it the most sensitive statistic in the pipeline to every
        # artefact above -- it fired at 1.91 on a clean label while the
        # label with a real loose thread reached only 1.61. Taking a high
        # percentile instead keeps the "a localised peak, unweighted by
        # area" meaning while discarding single-pixel outliers.
        # 100.0 is exactly app16's behaviour (the max) and is the default,
        # so this changes nothing until it is turned down; 99.5 is a
        # sensible first thing to try.
        intensity_percentile: float = 100.0,
    ):
        self.ssim_win_size = ssim_win_size
        self.ssim_defect_threshold = ssim_defect_threshold
        self.diff_noise_floor = diff_noise_floor
        self.min_hotspot_area = min_hotspot_area
        self.overall_ssim_reject_threshold = overall_ssim_reject_threshold
        self.min_good_matches = min_good_matches
        self.severity_frac_reject_threshold = severity_frac_reject_threshold
        self.max_hotspot_frac_reject_threshold = max_hotspot_frac_reject_threshold
        self.diff_severity_frac_reject_threshold = diff_severity_frac_reject_threshold
        self.missing_content_frac_reject_threshold = missing_content_frac_reject_threshold
        self.weak_registration_match_ratio = weak_registration_match_ratio
        self.weak_registration_absolute_floor = weak_registration_absolute_floor
        self.capture_debug = capture_debug
        self.use_contour_mask = use_contour_mask
        self.overall_ssim_check_enabled = overall_ssim_check_enabled
        self.severity_frac_check_enabled = severity_frac_check_enabled
        self.max_hotspot_frac_check_enabled = max_hotspot_frac_check_enabled
        self.diff_severity_frac_check_enabled = diff_severity_frac_check_enabled
        self.missing_content_frac_check_enabled = missing_content_frac_check_enabled
        self.weak_registration_check_enabled = weak_registration_check_enabled
        self.intensity_reject_threshold = intensity_reject_threshold
        self.intensity_check_enabled = intensity_check_enabled
        self.deperiodize_enabled = deperiodize_enabled
        self.deperiodize_edge_taper = deperiodize_edge_taper
        self.deperiodize_min_radius_px = deperiodize_min_radius_px
        self.deperiodize_baseline_window = deperiodize_baseline_window
        self.deperiodize_peak_ratio = deperiodize_peak_ratio
        self.deperiodize_max_suppression = deperiodize_max_suppression
        self.illum_normalize_enabled = illum_normalize_enabled
        self.illum_normalize_bg_size = illum_normalize_bg_size
        self.illum_normalize_blur_kernel = illum_normalize_blur_kernel
        self.illum_normalize_target_scale = illum_normalize_target_scale
        self.illum_noise_guard_enabled = illum_noise_guard_enabled
        self.illum_min_local_contrast = float(illum_min_local_contrast)
        self.warp_validity_enabled = warp_validity_enabled
        self.orb_bucket_enabled = orb_bucket_enabled
        self.orb_bucket_grid = max(1, int(orb_bucket_grid))
        self.local_refine_enabled = local_refine_enabled
        self.local_refine_grid = max(2, int(local_refine_grid))
        self.local_refine_max_shift = float(local_refine_max_shift)
        self.local_refine_min_response = float(local_refine_min_response)
        self.blur_match_enabled = blur_match_enabled
        self.blur_match_max_sigma = float(blur_match_max_sigma)
        self.blur_match_tolerance = float(blur_match_tolerance)
        self.sharpness_gate_enabled = sharpness_gate_enabled
        self.sharpness_ratio_min = float(sharpness_ratio_min)
        self.hotspot_shift_test_enabled = hotspot_shift_test_enabled
        self.hotspot_shift_tolerance_px = float(hotspot_shift_tolerance_px)
        self.hotspot_shift_min_ncc = float(hotspot_shift_min_ncc)
        self.hotspot_shift_min_sharpness = float(hotspot_shift_min_sharpness)
        self.silhouette_check_enabled = silhouette_check_enabled
        self.silhouette_diff_reject_threshold = float(silhouette_diff_reject_threshold)
        self.silhouette_edge_tolerance_px = max(0, int(silhouette_edge_tolerance_px))
        self.print_margin_check_enabled = print_margin_check_enabled
        self.print_margin_safety_px = float(print_margin_safety_px)
        self.print_margin_global_check_enabled = print_margin_global_check_enabled
        self.print_margin_global_shift_px = float(print_margin_global_shift_px)
        self.print_margin_ink_erosion_px = max(0, int(print_margin_ink_erosion_px))
        self.print_margin_min_ink_blob_px = max(1, int(print_margin_min_ink_blob_px))
        self.untrusted_registration_blocks_metrics = untrusted_registration_blocks_metrics
        self.intensity_percentile = float(np.clip(intensity_percentile, 50.0, 100.0))

        def _odd(k):
            k = max(1, int(k))
            return k if k % 2 == 1 else k + 1

        self.warp_validity_erosion = _odd(warp_validity_erosion)
        self.pre_ssim_blur_kernel = _odd(pre_ssim_blur_kernel)
        self.edge_erosion_kernel = _odd(edge_erosion_kernel)
        self.orb_fast_threshold = max(1, int(orb_fast_threshold))
        self.orb = cv2.ORB_create(nfeatures=orb_features,
                                  fastThreshold=self.orb_fast_threshold)
        # Detector used only by _detect_orb_bucketed: a raised cap so there
        # are candidates to draw from in the sparse regions before the
        # per-cell selection happens. Descriptors are always computed with
        # self.orb, so nothing downstream sees a different ORB.
        self._orb_dense = cv2.ORB_create(nfeatures=max(orb_features * 4, 4000),
                                         fastThreshold=self.orb_fast_threshold)
        self._cache = OrderedDict()

    # -- Per-image memoization ---------------------------------------------
    # A single candidate is compared against every golden in the reference
    # set one at a time, so the candidate-side work (ORB keypoints, Otsu
    # binarization, contour extraction) is recomputed identically on every
    # one of those calls. Profiling put binarization+connected-components
    # at ~20% and ORB detection at ~21% of each comparison, with
    # StructuralGate._binarize alone running ~6.7x per inspect(). Caching
    # on image *content* (not identity -- arrays get reallocated) makes
    # every repeat a dict lookup. Keyed by a hash of the pixel bytes:
    # ~30us to hash a 700x225 frame against ~35ms of work it skips.
    def _memo(self, kind: str, arr: np.ndarray, compute):
        key = (kind, arr.shape, hash(arr.tobytes()))
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)     # LRU: keep hot entries alive
            return hit
        value = compute()
        # LRU eviction rather than a wholesale clear: the candidate's
        # entries are touched on every comparison in a best-of-N sweep, so
        # they must survive while the 40 goldens' one-shot entries churn
        # past. A clear-on-full policy evicted exactly the entries worth
        # keeping.
        while len(self._cache) >= 8:        # bounded; these hold full frames
            self._cache.popitem(last=False)
        self._cache[key] = value
        return value

    def _dbg(self, name: str, arr):
        """Record an intermediate mask/map, only when debug capture is on."""
        if self.capture_debug and arr is not None:
            self._debug[name] = arr.copy()

    @timed("label_region_mask")
    def _label_region_mask(self, gray: np.ndarray):
        """Solid, background-free mask of the label's own silhouette: the
        largest connected contour from StructuralGate._binarize, filled.

        Used when `use_contour_mask` is on. Unlike a per-pixel Otsu
        classification this cannot mistake the label's own faint print for
        background -- the print sits inside the filled outline -- and
        isolated background texture cannot join in, because speckle never
        forms one blob as large as the label. Returns None when no contour
        covers a plausible share of the frame, so the caller can fall back.
        """
        def _build():
            mask = self._binarized(gray)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                return None
            main = max(contours, key=cv2.contourArea)
            if cv2.contourArea(main) < 0.05 * gray.size:
                return None
            filled = np.zeros_like(mask)
            cv2.drawContours(filled, [main], -1, 255, thickness=-1)
            return filled

        return self._memo("label_region", gray, _build)

    def _binarized(self, gray: np.ndarray) -> np.ndarray:
        """Blur + StructuralGate._binarize, memoized per image."""
        return self._memo(
            "binarize", gray,
            lambda: StructuralGate._binarize(cv2.GaussianBlur(gray, (5, 5), 0)),
        )

    # -- Step 1: Alignment / Registration -----------------------------------
    @staticmethod
    def _foreground_mask(gray: np.ndarray) -> np.ndarray:
        """Rough label-vs-background mask, dilated generously, used only to
        stop ORB from anchoring on background clutter (hands, table, etc.)."""
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, th = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if (th > 0).mean() < 0.6:            # assume label is the majority region
            th = cv2.bitwise_not(th)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        th = cv2.dilate(th, kernel, iterations=2)
        return th

    def _tight_label_rect(self, gray: np.ndarray) -> Optional[Tuple]:
        """The label's own minAreaRect ((cx,cy),(w,h),angle), via the same
        thresholding StructuralGate uses for Gate 1 (majority-aware, so it
        doesn't invert onto the background the way a naive '>0.6 -> invert'
        heuristic would on labels that fill most of the crop). Used to
        recover orientation geometrically when ORB has too few keypoints/
        matches to solve for it itself (common on this low-texture,
        repetitive-weave fabric)."""
        mask = self._binarized(gray)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        main = max(contours, key=cv2.contourArea)
        if cv2.contourArea(main) < 0.05 * gray.size:
            return None
        return cv2.minAreaRect(main)

    @staticmethod
    def _rotate_bound(image: np.ndarray, angle_deg: float) -> np.ndarray:
        """Rotate `image` about its center by `angle_deg`, expanding the
        canvas so nothing is cropped off (unlike cv2.warpAffine at the
        original size)."""
        h, w = image.shape[:2]
        cx, cy = w / 2, h / 2
        M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
        cos, sin = abs(M[0, 0]), abs(M[0, 1])
        new_w = int((h * sin) + (w * cos))
        new_h = int((h * cos) + (w * sin))
        M[0, 2] += (new_w / 2) - cx
        M[1, 2] += (new_h / 2) - cy
        return cv2.warpAffine(image, M, (new_w, new_h), borderValue=(0, 0, 0))

    @timed("geometric_align")
    def _geometric_align(
        self, golden_gray: np.ndarray, golden_rect, candidate_bgr: np.ndarray, out_size: Tuple[int, int]
    ) -> Optional[np.ndarray]:
        """Rotation+scale+translation alignment derived purely from each
        image's own minAreaRect, used when ORB registration fails outright
        (too few/no good matches). This is the geometric analogue of
        Gate 1's "corner angle" check, and — unlike a plain resize — it
        actually corrects large rotations (including ~90 deg camera-angle
        offsets), which a naive `cv2.resize` onto the golden's canvas
        cannot.

        A rectangle only fixes rotation up to a 180 deg ambiguity (it looks
        the same upside down), so this straightens the candidate to the
        golden's own orientation (portrait vs. landscape) and produces both
        the 0 deg and 180 deg variants, returning whichever matches the
        golden's *interior* print content better (SSIM over a crop well
        inside the label's edges — a raw whole-canvas pixel correlation is
        dominated by the smooth fabric/background and the high-contrast
        label border, both of which are ~identical either way round, and so
        is not sensitive enough to the text/logo to pick the right one).
        """
        out_w, out_h = out_size
        golden_is_landscape = out_w > out_h

        cand_gray = cv2.cvtColor(candidate_bgr, cv2.COLOR_BGR2GRAY)
        cand_rect = self._tight_label_rect(cand_gray)
        if cand_rect is None or golden_rect is None:
            return None

        straightened = self._rotate_bound(candidate_bgr, cand_rect[2])
        s_h, s_w = straightened.shape[:2]
        if (s_w > s_h) != golden_is_landscape:
            straightened = cv2.rotate(straightened, cv2.ROTATE_90_CLOCKWISE)

        (gcx, gcy), (gw, gh), _ = golden_rect
        margin = 0.20
        gx0 = int(max(0, gcx - max(gw, gh) / 2 + margin * max(gw, gh)))
        gx1 = int(min(out_w, gcx + max(gw, gh) / 2 - margin * max(gw, gh)))
        gy0 = int(max(0, gcy - min(gw, gh) / 2))
        gy1 = int(min(out_h, gcy + min(gw, gh) / 2))
        interior_valid = gx1 > gx0 and gy1 > gy0
        golden_interior = golden_gray[gy0:gy1, gx0:gx1] if interior_valid else None

        best_candidate = None
        best_score = -np.inf
        for variant in (straightened, cv2.rotate(straightened, cv2.ROTATE_180)):
            variant_gray = cv2.cvtColor(variant, cv2.COLOR_BGR2GRAY)
            variant_rect = self._tight_label_rect(variant_gray)
            if variant_rect is None:
                continue
            (vcx, vcy), (vw, vh), _ = variant_rect
            scale = max(gw, gh) / max(vw, vh)
            M = cv2.getRotationMatrix2D((vcx, vcy), 0.0, scale)
            M[0, 2] += gcx - vcx
            M[1, 2] += gcy - vcy
            placed = cv2.warpAffine(variant, M, out_size, borderValue=(0, 0, 0))

            placed_gray = cv2.cvtColor(placed, cv2.COLOR_BGR2GRAY)
            # A 0 vs 180 deg orientation error only shows up as a genuine
            # structural mismatch at roughly letter-stroke scale — a small
            # window (the default self.ssim_win_size=7, tuned for pixel-scale
            # defect localization) mostly samples uniform fabric weave either
            # way and the two orientations' scores come out within noise of
            # each other (observed: 0.6318 vs 0.6291 on a real mirrored-text
            # case — the wrong orientation won). A larger window forces each
            # local comparison to span enough of a letter to actually see the
            # mismatch (observed on the same case: win=21 correctly separates
            # them by +0.028, win=31 by +0.044 — both a clear, unambiguous
            # margin rather than noise).
            tiebreak_win = 21
            if golden_interior is not None:
                tiebreak_win = min(tiebreak_win, min(golden_interior.shape))
                if tiebreak_win % 2 == 0:
                    tiebreak_win -= 1
            if golden_interior is not None and tiebreak_win >= 7:
                placed_interior = placed_gray[gy0:gy1, gx0:gx1]
                score = float(ssim(golden_interior, placed_interior, win_size=tiebreak_win))
            else:
                valid = placed_gray > 0
                if valid.sum() < 0.2 * golden_gray.size:
                    continue
                score = float(
                    np.corrcoef(golden_gray[valid].astype(np.float64), placed_gray[valid].astype(np.float64))[0, 1]
                )
            if score > best_score:
                best_score = score
                best_candidate = placed

        return best_candidate

    @staticmethod
    def _is_sane_homography(H: np.ndarray, w: int, h: int) -> bool:
        """Reject wild/degenerate perspective warps that occasionally pop out
        of RANSAC on sparse, noisy matches (e.g. near-singular H, or a warp
        that would blow the image up/flip it)."""
        if H is None or not np.all(np.isfinite(H)):
            return False
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        try:
            warped = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
        except cv2.error:
            return False
        if not np.all(np.isfinite(warped)):
            return False
        area = cv2.contourArea(warped.astype(np.float32))
        orig_area = w * h
        if area < 0.25 * orig_area or area > 4.0 * orig_area:
            return False
        # reject self-intersecting ("bowtie") quads
        if not cv2.isContourConvex(cv2.convexHull(warped.astype(np.float32))):
            pass  # convex hull is always convex; keep simple area check only
        # Reject excessive keystone/perspective skew: even a well-inlier-
        # supported homography (high match count, high inlier ratio) can
        # overfit sparse, noisy real-world keypoints into a warp with a
        # strong perspective term that the area check alone doesn't catch —
        # the warped quad still has a "sane" area but is a heavily tilted
        # trapezoid rather than close to a parallelogram (observed on a real
        # case: 68/72 inliers, 94% inlier ratio, area check passed, but the
        # resulting warp put large black wedges in two corners because the
        # perspective divisor h31*x + h32*y + 1 swung by >100% across the
        # frame). The perspective row (H[2,0], H[2,1]) controls exactly this
        # — bound how much it can make that divisor deviate from 1 over the
        # image's extent; a normal handheld-but-roughly-frontal photo should
        # stay well under this.
        perspective_strength = abs(H[2, 0]) * w + abs(H[2, 1]) * h
        if perspective_strength > 0.3:
            return False
        return True

    # ------------------------------------------------------------------
    # app17 helpers
    # ------------------------------------------------------------------
    @timed("orb_detect_compute")
    def _detect_orb_bucketed(self, gray: np.ndarray, fg_mask):
        """ORB keypoints spread over a grid instead of "strongest N anywhere".

        Plain ORB returns the globally strongest corners, which on a label
        carrying one very high-texture element is not a spatial sample of
        the label at all: on the QR/purple-block golden, 2586 of 2809
        keypoints (92.1%) landed on the QR code and 0 on the blank ribbon.
        RANSAC then fits the transform almost entirely to that one region
        and leaves the rest of the label unconstrained.

        Detecting per grid cell with a per-cell cap gives sparse regions a
        guaranteed share, so the fit is constrained across the whole label.
        Descriptors are computed once, on the merged keypoint set, so the
        matching side is unchanged.
        """
        h, w = gray.shape[:2]
        cols = max(1, int(self.orb_bucket_grid))
        rows = max(1, int(round(cols * h / max(1, w))))
        target = self.orb.getMaxFeatures()
        per_cell = max(8, int(target / (cols * rows)))

        # Detect on the FULL image, never on tiles. Detecting per tile was
        # tried first and collapsed matching (1161 good matches -> 41): ORB's
        # descriptors depend on the image pyramid and on a 31px border
        # margin, so keypoints found inside a small tile do not survive
        # descriptor computation against the full image. Detecting once with
        # a raised cap and then SELECTING per cell gives the spatial spread
        # without touching how descriptors are built.
        dense = self._orb_dense.detect(gray, fg_mask)
        if not dense:
            return self.orb.detectAndCompute(gray, fg_mask)
        buckets = {}
        for k in dense:
            c = min(cols - 1, int(k.pt[0] * cols / max(1, w)))
            r = min(rows - 1, int(k.pt[1] * rows / max(1, h)))
            buckets.setdefault((r, c), []).append(k)
        kps = []
        for cell in buckets.values():
            cell.sort(key=lambda k: k.response, reverse=True)
            kps.extend(cell[:per_cell])
        if not kps:
            return self.orb.detectAndCompute(gray, fg_mask)
        kps, des = self.orb.compute(gray, kps)
        if des is None or len(kps) < 4:
            return self.orb.detectAndCompute(gray, fg_mask)
        return kps, des

    @timed("warp_validity")
    def _warp_validity(self, src_shape, out_shape, H, aligned_bgr):
        """Where does the aligned candidate actually have source data?

        warpPerspective/warpAffine fill everything outside the candidate's
        real field of view with the border value. app16 approximated this
        by eroding the golden's own foreground mask inward a fixed amount,
        which cannot know where the candidate's data stops -- and a median
        12.8% (up to 36%) of app16's anomaly energy sat in that outermost
        band as a result.

        Warping an all-ones image through the SAME transform answers the
        question exactly. Eroding the result by warp_validity_erosion also
        drops the one-pixel interpolation fringe along the valid boundary,
        where the warp blends real data with the border fill.
        """
        h, w = out_shape[:2]
        ones = np.full(src_shape[:2], 255, np.uint8)
        try:
            if H is not None:
                valid = cv2.warpPerspective(ones, H, (w, h), flags=cv2.INTER_NEAREST)
            else:
                # Geometric-fallback path: no transform to replay, so fall
                # back to "the warp wrote something other than pure black",
                # which is what the missing-content check already relies on.
                valid = (~np.all(aligned_bgr == 0, axis=2)).astype(np.uint8) * 255
        except cv2.error:
            return None
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.warp_validity_erosion,) * 2)
        return cv2.erode(valid, k, iterations=1)

    @timed("local_refine")
    def _local_refine(self, golden_gray: np.ndarray, aligned_bgr: np.ndarray, valid_mask):
        """Per-tile translation refinement after the global transform.

        Returns (refined_bgr, rms_px, spread_px). See the long comment on
        local_refine_enabled in __init__ for why a per-tile field is used
        rather than the single global affine app13 tried and reverted.

        The two guards are what stop this "aligning away" a real defect:
        a tile is only trusted when its phase-correlation response clears
        local_refine_min_response (a real missing stitch or stain has no
        matching content to lock onto, so its response stays low) and when
        its shift is within local_refine_max_shift. Untrusted tiles take
        the median of the trusted ones rather than their own reading.
        """
        h, w = golden_gray.shape[:2]
        aligned_gray = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY)
        cols = max(2, int(self.local_refine_grid))
        rows = max(2, int(round(cols * h / max(1, w))))
        gx = np.zeros((rows, cols), np.float32)
        gy = np.zeros((rows, cols), np.float32)
        ok = np.zeros((rows, cols), bool)
        gf = golden_gray.astype(np.float32)
        af = aligned_gray.astype(np.float32)
        for r in range(rows):
            y0, y1 = int(h * r / rows), int(h * (r + 1) / rows)
            for c in range(cols):
                x0, x1 = int(w * c / cols), int(w * (c + 1) / cols)
                if y1 - y0 < 24 or x1 - x0 < 24:
                    continue
                a = gf[y0:y1, x0:x1]
                b = af[y0:y1, x0:x1]
                if valid_mask is not None and valid_mask[y0:y1, x0:x1].mean() < 200:
                    continue
                if a.std() < 3.0 or b.std() < 3.0:
                    continue          # featureless tile: nothing to correlate
                try:
                    win = cv2.createHanningWindow((x1 - x0, y1 - y0), cv2.CV_32F)
                    (dx, dy), resp = cv2.phaseCorrelate(a * win, b * win)
                except cv2.error:
                    continue
                if resp < self.local_refine_min_response:
                    continue
                if np.hypot(dx, dy) > self.local_refine_max_shift:
                    continue
                gx[r, c], gy[r, c], ok[r, c] = dx, dy, True
        if ok.sum() < 3:
            return aligned_bgr, None, None
        # Fill untrusted tiles with the median of the trusted ones, then
        # smooth so the field is continuous (a per-tile step would create
        # its own seams, which SSIM would read as defects).
        mx, my = float(np.median(gx[ok])), float(np.median(gy[ok]))
        gx[~ok], gy[~ok] = mx, my
        gx = cv2.GaussianBlur(gx, (3, 3), 0)
        gy = cv2.GaussianBlur(gy, (3, 3), 0)
        mags = np.hypot(gx[ok], gy[ok])
        rms = float(np.sqrt(np.mean(mags ** 2)))
        spread = float(mags.max() - mags.min())
        fx = cv2.resize(gx, (w, h), interpolation=cv2.INTER_CUBIC)
        fy = cv2.resize(gy, (w, h), interpolation=cv2.INTER_CUBIC)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        map_x = (xx + fx).astype(np.float32)
        map_y = (yy + fy).astype(np.float32)
        # BORDER_REPLICATE, not a black fill: a constant border would paint
        # a hard black edge wherever the displacement field samples off the
        # canvas, and SSIM reads a step edge as a strong defect. Replicating
        # keeps the warp's own border behaviour, which the missing-content
        # check and the warp-validity mask already account for.
        refined = cv2.remap(aligned_bgr, map_x, map_y, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
        return refined, rms, spread

    @staticmethod
    def _high_freq_energy(gray: np.ndarray, mask) -> float:
        """Laplacian variance inside `mask` -- the sharpness measure that
        tracked the verdict across three identical captures of one label
        (101.8 / 109.3 / 100.4 for severity 0.060 / 0.023 / 0.072)."""
        lap = cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F)
        if mask is not None and np.any(mask):
            vals = lap[mask > 0]
        else:
            vals = lap.ravel()
        if vals.size < 16:
            return 0.0
        return float(vals.var())

    @timed("match_sharpness")
    def _match_sharpness(self, golden_gray, aligned_gray, mask):
        """Soften whichever image is sharper until both carry the same
        high-frequency energy, so SSIM sees the difference in CONTENT and
        not the difference in FOCUS. Returns
        (golden_gray, aligned_gray, ratio_before)."""
        eg = self._high_freq_energy(golden_gray, mask)
        ea = self._high_freq_energy(aligned_gray, mask)
        if eg <= 1e-6 or ea <= 1e-6:
            return golden_gray, aligned_gray, None
        ratio = ea / eg
        if abs(ratio - 1.0) <= self.blur_match_tolerance:
            return golden_gray, aligned_gray, ratio
        sharper_is_golden = eg > ea
        target = min(eg, ea)
        img = golden_gray if sharper_is_golden else aligned_gray
        lo, hi = 0.0, max(0.05, float(self.blur_match_max_sigma))
        best = img
        for _ in range(8):                      # bisect on sigma
            mid = 0.5 * (lo + hi)
            if mid <= 1e-3:
                break
            cand = cv2.GaussianBlur(img, (0, 0), mid)
            e = self._high_freq_energy(cand, mask)
            best = cand
            if e > target:
                lo = mid
            else:
                hi = mid
        if sharper_is_golden:
            return best, aligned_gray, ratio
        return golden_gray, best, ratio

    @timed("shift_explains")
    def _shift_explains(self, g_patch: np.ndarray, a_patch: np.ndarray) -> bool:
        """True when some offset within hotspot_shift_tolerance_px makes the
        two patches agree -- i.e. the same content is present, just moved.

        This is the positional margin of error: a displaced-but-identical
        glyph finds a partner offset and is dropped from severity
        accounting, while genuinely different content (a wrong character, a
        missing stitch, a stain) has no offset that makes it match and is
        kept. Patches are z-normalised first so a pure brightness/contrast
        difference cannot be mistaken for a positional one.
        """
        tol = int(round(self.hotspot_shift_tolerance_px))
        if tol < 1 or g_patch.size == 0 or a_patch.size == 0:
            return False
        g = g_patch.astype(np.float32)
        a = a_patch.astype(np.float32)
        if g.std() < 2.0 or a.std() < 2.0:
            return False                     # flat patch: nothing to localise
        g = (g - g.mean()) / (g.std() + 1e-6)
        a = (a - a.mean()) / (a.std() + 1e-6)
        h, w = g.shape[:2]
        if h <= 2 * tol + 2 or w <= 2 * tol + 2:
            # Patch too small to slide inside itself; pad the search image
            # instead of giving up, so small hotspots are still testable.
            a = cv2.copyMakeBorder(a, tol, tol, tol, tol, cv2.BORDER_REPLICATE)
            try:
                res = cv2.matchTemplate(a, g, cv2.TM_CCOEFF_NORMED)
            except cv2.error:
                return False
            return float(res.max()) >= self.hotspot_shift_min_ncc
        core = g[tol:h - tol, tol:w - tol]
        if core.size == 0:
            return False
        try:
            res = cv2.matchTemplate(a, core, cv2.TM_CCOEFF_NORMED)
        except cv2.error:
            return False
        return float(res.max()) >= self.hotspot_shift_min_ncc

    @timed("silhouette_diff")
    def _silhouette_difference(self, golden_gray_raw, aligned_bgr):
        """How much do the two labels' OUTLINES disagree, after alignment?

        Returns (fraction_of_golden_area, difference_mask) or (None, None).

        Always derives both silhouettes with _label_region_mask (the
        largest-contour fill), never from the per-pixel foreground masks
        inspect() uses elsewhere: with use_contour_mask off those are an INK
        mask, not an outline, and their difference would mean nothing here.

        A tolerance band along the golden's own boundary is excluded, so the
        sub-pixel edge slop that every registration leaves behind cannot
        accumulate around the whole perimeter into a false mis-cut. That
        band is silhouette_edge_tolerance_px wide — the same "position may
        drift this far, shape may not" idea as hotspot_shift_tolerance_px.

        NOTE this deliberately does NOT restrict itself to the warp-validity
        mask, unlike every other measurement in inspect(). Doing so was
        tried first and silently destroyed the signal: registration aligns
        CONTENT to content, so a label cut short simply has no data out
        where its missing end should be — the warp-valid region stops
        exactly at the mis-cut. Intersecting with it therefore masks out
        precisely the evidence. Measured on the same three pairs: raw
        0.174 / 0.169 / 0.013 (mis-cut, mis-cut, good) collapsed to
        0.011 / 0.028 / 0.005 once warp-validity was applied — the defect
        became indistinguishable from a clean label.

        The trade-off is that a candidate photographed too tightly to cover
        the whole label also scores here. That is not a false alarm worth
        suppressing: it is a capture that cannot be verified, and it is
        reported with the same "outline does not match" wording.
        """
        g_sil = self._label_region_mask(golden_gray_raw)
        a_sil = self._label_region_mask(cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY))
        if g_sil is None or a_sil is None:
            return None, None
        g_area = int(np.count_nonzero(g_sil))
        if g_area < 500:
            return None, None
        diff = cv2.bitwise_xor(g_sil, a_sil)
        tol = self.silhouette_edge_tolerance_px
        if tol > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1,) * 2)
            band = cv2.subtract(cv2.dilate(g_sil, k), cv2.erode(g_sil, k))
            diff = cv2.bitwise_and(diff, cv2.bitwise_not(band))
        # Drop specks so sensor noise along the outline cannot add up.
        diff = cv2.morphologyEx(diff, cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        return float(np.count_nonzero(diff)) / g_area, diff

    # -- app18: per-side print-margin (cutting) check -----------------------
    PRINT_MARGIN_SIDES = ("left", "right", "top", "bottom")

    @staticmethod
    def _erode_inward(mask, radius: int):
        """Erode a mask so that the IMAGE BORDER erodes too.

        cv2.erode's default border value for erosion is +inf, so a mask that
        runs to the edge of the frame is not pulled in there at all. Every
        crop this pipeline handles is cropped flush to the label, so the
        naive call is a no-op exactly where it matters: it leaves the label's
        own dark cut edge in the mask, that edge gets read as print, and all
        four margins come out 0. Padding with zeros first fixes it.
        """
        if radius <= 0:
            return mask
        p = radius + 1
        padded = cv2.copyMakeBorder(mask, p, p, p, p, cv2.BORDER_CONSTANT, value=0)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        eroded = cv2.erode(padded, k)
        return eroded[p:p + mask.shape[0], p:p + mask.shape[1]]

    def _print_content_mask(self, gray_raw: np.ndarray, silhouette: np.ndarray):
        """The PRINT inside the label, as opposed to the label's silhouette.

        Otsu is taken over only the pixels inside the eroded silhouette, so
        the background the label sits on cannot drag the threshold around,
        and whichever class is the MINORITY there is taken as ink -- print
        covers a minority of a label by construction, and that holds for dark
        text on a light substrate and for light text on a dark one alike.
        Blobs below print_margin_min_ink_blob_px are dropped so weave texture
        and sensor speckle cannot extend the print's bounding box.

        Returns None when nothing survives, so the caller can skip the check
        rather than measure a margin against noise.
        """
        def _build():
            inner = self._erode_inward(silhouette, self.print_margin_ink_erosion_px)
            vals = gray_raw[inner > 0]
            if vals.size < 200:
                return None
            thr, _ = cv2.threshold(vals.reshape(-1, 1), 0, 255,
                                   cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            dark = cv2.bitwise_and(((gray_raw <= thr).astype(np.uint8) * 255), inner)
            light = cv2.bitwise_and(((gray_raw > thr).astype(np.uint8) * 255), inner)
            ink = dark if np.count_nonzero(dark) <= np.count_nonzero(light) else light
            ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN,
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
            n, lab, stats, _ = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), 8)
            keep = np.zeros_like(ink)
            for i in range(1, n):
                if stats[i, cv2.CC_STAT_AREA] >= self.print_margin_min_ink_blob_px:
                    keep[lab == i] = 255
            return keep if np.count_nonzero(keep) >= 50 else None

        return self._memo("print_ink", gray_raw, _build)

    @staticmethod
    def _mask_bbox(mask):
        ys, xs = np.nonzero(mask)
        if xs.size == 0:
            return None
        return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())

    @timed("print_margins")
    def _print_margins(self, golden_gray_raw: np.ndarray, aligned_bgr: np.ndarray):
        """Per-side clearance between the print and each label edge.

        Returns a dict (see Gate2Result.print_margin_*) or None when the
        geometry could not be established.

        Everything is measured in the LABEL's own axes: the golden's
        minAreaRect angle is normalised into (-45, 45] and both silhouettes
        and the print mask are rotated by it about the rect centre, onto a
        canvas big enough that nothing is clipped. Rotating by the minimal
        angle keeps "right" meaning the right-hand end of the golden as
        printed, so the four numbers read the way someone looking at the
        label would describe them.

        The print bbox is taken from the GOLDEN only, and deliberately so:
        registration has already aligned the candidate's content onto it, so
        the golden's print bbox is where the candidate's print is too. What
        differs between the two is the label OUTLINE around that print, which
        is precisely what a mis-cut changes.
        """
        g_sil = self._label_region_mask(golden_gray_raw)
        a_sil = self._label_region_mask(cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY))
        if g_sil is None or a_sil is None:
            return None
        ink = self._print_content_mask(golden_gray_raw, g_sil)
        if ink is None:
            return None

        contours, _ = cv2.findContours(g_sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(max(contours, key=cv2.contourArea))
        if ang > 45:
            ang -= 90
        elif ang < -45:
            ang += 90

        h, w = g_sil.shape[:2]
        diag = int(np.ceil(np.hypot(w, h))) + 2
        M = cv2.getRotationMatrix2D((float(cx), float(cy)), float(ang), 1.0)
        M[0, 2] += diag / 2.0 - cx
        M[1, 2] += diag / 2.0 - cy

        def _rot(m):
            return cv2.warpAffine(m, M, (diag, diag), flags=cv2.INTER_NEAREST,
                                  borderValue=0)

        pb = self._mask_bbox(_rot(ink))
        gb = self._mask_bbox(_rot(g_sil))
        cb = self._mask_bbox(_rot(a_sil))
        if pb is None or gb is None or cb is None:
            return None

        golden = {"left": pb[0] - gb[0], "top": pb[1] - gb[1],
                  "right": gb[2] - pb[2], "bottom": gb[3] - pb[3]}
        cand = {"left": pb[0] - cb[0], "top": pb[1] - cb[1],
                "right": cb[2] - pb[2], "bottom": cb[3] - pb[3]}
        # A golden whose own print already touches an edge gives that side no
        # allowance at all; treating that as "always cut" would be nonsense,
        # so such a side is excluded from the verdict (reported as None).
        usable = [s for s in self.PRINT_MARGIN_SIDES if golden[s] > 0]
        if not usable:
            return None
        shift = {s: golden[s] - cand[s] for s in self.PRINT_MARGIN_SIDES}
        worst_side = min(usable, key=lambda s: cand[s])
        shift_side = max(self.PRINT_MARGIN_SIDES, key=lambda s: abs(shift[s]))
        return {
            "golden": {s: int(golden[s]) for s in self.PRINT_MARGIN_SIDES},
            "candidate": {s: int(cand[s]) for s in self.PRINT_MARGIN_SIDES},
            "shift": {s: int(shift[s]) for s in self.PRINT_MARGIN_SIDES},
            "usable_sides": usable,
            "worst_side": worst_side,
            "worst_px": float(cand[worst_side]),
            "max_shift_px": float(abs(shift[shift_side])),
            "shift_side": shift_side,
            "ink_mask": ink,
        }

    @timed("register_orb")
    def register(self, golden_gray: np.ndarray, candidate_gray: np.ndarray):
        h, w = golden_gray.shape[:2]

        golden_fg = self._memo("orb_fg", golden_gray, lambda: self._foreground_mask(golden_gray))
        cand_fg = self._memo("orb_fg", candidate_gray, lambda: self._foreground_mask(candidate_gray))

        # app17: bucketed detection spreads keypoints over the label
        # instead of letting the single highest-texture element own them
        # (measured 92.1% on one QR code alone, which pinned the fit there
        # and left the far end of the label unconstrained).
        if self.orb_bucket_enabled:
            kp1, des1 = self._memo(
                "orb_b", golden_gray, lambda: self._detect_orb_bucketed(golden_gray, golden_fg)
            )
            kp2, des2 = self._memo(
                "orb_b", candidate_gray, lambda: self._detect_orb_bucketed(candidate_gray, cand_fg)
            )
        else:
            kp1, des1 = self._memo(
                "orb", golden_gray, lambda: self.orb.detectAndCompute(golden_gray, golden_fg)
            )
            kp2, des2 = self._memo(
                "orb", candidate_gray, lambda: self.orb.detectAndCompute(candidate_gray, cand_fg)
            )

        n_golden_keypoints = len(kp1) if kp1 is not None else 0
        if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
            return None, 0, n_golden_keypoints

        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        matches = bf.knnMatch(des1, des2, k=2)

        good = []
        for m_n in matches:
            if len(m_n) != 2:
                continue
            m, n = m_n
            if m.distance < 0.75 * n.distance:      # Lowe's ratio test
                good.append(m)

        if len(good) < self.min_good_matches:
            return None, len(good), n_golden_keypoints

        src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

        # A fabric ribbon photographed free-hand is close to planar but not
        # perfectly rigid (it can bow/fold slightly), and match counts are
        # modest/noisy. A full projective homography fit to sparse, noisy
        # matches can overfit into local shear/skew artifacts even when its
        # overall bounding area looks "sane". A similarity/rigid transform
        # (rotation + uniform scale + translation) is far more stable in
        # this regime, so we use it by default, and only trust a full
        # homography when the RANSAC fit is very well-constrained (high
        # inlier ratio + a healthy absolute inlier count) — i.e. genuinely
        # justified perspective correction ("tilt", per the deck) rather
        # than noise fit to a handful of points.
        A, affine_inlier_mask = cv2.estimateAffinePartial2D(
            dst_pts, src_pts, method=cv2.RANSAC, ransacReprojThreshold=5.0
        )
        H_affine = np.vstack([A, [0, 0, 1]]).astype(np.float64) if A is not None else None

        # NOTE: estimateAffinePartial2D can return a "successful" fit off as
        # few as 2 RANSAC inliers -- the bare minimum for a 4-DOF similarity,
        # with no redundancy to catch a wrong answer (observed: a 2-inlier fit
        # giving a ~99 deg rotation, silently accepted). Gating on inlier
        # count was tried and measured WORSE end-to-end: rejecting weak fits
        # sends those pairs to the geometric fallback, which aligns clean
        # golden-vs-golden pairs less well, which inflates the clean baseline
        # the per-sample threshold is calibrated from -- raising the bar real
        # defects must clear. On zara that raised the threshold 0.0225 ->
        # 0.0523 against a defect signal of 0.042-0.070 and cost 7 true
        # positives. Left ungated deliberately; see _adaptive_threshold.

        H_proj, proj_inlier_mask = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 5.0)
        num_inliers = int(proj_inlier_mask.sum()) if proj_inlier_mask is not None else 0
        inlier_ratio = num_inliers / len(good) if good else 0.0

        use_projective = (
            H_proj is not None
            and self._is_sane_homography(H_proj, w, h)
            and num_inliers >= 40
            and inlier_ratio >= 0.6
        )

        if use_projective:
            return H_proj, len(good), n_golden_keypoints
        if H_affine is not None:
            return H_affine, len(good), n_golden_keypoints
        if H_proj is not None and self._is_sane_homography(H_proj, w, h):
            return H_proj, len(good), n_golden_keypoints
        return None, len(good), n_golden_keypoints

    # -- Step 0: Illumination (background-shading) normalization -----------
    @timed("illum_normalize")
    def _normalize_illumination(self, img_bgr: np.ndarray) -> np.ndarray:
        """Flattens uneven SCENE lighting (a brightness gradient across the
        frame, vignetting, a shadow falling across one side of the label)
        by estimating a smooth "background" brightness field and dividing
        the image by it — the standard background/flat-field correction
        used on photographed documents, applied here to both golden and
        candidate before anything else (registration, masking, CLAHE,
        SSIM/diff) sees them.

        Two deliberate deviations from the plainest version of this
        technique (estimate a blurred "background" and divide the raw BGR
        image by it directly):

        1. Done on LAB's L (lightness) channel only, not raw BGR. Dividing
           each of B/G/R independently risks a colour cast: the "background"
           is only ever an ESTIMATE, and any per-channel estimation error
           (the blur doesn't attenuate each channel identically on a
           non-neutral background) shows up as a hue shift once divided
           back out. Confining the correction to L leaves hue/saturation
           (a/b) untouched — worth being careful about here specifically
           since Shade_color is itself one of the trained defect classes
           this pipeline needs to keep being able to catch; a preprocessing
           step that could itself introduce a colour cast would work
           directly against that.
        2. The background estimate is built at a FIXED resolution
           (illum_normalize_bg_size, default 250px) regardless of the
           input's own size, so the blur kernel's effective radius stays a
           near-global smoothing whether the crop is 300px or 3000px,
           instead of needing a different kernel size picked per input
           resolution.

        The output scale (illum_normalize_target_scale) is a fixed
        constant, not adapted per image, quite deliberately: a pixel that
        exactly matches its own local background estimate has ratio ~1.0
        regardless of how bright or dim the original photo was — the
        division already cancels out overall exposure — so a fixed target
        just picks what grey level "this is background" maps to, the same
        for every capture.
        """
        if not self.illum_normalize_enabled:
            return img_bgr

        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)

        size = max(16, int(self.illum_normalize_bg_size))
        win = max(1, int(self.illum_normalize_blur_kernel))
        win = win if win % 2 == 1 else win + 1

        small = cv2.resize(l_channel, (size, size), interpolation=cv2.INTER_AREA)
        background = cv2.GaussianBlur(small, (win, win), 0)
        background = cv2.resize(
            background, (l_channel.shape[1], l_channel.shape[0]), interpolation=cv2.INTER_LINEAR
        )

        l_corrected = cv2.divide(l_channel, background, scale=self.illum_normalize_target_scale)

        # app17 noise guard. This division is only meaningful where the
        # pixel carries signal ABOVE its local background. Where the region
        # is nearly uniform -- bare background, an unprinted margin, or a
        # mis-detected patch of the mat -- the background estimate IS the
        # signal, the ratio hovers around 1.0, and the division amplifies
        # nothing but sensor noise, up to full contrast. Observed on a
        # false-positive detection of the background mat: the anomaly map
        # became a solid field of amplified noise and Gate 2 reported
        # severity_frac=0.615 for it.
        #
        # Fade the correction out wherever the local standard deviation
        # falls below illum_min_local_contrast grey levels, so flat areas
        # pass through as ordinary (un-amplified) pixels while genuinely
        # printed areas keep the full correction.
        if self.illum_noise_guard_enabled and self.illum_min_local_contrast > 0:
            lf = l_channel.astype(np.float32)
            k = (31, 31)
            mean = cv2.blur(lf, k)
            sq = cv2.blur(lf * lf, k)
            local_std = np.sqrt(np.maximum(sq - mean * mean, 0.0))
            t = float(self.illum_min_local_contrast)
            # 1 where the region clearly carries detail, 0 where it is flat,
            # linear in between so there is no seam.
            w_corr = np.clip(local_std / max(t, 1e-6), 0.0, 1.0)[..., None][..., 0]
            # In the flat regions, fall back to a SMOOTHED copy of the
            # corrected channel -- not to the uncorrected one. Blending back
            # toward the raw channel was tried first and was much worse: the
            # correction rescales the whole channel to
            # illum_normalize_target_scale, so mixing raw and corrected
            # pixels puts a brightness step wherever the blend weight
            # changes, which SSIM then reads as a large defect (measured:
            # peak_intensity 1.28 -> 1.67 on a pair that should pass).
            # Smoothing instead removes the amplified noise while leaving
            # every level exactly where the correction put it, so flat INK
            # stays ink and flat BACKGROUND stays background -- a
            # distinction a contrast test alone cannot make.
            lc = l_corrected.astype(np.float32)
            smooth = cv2.GaussianBlur(lc, (0, 0), 1.5)
            blended = w_corr * lc + (1.0 - w_corr) * smooth
            l_corrected = np.clip(blended, 0, 255).astype(np.uint8)

        merged = cv2.merge([l_corrected, a_channel, b_channel])
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    @staticmethod
    @timed("gray_equalize")
    def _to_gray_equalized(img_bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(gray)

    @staticmethod
    @timed("match_illumination")
    def _match_illumination(reference_gray: np.ndarray, target_gray: np.ndarray) -> np.ndarray:
        """Histogram-match `target_gray` onto `reference_gray`'s tonal
        distribution. Free-hand phone photos rarely share identical exposure
        / white balance, and that alone can swamp SSIM/diff with a
        wall-to-wall "anomaly" that has nothing to do with real print
        defects. This keeps Gate 2 focused on genuine content differences.
        A fixed-light inspection rig would make this unnecessary in
        production, but it costs nothing and helps here regardless."""
        from skimage.exposure import match_histograms
        matched = match_histograms(target_gray, reference_gray)
        return matched.astype(np.uint8)

    # -- Step 1.5: Periodicity suppression -----------------------------------
    # See the deperiodize_* constructor docstrings above for the "why".
    # Numpy-only (no scipy dependency) frequency-domain notch filter that
    # strips whatever narrow frequency BINS (per-bin, direction-aware — see
    # _periodicity_keep_2d) the GOLDEN's own weave/sheen texture
    # concentrates its energy in, from both golden and candidate, before
    # either is handed to SSIM/diff.
    @staticmethod
    def _tukey_1d(n: int, alpha: float) -> np.ndarray:
        """Tapered-cosine (Tukey) window, hand-rolled so this doesn't need
        scipy just for a window function. alpha=0 -> all ones (rectangular,
        no taper); alpha=1 -> full Hann taper."""
        if n <= 1:
            return np.ones(max(n, 1), dtype=np.float64)
        alpha = float(np.clip(alpha, 0.0, 1.0))
        w = np.ones(n, dtype=np.float64)
        if alpha <= 0:
            return w
        edge = alpha * (n - 1) / 2.0
        idx = np.arange(n, dtype=np.float64)
        left = idx < edge
        right = idx > (n - 1 - edge)
        w[left] = 0.5 * (1 + np.cos(np.pi * (idx[left] / edge - 1)))
        w[right] = 0.5 * (1 + np.cos(np.pi * ((idx[right] - (n - 1 - edge)) / edge)))
        return w

    def _tukey_window_2d(self, shape: Tuple[int, int], alpha: float) -> np.ndarray:
        h, w = shape
        wy = self._tukey_1d(h, alpha)
        wx = self._tukey_1d(w, alpha)
        return np.outer(wy, wx).astype(np.float32)

    def _periodicity_keep_2d(self, magnitude: np.ndarray) -> np.ndarray:
        """Full-2D notch curve, same shape as `magnitude`: how much of each
        individual frequency BIN to KEEP (1.0 untouched .. 1-max_suppression
        fully notched).

        NOTE: an earlier version of this compared each bin against an
        AZIMUTHALLY-AVERAGED (radius-only) baseline instead of a local 2D
        one. That works for an isotropic weave, but a twill/satin fabric's
        ridges are directional — nearly all of their energy sits in one
        narrow angular wedge at a given radius — so averaging that wedge in
        with the rest of its ring (mostly ordinary background at that
        radius) dilutes it below any reasonable detection threshold.
        Measured on a real satin label: the radial approach found NOTHING
        to suppress anywhere (max ratio ~1x baseline), while this per-bin 2D
        version found peaks at up to ~13x their local neighborhood at
        exactly the label's own weave angles. A bin only gets suppressed
        when its OWN log-magnitude sits well above the log-magnitude of its
        immediate neighborhood (a smooth 2D blur of the log-spectrum, which
        tracks a natural image's gradual falloff at every angle
        independently); a real defect spreads its energy broadly across
        many bins/directions rather than concentrating it in a sharp 2D
        spot, so it doesn't trip this either."""
        logmag = np.log1p(magnitude)
        win = max(3, int(self.deperiodize_baseline_window) | 1)  # force odd
        baseline = cv2.blur(logmag, (win, win), borderType=cv2.BORDER_REPLICATE)
        gap = float(np.log(max(self.deperiodize_peak_ratio, 1.0001)))
        excess = np.clip((logmag - baseline - gap) / gap, 0.0, 4.0)
        suppression = (1.0 - np.exp(-excess)) * self.deperiodize_max_suppression
        keep = 1.0 - suppression

        h, w = magnitude.shape
        yy, xx = np.indices((h, w))
        r = np.sqrt((yy - (h - 1) / 2.0) ** 2 + (xx - (w - 1) / 2.0) ** 2)
        keep[r < self.deperiodize_min_radius_px] = 1.0   # never touch large-scale/near-DC content
        return keep.astype(np.float32)

    def _build_periodicity_mask(self, golden_crop_f32: np.ndarray) -> Optional[np.ndarray]:
        """Derive the notch mask from the GOLDEN crop alone (never the
        candidate) — see the deperiodize_enabled docstring for why."""
        h, w = golden_crop_f32.shape
        if h < 16 or w < 16:
            return None
        window = self._tukey_window_2d((h, w), self.deperiodize_edge_taper)
        spectrum = np.fft.fftshift(np.fft.fft2(golden_crop_f32 * window))
        return self._periodicity_keep_2d(np.abs(spectrum))

    @timed("deperiodize_fft")
    def _suppress_periodic_pair(
        self, golden_gray: np.ndarray, aligned_gray: np.ndarray, mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Removes the label's own periodic/semi-periodic background
        texture from both grayscale images, restricted to (a padded box
        around) the region actually being compared, and leaves everything
        else byte-for-byte unchanged. Returns (golden_gray, aligned_gray)
        untouched if the compared region is too small for a meaningful
        spectrum, or if disabled."""
        if not self.deperiodize_enabled:
            return golden_gray, aligned_gray

        ys, xs = np.where(mask > 0)
        if ys.size == 0:
            return golden_gray, aligned_gray
        pad = 4
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(golden_gray.shape[0], int(ys.max()) + pad + 1)
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(golden_gray.shape[1], int(xs.max()) + pad + 1)
        if (y1 - y0) < 16 or (x1 - x0) < 16:
            return golden_gray, aligned_gray

        g_crop = golden_gray[y0:y1, x0:x1].astype(np.float32)
        a_crop = aligned_gray[y0:y1, x0:x1].astype(np.float32)

        # Cached per golden-crop content: the notch mask only depends on the
        # golden, so repeated candidates (best-of-N goldens, synthetic
        # threshold-calibration probes) reuse it instead of re-deriving it
        # every call.
        keep_2d = self._memo(
            "periodicity_mask", golden_gray[y0:y1, x0:x1],
            lambda: self._build_periodicity_mask(g_crop),
        )
        if keep_2d is None:
            return golden_gray, aligned_gray

        window = self._tukey_window_2d(g_crop.shape, self.deperiodize_edge_taper)

        def _filtered(crop: np.ndarray) -> np.ndarray:
            spectrum = np.fft.fftshift(np.fft.fft2(crop * window))
            spectrum *= keep_2d
            out = np.fft.ifft2(np.fft.ifftshift(spectrum)).real
            return np.clip(out, 0, 255).astype(np.uint8)

        golden_out = golden_gray.copy()
        aligned_out = aligned_gray.copy()
        golden_out[y0:y1, x0:x1] = _filtered(g_crop)
        aligned_out[y0:y1, x0:x1] = _filtered(a_crop)
        return golden_out, aligned_out

    # -- Step 2: Perceptual comparison --------------------------------------
    @timed("ssim_map")
    def _ssim_map(self, golden_gray: np.ndarray, aligned_gray: np.ndarray):
        """SSIM map + mean score, computed with OpenCV box filters.

        Mathematically identical to
        `skimage.metrics.structural_similarity(..., full=True)` for the
        uniform-window (gaussian_weights=False) case used here -- same
        unbiased covariance normalization, same C1/C2, same border
        handling (scipy's 'reflect' == cv2.BORDER_REFLECT), and the same
        border crop when averaging. Verified elementwise against skimage
        on real sample data. Swapped in purely for speed: skimage routes
        through scipy.ndimage.uniform_filter, which profiled as the single
        largest cost in the whole comparison (~32%); cv2.boxFilter does the
        same separable-window sum several times faster.
        """
        win = self.ssim_win_size
        ksize = (win, win)
        border = cv2.BORDER_REFLECT
        X = golden_gray.astype(np.float64)
        Y = aligned_gray.astype(np.float64)

        def filt(img):
            return cv2.boxFilter(img, -1, ksize, normalize=True, borderType=border)

        ux, uy = filt(X), filt(Y)
        uxx, uyy, uxy = filt(X * X), filt(Y * Y), filt(X * Y)

        NR = win ** 2
        cov_norm = NR / (NR - 1)                 # unbiased covariance
        vx = cov_norm * (uxx - ux * ux)
        vy = cov_norm * (uyy - uy * uy)
        vxy = cov_norm * (uxy - ux * uy)

        data_range = 255.0                        # uint8 inputs
        C1 = (0.01 * data_range) ** 2
        C2 = (0.03 * data_range) ** 2

        full_map = ((2 * ux * uy + C1) * (2 * vxy + C2)) / (
            (ux * ux + uy * uy + C1) * (vx + vy + C2)
        )

        pad = (win - 1) // 2                      # skimage crops the border
        score = float(full_map[pad:-pad, pad:-pad].mean()) if pad else float(full_map.mean())
        return score, full_map

    @timed("diff_map")
    def _diff_map(self, golden_gray: np.ndarray, aligned_gray: np.ndarray):
        diff = cv2.absdiff(golden_gray, aligned_gray)
        _, thresh = cv2.threshold(diff, self.diff_noise_floor, 255, cv2.THRESH_BINARY)
        return diff, thresh

    @staticmethod
    def _foreground_area(mask: np.ndarray) -> int:
        return int(np.count_nonzero(mask))

    @timed("gate2_content")
    def inspect(self, golden_bgr: np.ndarray, candidate_bgr: np.ndarray) -> Gate2Result:
        reasons: List[str] = []
        # app17 captures debug arrays from the very first stage (the warp
        # validity mask and the locally-refined alignment), which happen
        # before the point where app16 first created this dict — so it is
        # created here instead.
        self._debug = {}

        # Flatten uneven scene lighting on BOTH images before anything else
        # (registration/ORB, masking, CLAHE, SSIM/diff) ever sees them —
        # everything below reads these same (reassigned) local names, so
        # it inherits the correction automatically. See
        # _normalize_illumination()'s docstring for the technique.
        golden_bgr = self._normalize_illumination(golden_bgr)
        candidate_bgr = self._normalize_illumination(candidate_bgr)

        golden_gray_raw = cv2.cvtColor(golden_bgr, cv2.COLOR_BGR2GRAY)
        cand_gray_raw = cv2.cvtColor(candidate_bgr, cv2.COLOR_BGR2GRAY)

        H, n_matches, n_golden_keypoints = self.register(golden_gray_raw, cand_gray_raw)
        h, w = golden_bgr.shape[:2]

        if H is None:
            # ORB had too few/no good matches to solve for the transform
            # itself (common on this low-texture, repetitive-weave fabric,
            # especially across large rotations). Never fall back to a
            # plain resize — it ignores rotation entirely and stretches the
            # candidate non-uniformly onto the golden's canvas, which is
            # actively misleading for a ~90 deg-rotated photo. Instead,
            # recover rotation+scale+translation geometrically from each
            # image's own minAreaRect (Gate-1 style).
            golden_rect = self._tight_label_rect(golden_gray_raw)
            aligned_bgr = self._geometric_align(golden_gray_raw, golden_rect, candidate_bgr, (w, h))
            if aligned_bgr is None:
                reasons.append(
                    f"Feature-based registration failed (matches={n_matches}) and "
                    f"minAreaRect-based geometric alignment also failed (no label "
                    f"contour found); Gate 2 cannot reliably compare this pair."
                )
                aligned_bgr = np.zeros_like(golden_bgr)
            else:
                reasons.append(
                    f"Feature-based registration failed (matches={n_matches}); "
                    f"used minAreaRect-based geometric alignment (rotation + scale + "
                    f"translation) instead."
                )
        else:
            aligned_bgr = cv2.warpPerspective(candidate_bgr, H, (w, h))

        # -- app17: where does the warped candidate actually have data? ----
        # Built from the transform itself rather than approximated by
        # eroding the golden's mask inward a fixed amount. See
        # _warp_validity(); a median 12.8% of app16's anomaly energy sat in
        # the band this removes.
        warp_valid = None
        if self.warp_validity_enabled:
            warp_valid = self._warp_validity(candidate_bgr.shape, (h, w), H, aligned_bgr)
            self._dbg("warp_valid", warp_valid)

        # -- app17: piecewise translation refinement -----------------------
        # The global transform is fitted once for the whole label and so
        # leaves a residual that varies across it (measured: 2.5x larger
        # spread on rejected pairs than accepted ones). Refine per tile,
        # capped and response-gated so a real defect cannot be aligned
        # away. See _local_refine().
        local_refine_rms = None
        local_refine_spread = None
        if self.local_refine_enabled:
            aligned_bgr, local_refine_rms, local_refine_spread = self._local_refine(
                golden_gray_raw, aligned_bgr, warp_valid
            )
            self._dbg("aligned_after_local_refine", aligned_bgr)

        # -- app17: does the label have the right SHAPE? -------------------
        # Computed here, off the final aligned image, because every mask
        # built further down is an INTERSECTION of the two silhouettes and
        # therefore cannot see a shape difference at all. See
        # _silhouette_difference().
        silhouette_diff_frac = None
        if self.silhouette_check_enabled:
            silhouette_diff_frac, sil_diff_mask = self._silhouette_difference(
                golden_gray_raw, aligned_bgr
            )
            self._dbg("silhouette_diff", sil_diff_mask)

        # -- app18: is the PRINT cut off? ----------------------------------
        # Measured here for the same reason as the silhouette check above --
        # it needs the final aligned image -- but it answers a different
        # question. The silhouette check asks "is this label the wrong
        # shape"; this asks "has the print run past the label's edge", which
        # is the fault as an operator would describe it, and it is scored
        # against the clearance the GOLDEN itself leaves on each side rather
        # than against any tuned area fraction. See _print_margins().
        print_margin = None
        if self.print_margin_check_enabled:
            print_margin = self._print_margins(golden_gray_raw, aligned_bgr)
            if print_margin is not None:
                self._dbg("print_ink_mask", print_margin["ink_mask"])

        # NOTE: an ECC-based sub-pixel refinement pass was tried here (fit a
        # secondary affine correction after the initial homography/affine,
        # to squeeze out the residual misalignment a sparse ORB fit leaves
        # behind on a heavily-rotated handheld shot). It measurably helped
        # the one high-skew case it was designed around (SSIM 0.41 -> 0.49),
        # even when gated to only keep the refinement if it improved this
        # pipeline's own SSIM metric — but that same gate then INCREASED
        # severity_frac on several confirmed-clean captures elsewhere
        # (sparse_clean_1 0.040 -> 0.065, sparse_clean_2 0.031 -> 0.083),
        # i.e. it made the false-positive problem worse on net across the
        # broader test set, not better. Reverted rather than shipped with a
        # known regression; see the conversation for the numbers. The
        # variability this was meant to fix (same physical label scoring
        # anywhere from severity 0.0008 to 0.076 run to run) is addressed
        # instead by ADAPTIVE_SAFETY_MULTIPLIER below and the threshold
        # chosen for GATE2_KWARGS.

        golden_gray = self._to_gray_equalized(golden_bgr)
        aligned_gray = self._to_gray_equalized(aligned_bgr)
        aligned_gray = self._match_illumination(golden_gray, aligned_gray)

        # Build a shared foreground mask so SSIM is evaluated on the label
        # content itself, not on background pixels or warp-induced border
        # differences. This is the main guard against clean augmented samples
        # looking artificially dissimilar.
        #
        # Extract each mask via the same connected-component-aware contour
        # method _tight_label_rect/Gate 1 use (StructuralGate._binarize +
        # largest-contour fill) on the RAW (pre-CLAHE) grayscale, rather
        # than a raw per-pixel Otsu threshold on the CLAHE-equalized image
        # -- the per-pixel version can't distinguish "this pixel happens to
        # be bright/dark" from "this pixel is part of the label", so a
        # textured background (wood grain under a dark ribbon) gets
        # partially classified as foreground too. A single-largest-contour
        # fill can't make that mistake: isolated background texture never
        # forms one blob as large as the label itself.
        golden_fg = None
        if self.use_contour_mask:
            golden_fg = self._label_region_mask(golden_gray_raw)
        if golden_fg is None:
            _, golden_fg = cv2.threshold(golden_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            golden_fg_frac = (golden_fg > 0).mean()
            if golden_fg_frac > 0.5:
                golden_fg = cv2.bitwise_not(golden_fg)

        # Debug capture: every intermediate mask/map, keyed by pipeline
        # step, stashed on the instance (never returned via Gate2Result,
        # zero-cost for normal callers -- just a dict of small arrays
        # overwritten every call). Lets a debug script render "what did
        # each step actually produce" for a specific case without
        # re-deriving the pipeline by hand and risking it drifting from
        # what inspect() really does.
        self._dbg("illum_normalized_golden", golden_bgr)
        self._dbg("illum_normalized_candidate", candidate_bgr)
        self._dbg("golden_fg_raw", golden_fg)

        aligned_fg = None
        if self.use_contour_mask:
            aligned_fg = self._label_region_mask(cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY))
        if aligned_fg is None:
            _, aligned_fg = cv2.threshold(aligned_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            aligned_fg_frac = (aligned_fg > 0).mean()
            if aligned_fg_frac > 0.5:
                aligned_fg = cv2.bitwise_not(aligned_fg)

        # Despeckle BEFORE dilating: on a low-contrast/textured background
        # (e.g. a dark ribbon on a wood-grain table), CLAHE equalization
        # boosts local contrast in the background's own texture almost as
        # much as in the label's weave, so Otsu misclassifies scattered
        # background speckle as foreground. Dilating that speckle first (the
        # old behavior) merges it into solid blobs and can swallow nearly
        # the whole frame as "foreground" (observed: ~95-99% on a sample
        # with a wood-grain backdrop, vs ~30% on a plain-backdrop sample).
        # An opening first strips the isolated speckle while leaving the
        # much larger, coherent label blob intact for the dilation to grow.
        despeckle_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        golden_fg_opened = cv2.morphologyEx(golden_fg, cv2.MORPH_OPEN, despeckle_kernel)
        aligned_fg_opened = cv2.morphologyEx(aligned_fg, cv2.MORPH_OPEN, despeckle_kernel)
        # Guard: if the label itself is thin/small enough that opening wipes
        # it out entirely, fall back to the pre-opening mask rather than
        # comparing against nothing.
        if self._foreground_area(golden_fg_opened) > 0:
            golden_fg = golden_fg_opened
        if self._foreground_area(aligned_fg_opened) > 0:
            aligned_fg = aligned_fg_opened

        self._dbg("aligned_fg_raw", aligned_fg)
        self._dbg("golden_fg_despeckled", golden_fg)
        self._dbg("aligned_fg_despeckled", aligned_fg)

        fg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        golden_fg = cv2.dilate(golden_fg, fg_kernel, iterations=2)
        aligned_fg = cv2.dilate(aligned_fg, fg_kernel, iterations=2)
        comparison_mask = cv2.bitwise_and(golden_fg, aligned_fg)
        if self._foreground_area(comparison_mask) == 0:
            comparison_mask = golden_fg
        # Pull the compared region in from the label's own outer edge before
        # any hotspot/severity accounting uses it. The outermost fabric
        # margin is where a registration residual (rotation/scale/warp,
        # never perfectly zero) displaces pixels the most, and where
        # warpPerspective's own edge interpolation differs most from the
        # golden's un-warped edge — neither is a real defect, but both read
        # as one. This bites hardest on SMALLER crops (e.g. several labels
        # detected in one frame, each only a few hundred px across) where
        # that edge band is a much bigger fraction of the whole label.
        # Measured: on repeated live captures of one multi-label frame,
        # max_hotspot_area_frac hit 0.96-0.99 (basically the whole label)
        # on pairs with no visible difference, purely from this edge effect.
        # 13x13/1 iteration recovers most of that without eating into a real
        # defect sitting away from the edge.
        comparison_mask = cv2.erode(
            comparison_mask,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.edge_erosion_kernel,) * 2),
            iterations=1,
        )
        if self._foreground_area(comparison_mask) == 0:
            comparison_mask = golden_fg
        # app17: and drop everything the warp had no candidate data for.
        # edge_erosion_kernel above pulls in from the GOLDEN's silhouette,
        # which says nothing about where the CANDIDATE's data stops -- the
        # two only coincide when the candidate happens to cover the golden
        # exactly. Intersecting the real validity mask is what actually
        # removes the warp-border band from the accounting.
        if warp_valid is not None:
            gated = cv2.bitwise_and(comparison_mask, warp_valid)
            if self._foreground_area(gated) > 0:
                comparison_mask = gated
        self._dbg("golden_fg_dilated", golden_fg)
        self._dbg("aligned_fg_dilated", aligned_fg)
        PROF.mark("~foreground_masks")
        self._dbg("comparison_mask", comparison_mask)

        # "Missing content" hard reject: warpPerspective/warpAffine fill any
        # pixel outside the candidate's actual field of view with pure
        # black (borderValue=(0,0,0)) — real photographed fabric never
        # lands on exactly (0,0,0), so this reliably distinguishes "no
        # source data here" from "legitimately dark content". When ORB
        # found a *confident* direct registration (H is not None — real
        # matched features, not the coarse minAreaRect fallback) and that
        # registration still leaves a chunk of the golden's label content
        # with no corresponding candidate pixels, that's not
        # alignment noise: it means the candidate's photo simply doesn't
        # cover part of the label the golden does, which for a
        # continuously-printed ribbon is itself a physical defect signature
        # (print rolled around / label cut short). Earlier this was folded
        # in as one more severity-weighted hotspot among several, but that
        # let the "best of many goldens" search dilute it away — a decisive
        # miss belongs in the same evidence pool as a decisive match, so this
        # rejects immediately instead, independent of severity_frac/
        # diff_severity_frac/max_hotspot_area_frac.
        no_data_mask = (np.all(aligned_bgr == 0, axis=2).astype(np.uint8)) * 255
        missing_content_mask = cv2.bitwise_and(golden_fg, no_data_mask)
        missing_content_area = self._foreground_area(missing_content_mask)
        golden_fg_area_raw = max(1, self._foreground_area(golden_fg))
        missing_content_area_frac = missing_content_area / golden_fg_area_raw
        missing_content_reject_area = max(
            self.min_hotspot_area * 3,
            int(self.missing_content_frac_reject_threshold * golden_fg_area_raw),
        )
        orb_confident = H is not None
        missing_content_reject = (
            self.missing_content_frac_check_enabled
            and orb_confident and missing_content_area >= missing_content_reject_area
        )
        if missing_content_reject:
            reasons.append(
                f"Confident ORB alignment ({n_matches} matches) leaves {missing_content_area}px "
                f"({100 * missing_content_area / golden_fg_area_raw:.1f}% of the label) of the golden's "
                f"content with no corresponding candidate data — the candidate's photo doesn't cover part "
                f"of the label the golden shows, consistent with a cut/rolled print defect. Rejected "
                f"immediately, independent of severity/diff scores."
            )

        weak_registration_required_matches = max(
            self.weak_registration_absolute_floor,
            self.weak_registration_match_ratio * n_golden_keypoints,
        )
        weak_registration_reject = (
            self.weak_registration_check_enabled
            and n_matches < weak_registration_required_matches
        )
        if weak_registration_reject:
            reasons.append(
                f"Weak registration: only {n_matches} good ORB matches out of {n_golden_keypoints} "
                f"keypoints found in the golden (need >= {weak_registration_required_matches:.0f} = "
                f"max({self.weak_registration_absolute_floor}, "
                f"{self.weak_registration_match_ratio:.0%} of golden's own keypoints)) — too few to "
                f"trust this alignment, so the severity/diff/SSIM numbers below cannot be relied on "
                f"either way. Rejected immediately rather than risk a defect (or a genuinely clean "
                f"label) being misjudged from a bad comparison geometry; recapture this candidate."
            )

        mask_for_ssim = cv2.erode(
            comparison_mask,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            iterations=1,
        )
        if self._foreground_area(mask_for_ssim) == 0:
            mask_for_ssim = comparison_mask

        # -- app17: equalise sharpness before anything compares them ------
        # Three consecutive captures of ONE unchanged label scored severity
        # 0.060 / 0.023 / 0.072 (PASS in the middle). The only measurement
        # that tracked the verdict was sharpness — Laplacian variance
        # 101.8 / 109.3 / 100.4. On print made of 1-2px strokes a sub-pixel
        # focus difference is a total structural mismatch to SSIM, so
        # softening the sharper image until both carry the same
        # high-frequency energy leaves only the difference in CONTENT.
        sharpness_ratio = None
        low_sharpness = False
        if self.blur_match_enabled:
            golden_gray, aligned_gray, sharpness_ratio = self._match_sharpness(
                golden_gray, aligned_gray, mask_for_ssim
            )
        elif self.sharpness_gate_enabled:
            eg = self._high_freq_energy(golden_gray, mask_for_ssim)
            ea = self._high_freq_energy(aligned_gray, mask_for_ssim)
            sharpness_ratio = (ea / eg) if eg > 1e-6 else None
        if self.sharpness_gate_enabled and sharpness_ratio is not None:
            # Blur matching removes a soft capture's systematic penalty, but
            # a capture soft ENOUGH has genuinely lost the detail the
            # comparison needs, and the honest answer is "re-capture", not
            # "defect". Reported, never a reject trigger on its own.
            low_sharpness = sharpness_ratio < self.sharpness_ratio_min
            if low_sharpness:
                reasons.append(
                    f"Capture sharpness is low: the candidate carries only "
                    f"{100 * sharpness_ratio:.0f}% of the golden's high-frequency detail "
                    f"(floor {100 * self.sharpness_ratio_min:.0f}%). Fine print is at or below "
                    f"this capture's resolution limit, so the scores below are less "
                    f"reliable than usual — re-capture in better focus before treating "
                    f"any of them as a defect."
                )
        self._dbg("blur_matched_golden", golden_gray)
        self._dbg("blur_matched_aligned", aligned_gray)

        # Strip the label's own periodic/semi-periodic weave-or-sheen
        # texture from both images before SSIM/diff ever see them — see
        # the deperiodize_enabled constructor docstring for the full
        # rationale. Everything downstream (masked_golden/masked_aligned,
        # the pre-SSIM blur, _ssim_map, and _diff_map further below, which
        # both still read the plain golden_gray/aligned_gray names) picks
        # this up automatically since it's a same-shape, same-dtype,
        # in-place-equivalent replacement of those two arrays.
        golden_gray, aligned_gray = self._suppress_periodic_pair(golden_gray, aligned_gray, mask_for_ssim)
        self._dbg("deperiodized_golden", golden_gray)
        self._dbg("deperiodized_aligned", aligned_gray)

        masked_golden = golden_gray.copy()
        masked_aligned = aligned_gray.copy()
        masked_aligned[mask_for_ssim == 0] = masked_golden[mask_for_ssim == 0]

        # A tiny amount of smoothing suppresses noise-only mismatches in the
        # augmented clean samples, but keeps the larger structural fault ROIs
        # visible enough for the hotspot logic to catch.
        #
        # (9,9), not the original (3,3): a woven-fabric label's own weave
        # texture is fine, high-frequency content, and any sub-pixel
        # registration residual (real handheld re-photographing noise, not a
        # defect) makes local SSIM disagree across the *entire* weave, not
        # just at a real defect — measured on repeated live golden-vs-golden
        # captures against a black backdrop: severity_frac up to 0.32 and
        # max_hotspot_area_frac up to 0.96 (i.e. ~all of the label flagged as
        # one "hot spot") on pairs that were visually identical. (3,3) wasn't
        # enough margin for this; (9,9) suppresses the weave-scale noise while
        # a real defect (typically tens of px across, e.g. a swapped
        # character or a missing stitch) still clears min_hotspot_area.
        masked_golden = cv2.GaussianBlur(masked_golden, (self.pre_ssim_blur_kernel,) * 2, 0)
        masked_aligned = cv2.GaussianBlur(masked_aligned, (self.pre_ssim_blur_kernel,) * 2, 0)

        ssim_score, ssim_map = self._ssim_map(masked_golden, masked_aligned)
        ssim_map = ssim_map.astype(np.float32)
        ssim_map[mask_for_ssim == 0] = 1.0

        diff_map, diff_thresh = self._diff_map(golden_gray, aligned_gray)

        # Low local SSIM -> anomaly
        ssim_defect_mask = ((ssim_map < self.ssim_defect_threshold) * 255).astype(np.uint8)

        self._dbg("mask_for_ssim", mask_for_ssim)
        self._dbg("ssim_map", ssim_map)
        self._dbg("ssim_defect_mask", ssim_defect_mask)
        self._dbg("diff_map", diff_map)
        self._dbg("diff_thresh", diff_thresh)

        # Step A: Merge SSIM + Diff masks (Union)
        step1_or = cv2.bitwise_or(ssim_defect_mask, diff_thresh)

        # Step B: Clip to the shared foreground overlap, not just the golden
        # foreground. This prevents border/interpolation artifacts from being
        # promoted to defects.
        step2_and = cv2.bitwise_and(step1_or, comparison_mask)

        # Step C: Remove tiny noise specks (Opening)
        kernel3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        step3_open = cv2.morphologyEx(step2_and, cv2.MORPH_OPEN, kernel3)

        # Step D: Fill gaps / merge nearby defect fragments (Closing)
        kernel9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        combined = cv2.morphologyEx(step3_open, cv2.MORPH_CLOSE, kernel9, iterations=2)

        self._dbg("step1_or", step1_or)
        self._dbg("step2_and_comparison_mask", step2_and)
        self._dbg("step3_open", step3_open)
        self._dbg("step4_combined_close", combined)

        combined_with_boxes = cv2.cvtColor(combined, cv2.COLOR_GRAY2BGR)
        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        PROF.mark("~defect_mask_morphology")
        hotspots: List[HotSpot] = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < self.min_hotspot_area:
                continue
            x, y, ww, hh = cv2.boundingRect(c)
            pad = 6
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(w, x + ww + pad), min(h, y + hh + pad)
            crop = aligned_bgr[y0:y1, x0:x1].copy()
            hotspots.append(HotSpot(bbox=(x0, y0, x1 - x0, y1 - y0), area=int(area), crop=crop))
            # Draw padded bounding box (Red) and write area size
            cv2.rectangle(combined_with_boxes, (x0, y0), (x1, y1), (0, 0, 255), 2)
            cv2.putText(combined_with_boxes, f"Area: {int(area)}", (x0, max(15, y0 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

            # plt.figure(figsize=(8, 6))
            # plt.imshow(cv2.cvtColor(combined_with_boxes, cv2.COLOR_BGR2RGB))
            # plt.title("HotSpot Bounding Boxes")
            # plt.axis('off')
            # plt.show()

        # Sort largest-first: biggest anomalies are usually most actionable
        hotspots.sort(key=lambda hs: hs.area, reverse=True)

        hotspot_area = sum(hs.area for hs in hotspots)
        reject_hotspot_area = max(self.min_hotspot_area * 3, int(0.01 * self._foreground_area(comparison_mask)))

        # -- Severity score: area-weighted local dissimilarity, independent of the
        # global SSIM value. This is what actually catches a localized real defect
        # (e.g. a missing stitch) that sits inside an otherwise well-matched label,
        # where the *global* SSIM stays high enough to dodge the check above, and
        # the hotspot *count* is indistinguishable from registration noise on a
        # clean sample (both can produce 6-9 small hotspots).
        fg_area = max(1, self._foreground_area(comparison_mask))
        weighted_severity = 0.0
        diff_weighted_severity = 0.0
        max_hotspot_area = 0
        # app17: mask of hotspots the shift test attributed to registration
        # slop. Used both to exclude them from the severity sums and to keep
        # them from setting peak_intensity.
        shift_explained_mask = np.zeros(ssim_map.shape[:2], np.uint8)
        shift_explained_count = 0
        shift_explained_area = 0
        # On a capture this soft, everything correlates with everything and
        # the shift test stops telling "same content, moved" from "different
        # content" — so switch it off rather than believe it. See
        # hotspot_shift_min_sharpness.
        shift_test_active = self.hotspot_shift_test_enabled
        if (shift_test_active and sharpness_ratio is not None
                and sharpness_ratio < self.hotspot_shift_min_sharpness):
            shift_test_active = False
            reasons.append(
                f"Hot-spot shift test disabled for this pair: capture sharpness "
                f"{100 * sharpness_ratio:.0f}% is below the {100 * self.hotspot_shift_min_sharpness:.0f}% "
                f"floor at which it can still tell displaced content from different content. "
                f"Every hot spot below is counted in full."
            )
        for hs in hotspots:
            x, y, ww, hh = hs.bbox
            local_ssim = ssim_map[y:y + hh, x:x + ww]
            local_diff = diff_map[y:y + hh, x:x + ww]
            # -- app17: is this hotspot merely displaced content? ----------
            # 64-68% of app16's anomaly energy sat on the boundary of the
            # golden's own print, because a sub-pixel residual at a 1-2px
            # stroke decorrelates it completely. Testing each hotspot for a
            # small explaining offset separates "the same mark, moved" from
            # "a different mark" -- position is allowed to vary within
            # hotspot_shift_tolerance_px, content is not. See
            # _shift_explains().
            if shift_test_active:
                pad = int(round(self.hotspot_shift_tolerance_px)) + 2
                gy0, gy1 = max(0, y - pad), min(ssim_map.shape[0], y + hh + pad)
                gx0, gx1 = max(0, x - pad), min(ssim_map.shape[1], x + ww + pad)
                if self._shift_explains(golden_gray[y:y + hh, x:x + ww],
                                        aligned_gray[gy0:gy1, gx0:gx1]):
                    hs.shift_explained = True
                    shift_explained_count += 1
                    shift_explained_area += int(hs.area)
                    shift_explained_mask[y:y + hh, x:x + ww] = 255
                    continue
                hs.shift_explained = False
            severity_weight = max(0.0, 1.0 - float(local_ssim.mean()))
            diff_weight = float(local_diff.mean()) / 255.0
            weighted_severity += hs.area * severity_weight
            diff_weighted_severity += hs.area * diff_weight
            max_hotspot_area = max(max_hotspot_area, hs.area)
        self._dbg("shift_explained_mask", shift_explained_mask)
        if shift_explained_count:
            reasons.append(
                f"{shift_explained_count} hot spot(s) ({shift_explained_area}px) matched the golden "
                f"once shifted by up to {self.hotspot_shift_tolerance_px:.0f}px — same content in a "
                f"slightly different place, i.e. registration slop rather than a defect. Excluded "
                f"from the severity/diff/max-hotspot scores below."
            )

        severity_frac = weighted_severity / fg_area
        diff_severity_frac = diff_weighted_severity / fg_area
        max_hotspot_frac = max_hotspot_area / fg_area
        hotspot_area_frac = hotspot_area / fg_area
        # Peak intensity: the single brightest point of the anomaly map,
        # unweighted by area — ssim_map is forced to 1.0 (perfect
        # similarity) outside the compared region (see mask_for_ssim
        # above), so this can never be pulled up by background/masked-out
        # pixels, only by a genuinely anomalous one inside the label.
        # app17: peak_intensity, with two changes to what it can see.
        #
        # (1) Hot spots the shift test explained are excluded. app16's
        #     peak_intensity fired at 1.91 on a visibly clean label while
        #     the label carrying a real loose thread reached only 1.61 —
        #     the artefact was literally stronger than the defect, and this
        #     is the statistic most exposed to it because it is a single
        #     pixel.
        # (2) intensity_percentile allows a high percentile instead of the
        #     absolute maximum. It defaults to 100.0, which IS the maximum
        #     and so reproduces app16 exactly; turn it down (99.5 is a
        #     sensible first try) to stop one outlying pixel deciding a
        #     verdict.
        anomaly_map = 1.0 - ssim_map
        if shift_test_active and np.any(shift_explained_mask):
            anomaly_map = anomaly_map.copy()
            anomaly_map[shift_explained_mask > 0] = 0.0
        if self.intensity_percentile >= 100.0:
            peak_intensity = float(anomaly_map.max())
        else:
            inside = anomaly_map[mask_for_ssim > 0]
            peak_intensity = float(
                np.percentile(inside, self.intensity_percentile)
            ) if inside.size else float(anomaly_map.max())

        overall_ssim_reject = (
            self.overall_ssim_check_enabled
            and ssim_score < self.overall_ssim_reject_threshold
            and hotspot_area >= reject_hotspot_area
        )
        if self.overall_ssim_check_enabled and ssim_score < self.overall_ssim_reject_threshold:
            if hotspot_area >= reject_hotspot_area:
                reasons.append(
                    f"Overall SSIM {ssim_score:.3f} below threshold "
                    f"{self.overall_ssim_reject_threshold} with {hotspot_area}px of hotspot evidence — "
                    f"print content does not match the golden reference closely enough."
                )
            else:
                reasons.append(
                    f"Overall SSIM {ssim_score:.3f} is below threshold, but hotspot evidence is too small "
                    f"({hotspot_area}px < {reject_hotspot_area}px) to reject."
                )
        # NOTE: a "hotspot count >= 10" reject trigger used to live here. It
        # was dropped: TP/TN hotspot-count distributions overlap too heavily
        # to discriminate real defects from registration/alignment noise
        # (observed means ~8 vs ~6-7), and on this dataset it was the
        # dominant cause of false positives (e.g. 13/13 of sample2's
        # remaining FPs had no other trigger fire). severity_frac,
        # max_hotspot_frac and diff_severity_frac below already catch
        # genuine concentrated defects without needing a raw hotspot count.

        severity_reject = self.severity_frac_check_enabled and severity_frac >= self.severity_frac_reject_threshold
        diff_severity_reject = (
            self.diff_severity_frac_check_enabled
            and diff_severity_frac >= self.diff_severity_frac_reject_threshold
        )
        max_hotspot_reject = (
            self.max_hotspot_frac_check_enabled
            and max_hotspot_frac >= self.max_hotspot_frac_reject_threshold
        )
        intensity_reject = self.intensity_check_enabled and peak_intensity >= self.intensity_reject_threshold
        silhouette_reject = (
            self.silhouette_check_enabled
            and silhouette_diff_frac is not None
            and silhouette_diff_frac >= self.silhouette_diff_reject_threshold
        )
        if silhouette_reject:
            reasons.append(
                f"Label OUTLINE does not match the golden: silhouette_diff_frac="
                f"{silhouette_diff_frac:.3f} (threshold {self.silhouette_diff_reject_threshold}) — "
                f"{100 * silhouette_diff_frac:.1f}% of the golden's area is covered by one label "
                f"but not the other, beyond a {self.silhouette_edge_tolerance_px}px position "
                f"tolerance. The print may match perfectly; the unit is cut to the wrong shape. "
                f"This is a separate axis from the severity/diff scores and does not share their "
                f"thresholds."
            )

        # -- app18: per-side print-margin (cutting) verdict ------------------
        # Two independent conditions off one measurement:
        #   cut     -- some side has no clearance left, so the print is (or is
        #              about to be) clipped by the label's own edge. The
        #              allowance is that side's clearance ON THE GOLDEN, so
        #              each side is judged against its own geometry.
        #   shifted -- nothing is cut, but the content has moved further than
        #              any genuine capture of this design ever did.
        print_margin_cut = False
        print_margin_shifted = False
        if print_margin is not None:
            allowance = self.print_margin_safety_px
            cut_sides = [
                s for s in print_margin["usable_sides"]
                if print_margin["candidate"][s] <= allowance
            ]
            print_margin_cut = bool(cut_sides)
            if print_margin_cut:
                detail = ", ".join(
                    f"{s} {print_margin['candidate'][s]}px left of the golden's "
                    f"{print_margin['golden'][s]}px (moved {print_margin['shift'][s]}px)"
                    for s in cut_sides
                )
                reasons.append(
                    f"PRINT IS CUT: the content has used up the clearance the golden leaves "
                    f"on the {' and '.join(cut_sides)} "
                    f"{'edge' if len(cut_sides) == 1 else 'edges'} — {detail}. Each side is "
                    f"judged against the gap the GOLDEN leaves on that same side, which is "
                    f"how far the print may drift there before the label's edge starts "
                    f"clipping it"
                    + (f" (less a {allowance:g}px safety margin)" if allowance else "")
                    + ". This is a separate axis from the severity/diff scores and does not "
                      "share their thresholds."
                )
            elif (self.print_margin_global_check_enabled
                  and print_margin["max_shift_px"] > self.print_margin_global_shift_px):
                print_margin_shifted = True
                side = print_margin["shift_side"]
                reasons.append(
                    f"PRINT IS MIS-POSITIONED: the content sits "
                    f"{print_margin['max_shift_px']:.0f}px further toward the {side} edge than "
                    f"the golden's (threshold {self.print_margin_global_shift_px:g}px). Nothing "
                    f"is clipped yet — {print_margin['candidate'][side]}px of the golden's "
                    f"{print_margin['golden'][side]}px clearance remains on that side — but the "
                    f"unit is printed or cut off-position by more than any genuine capture of "
                    f"this design."
                )
        if severity_reject or max_hotspot_reject:
            reasons.append(
                f"Localized textured defect evidence: severity_frac={severity_frac:.3f} "
                f"(threshold {self.severity_frac_reject_threshold}), "
                f"max_hotspot_frac={max_hotspot_frac:.3f} "
                f"(threshold {self.max_hotspot_frac_reject_threshold}) — "
                f"a concentrated, structurally dissimilar region was found even though "
                f"global SSIM/hotspot-count stayed in the 'clean-looking' range."
            )
        if diff_severity_reject:
            reasons.append(
                f"Localized flat/tonal defect evidence: diff_severity_frac={diff_severity_frac:.3f} "
                f"(threshold {self.diff_severity_frac_reject_threshold}) — a concentrated region "
                f"with a large raw pixel-value mismatch was found (e.g. missing print, swapped "
                f"solid patch/icon) that structural SSIM alone under-weights."
            )
        if intensity_reject:
            reasons.append(
                f"Peak anomaly intensity evidence: peak_intensity={peak_intensity:.3f} "
                f"(threshold {self.intensity_reject_threshold}) — the anomaly map's single brightest "
                f"point exceeds the intensity cutoff, regardless of how much area it covers."
            )
        if hotspots:
            reasons.append(f"{len(hotspots)} hot spot(s) require classification.")
        PROF.mark("~hotspot_analysis")

        # -- app17: withhold meaningless evidence -------------------------
        # Every number above is measured against the registration, so when
        # the registration itself cannot be trusted none of them is a
        # statement about the label. app16 reported them anyway: a
        # detection that was not a label at all (a bare patch of the
        # background mat — Gate 1 mask entirely black, 3 ORB matches
        # against a 145 floor) still produced severity_frac=0.615 and
        # peak_intensity=1.699, presented as defect evidence.
        #
        # The pair is still rejected — it cannot be verified, which is not
        # the same as being clean — but it is rejected for that reason
        # alone, and the misleading numbers are withdrawn rather than
        # offered as independent findings.
        registration_untrusted = bool(weak_registration_reject) or H is None
        if self.untrusted_registration_blocks_metrics and registration_untrusted:
            withheld = [
                name for name, fired in (
                    ("overall SSIM", overall_ssim_reject),
                    ("severity_frac", severity_reject),
                    ("max_hotspot_frac", max_hotspot_reject),
                    ("diff_severity_frac", diff_severity_reject),
                    ("peak_intensity", intensity_reject),
                    ("silhouette_diff_frac", silhouette_reject),
                    ("print_margin (cut)", print_margin_cut),
                    ("print_margin (shift)", print_margin_shifted),
                ) if fired
            ]
            overall_ssim_reject = False
            severity_reject = False
            max_hotspot_reject = False
            diff_severity_reject = False
            intensity_reject = False
            silhouette_reject = False
            # Both print-margin verdicts are read off the aligned outline, so
            # an untrusted alignment makes them measurements of the warp, not
            # of the label -- exactly the case this block exists to withhold.
            print_margin_cut = False
            print_margin_shifted = False
            reasons.append(
                "Registration could not be trusted for this pair"
                + (f" ({n_matches} good ORB matches)" if n_matches is not None else "")
                + ", so every score below is a measurement of the alignment rather than "
                  "of the label. Rejected as UNVERIFIABLE — re-capture rather than "
                  "treating this as a confirmed defect."
                + (f" Withheld: {', '.join(withheld)}." if withheld else "")
            )

        passed = not (
            overall_ssim_reject
            or severity_reject
            or max_hotspot_reject
            or diff_severity_reject
            or missing_content_reject
            or weak_registration_reject
            or intensity_reject
            or silhouette_reject
            or print_margin_cut
            or print_margin_shifted
        )

        PROF.mark("~verdict_assembly")
        return Gate2Result(
            passed=passed,
            reasons=reasons,
            aligned_candidate=aligned_bgr,
            ssim_score=float(ssim_score),
            ssim_map=ssim_map,
            diff_map=diff_map,
            combined_defect_mask=combined,
            hotspots=hotspots,
            homography=H,
            num_good_matches=n_matches,
            num_golden_keypoints=n_golden_keypoints,
            hotspot_area_frac=float(hotspot_area_frac),
            max_hotspot_area_frac=float(max_hotspot_frac),
            severity_frac=float(severity_frac),
            diff_severity_frac=float(diff_severity_frac),
            peak_intensity=float(peak_intensity),
            missing_content_area_frac=float(missing_content_area_frac),
            hotspot_area_px=int(hotspot_area),
            sharpness_ratio=(float(sharpness_ratio) if sharpness_ratio is not None else None),
            low_sharpness=bool(low_sharpness),
            registration_untrusted=bool(registration_untrusted),
            shift_explained_hotspots=int(shift_explained_count),
            shift_explained_area_px=int(shift_explained_area),
            local_refine_rms_px=(float(local_refine_rms) if local_refine_rms is not None else None),
            local_refine_spread_px=(float(local_refine_spread) if local_refine_spread is not None else None),
            silhouette_diff_frac=(float(silhouette_diff_frac) if silhouette_diff_frac is not None else None),
            print_margin_golden=(print_margin["golden"] if print_margin else None),
            print_margin_candidate=(print_margin["candidate"] if print_margin else None),
            print_margin_shift=(print_margin["shift"] if print_margin else None),
            print_margin_worst_side=(print_margin["worst_side"] if print_margin else None),
            print_margin_worst_px=(print_margin["worst_px"] if print_margin else None),
            print_margin_max_shift_px=(print_margin["max_shift_px"] if print_margin else None),
            print_margin_shift_side=(print_margin["shift_side"] if print_margin else None),
            thresholds={
                "overall_ssim_reject_threshold": self.overall_ssim_reject_threshold,
                "overall_ssim_check_enabled": self.overall_ssim_check_enabled,
                "severity_frac_reject_threshold": self.severity_frac_reject_threshold,
                "severity_frac_check_enabled": self.severity_frac_check_enabled,
                "max_hotspot_frac_reject_threshold": self.max_hotspot_frac_reject_threshold,
                "max_hotspot_frac_check_enabled": self.max_hotspot_frac_check_enabled,
                "diff_severity_frac_reject_threshold": self.diff_severity_frac_reject_threshold,
                "diff_severity_frac_check_enabled": self.diff_severity_frac_check_enabled,
                "missing_content_frac_reject_threshold": self.missing_content_frac_reject_threshold,
                "missing_content_frac_check_enabled": self.missing_content_frac_check_enabled,
                "reject_hotspot_area_px": int(reject_hotspot_area),
                "weak_registration_match_ratio": self.weak_registration_match_ratio,
                "weak_registration_absolute_floor": self.weak_registration_absolute_floor,
                "weak_registration_required_matches": weak_registration_required_matches,
                "weak_registration_check_enabled": self.weak_registration_check_enabled,
                "intensity_reject_threshold": self.intensity_reject_threshold,
                "intensity_check_enabled": self.intensity_check_enabled,
                # -- app17 --
                "intensity_percentile": self.intensity_percentile,
                "warp_validity_enabled": self.warp_validity_enabled,
                "warp_validity_erosion": self.warp_validity_erosion,
                "orb_bucket_enabled": self.orb_bucket_enabled,
                "orb_bucket_grid": self.orb_bucket_grid,
                "local_refine_enabled": self.local_refine_enabled,
                "local_refine_grid": self.local_refine_grid,
                "local_refine_max_shift": self.local_refine_max_shift,
                "local_refine_min_response": self.local_refine_min_response,
                "blur_match_enabled": self.blur_match_enabled,
                "sharpness_gate_enabled": self.sharpness_gate_enabled,
                "sharpness_ratio_min": self.sharpness_ratio_min,
                "hotspot_shift_test_enabled": self.hotspot_shift_test_enabled,
                "hotspot_shift_tolerance_px": self.hotspot_shift_tolerance_px,
                "hotspot_shift_min_ncc": self.hotspot_shift_min_ncc,
                "untrusted_registration_blocks_metrics": self.untrusted_registration_blocks_metrics,
                "illum_noise_guard_enabled": self.illum_noise_guard_enabled,
                "illum_min_local_contrast": self.illum_min_local_contrast,
                "hotspot_shift_min_sharpness": self.hotspot_shift_min_sharpness,
                "silhouette_check_enabled": self.silhouette_check_enabled,
                "silhouette_diff_reject_threshold": self.silhouette_diff_reject_threshold,
                "silhouette_edge_tolerance_px": self.silhouette_edge_tolerance_px,
                # -- app18 --
                "print_margin_check_enabled": self.print_margin_check_enabled,
                "print_margin_safety_px": self.print_margin_safety_px,
                "print_margin_global_check_enabled": self.print_margin_global_check_enabled,
                "print_margin_global_shift_px": self.print_margin_global_shift_px,
                "print_margin_ink_erosion_px": self.print_margin_ink_erosion_px,
                "print_margin_min_ink_blob_px": self.print_margin_min_ink_blob_px,
            },
        )


# --------------------------------------------------------------------------
# GATE 3 — ML Classifier for Hot Spots
# --------------------------------------------------------------------------

# WE HAVE TO CHANGE THESE CLASSES ACCORDING TO OUR CLASSES

DEFAULT_DEFECT_CLASSES = [
    "Ink Bleed",
    "Missing Stitch",
    "Lamination Scuff",
    "Text/Number Mismatch",
    "Blur",
]


class HeuristicHotSpotClassifier:
    """
    Zero-training-data fallback classifier. Uses simple, explainable image
    statistics computed on (golden_crop, candidate_crop) to guess a defect
    class. This is meant to keep the pipeline runnable end-to-end before a
    labeled defect-crop dataset exists to train `CNNHotSpotClassifier`.

    Swap this out for the CNN classifier below as soon as you have labeled
    hot-spot crops (a few hundred per class is usually enough to fine-tune).
    """

    def __init__(self, classes: Optional[List[str]] = None):
        self.classes = classes or DEFAULT_DEFECT_CLASSES

    @staticmethod
    def _color_stats(crop_bgr: np.ndarray):
        hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
        sat_mean = hsv[..., 1].mean()
        val_std = hsv[..., 2].std()
        return sat_mean, val_std

    @staticmethod
    def _edge_density(crop_bgr: np.ndarray) -> float:
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        return edges.mean() / 255.0

    @timed("hotspot_classify")
    def classify(self, hotspot: HotSpot, golden_crop: Optional[np.ndarray] = None):
        crop = hotspot.crop
        if crop.size == 0:
            return "Unclassified", 0.0

        sat_mean, val_std = self._color_stats(crop)
        edge_density = self._edge_density(crop)
        h, w = crop.shape[:2]
        aspect = w / max(h, 1)

        # Very rough, explainable rules — replace with a trained model.
        if sat_mean > 60 and val_std > 45:
            return "Ink Bleed", 0.55
        if edge_density > 0.18 and 0.4 < aspect < 2.5:
            return "Text/Number Mismatch", 0.55
        if val_std < 15 and edge_density < 0.05:
            return "Lamination Scuff", 0.5
        if edge_density < 0.08:
            return "Missing Stitch", 0.45
        return "Blur", 0.4




# --------------------------------------------------------------------------
# Orchestrator
# --------------------------------------------------------------------------

class LabelInspector:
    """
    Ties Gate 1 -> Gate 2 -> Gate 3 together exactly as specified in the
    deck: Gate 1 is a hard stop-gap; Gate 2 only runs if Gate 1 passes;
    Gate 3 classifies whatever hot spots Gate 2 finds.
    """

    def __init__(
        self,
        target_size_px: Tuple[float, float],
        gate1_kwargs: Optional[dict] = None,
        gate2_kwargs: Optional[dict] = None,
        classifier=None,
    ):
        self.gate1 = StructuralGate(target_size_px, **(gate1_kwargs or {}))
        self.gate2 = ContentGate(**(gate2_kwargs or {}))
        self.classifier = classifier or HeuristicHotSpotClassifier()

    @timed("inspect")
    def inspect(self, golden_bgr: np.ndarray, candidate_bgr: np.ndarray) -> InspectionReport:
        g1 = self.gate1.inspect(candidate_bgr)
        if not g1.passed:
            return InspectionReport(verdict="REJECT_GATE1", gate1=g1)

        g2 = self.gate2.inspect(golden_bgr, candidate_bgr)
        print(g2.reasons)
        for hs in g2.hotspots:
            cls, conf = self.classifier.classify(hs)
            hs.defect_class = cls
            hs.confidence = conf

        verdict = "PASS" if g2.passed else "REJECT_GATE2"
        return InspectionReport(verdict=verdict, gate1=g1, gate2=g2)


# ##########################################################################
# ##########################################################################
# ##                                                                      ##
# ##   SECTION 2 — IMAGE + AUGMENTATION HELPERS  (embedded from demov2)    ##
# ##                                                                      ##
# ##########################################################################
# ##########################################################################

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load(path, max_dim=700):
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    h, w = img.shape[:2]
    scale = max_dim / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    return img


def slugify(text):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")


def stable_seed(text):
    return zlib.crc32(text.encode("utf-8")) & 0xFFFFFFFF


def _apply_affine(img, matrix):
    h, w = img.shape[:2]
    return cv2.warpAffine(
        img,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT101,
    )


def augment_golden(golden_bgr, seed_text, count=5):
    """Synthetic photographic-noise variants used ONLY to probe this golden's
    own clean-photo noise floor for calibrate_thresholds() — never added to
    the real matching reference pool.

    Ranges widened from demov2/demov3's originals (rotate ±1deg, few-px
    perspective/translation jitter): those were tuned as light polish on a
    dataset that ALSO had real leave-one-out golden photos to anchor the
    noise floor. app8 has only one live golden, so these synthetic probes
    are the *entire* noise estimate, and the old tiny jitter under-measured
    real repeated-handheld-capture variance by roughly an order of magnitude
    (measured: real golden-vs-golden severity_frac up to 0.32 against a
    black backdrop, while the old ranges calibrated a threshold near 0.025).
    Wider ranges here (rotation, scale, translation, perspective, brightness)
    make the measured baseline a more honest stand-in for that real
    variance.
    """
    rng = np.random.default_rng(stable_seed(seed_text))
    h, w = golden_bgr.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    augmentations = []

    angle = float(rng.uniform(-5.0, 5.0))
    scale = float(rng.uniform(0.96, 1.04))
    mat = cv2.getRotationMatrix2D((cx, cy), angle, scale)
    mat[0, 2] += rng.uniform(-6, 6)
    mat[1, 2] += rng.uniform(-6, 6)
    augmentations.append(("rotate", _apply_affine(golden_bgr, mat)))

    alpha = float(rng.uniform(0.85, 1.15))
    beta = float(rng.uniform(-20, 20))
    bright = cv2.convertScaleAbs(golden_bgr, alpha=alpha, beta=beta)
    augmentations.append(("brightness", bright))

    blur_k = int(rng.choice([3, 5]))
    blurred = cv2.GaussianBlur(golden_bgr, (blur_k, blur_k), 0)
    noise = rng.normal(0, rng.uniform(2.0, 6.0), golden_bgr.shape).astype(np.int16)
    noisy = np.clip(blurred.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    augmentations.append(("blur_noise", noisy))

    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    dst = np.float32([
        [rng.uniform(0, 6), rng.uniform(0, 6)],
        [w - rng.uniform(0, 6), rng.uniform(0, 6)],
        [w - rng.uniform(0, 6), h - rng.uniform(0, 6)],
        [rng.uniform(0, 6), h - rng.uniform(0, 6)],
    ])
    dst += rng.uniform(-6, 6, size=(4, 2)).astype(np.float32)
    dst = np.clip(dst, [0, 0], [w - 1, h - 1]).astype(np.float32)
    pm = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(
        golden_bgr,
        pm,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT101,
    )
    augmentations.append(("perspective", warped))

    sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    sharpened = cv2.filter2D(golden_bgr, -1, sharpen_kernel)
    hsv = cv2.cvtColor(sharpened, cv2.COLOR_BGR2HSV).astype(np.int16)
    hsv[..., 1] = np.clip(hsv[..., 1] + rng.integers(-12, 13), 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] + rng.integers(-20, 21), 0, 255)
    color_shifted = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    augmentations.append(("color_shift", color_shifted))

    return augmentations[:count]


def estimate_target_size(golden_bgr):
    """
    Estimate target size directly from the golden image dimensions.
    Normalize so width <= height, matching StructuralGate.inspect().
    """
    h, w = golden_bgr.shape[:2]

    width = min(w, h)
    height = max(w, h)
    

    print(f"Golden image size (normalized): {width} x {height}")

    return (width, height)


OUTCOME_STAGE_LABEL = {
    "REJECT_GATE1": "Gate 1",
    "REJECT_GATE2": "Gate 2",
    "PASS": "PASS",
}


def normalize_verdict(report):
    return report.verdict if report.verdict in OUTCOME_STAGE_LABEL else "PASS"


def prediction_from_report(report):
    return "FAULT" if normalize_verdict(report) != "PASS" else "CLEAN"


def stage_label(report):
    return OUTCOME_STAGE_LABEL.get(normalize_verdict(report), "PASS")


# ##########################################################################
# ##########################################################################
# ##                                                                      ##
# ##   SECTION 3 — BEST-MATCH + ADAPTIVE THRESHOLDS  (from demov3)         ##
# ##                                                                      ##
# ##########################################################################
# ##########################################################################

MIN_CROP_DIM = 20  # px; smaller than this is a cropping artifact, not a real label photo

# -- Per-sample adaptive severity thresholds -------------------------------
# A single global severity_frac/diff_severity_frac reject threshold has to sit
# above the noisiest capture's own clean-photo baseline or it false-positives
# constantly, but a very clean label's real defects then sit below that same
# threshold and are silently missed. So: probe this golden's own noise floor
# and tighten the reject threshold toward it — never looser than the global
# default, so this can only ever make the gate more sensitive, never less.
# Raised from the demov3-dataset defaults (0.15 / 1.5): those were tuned
# against *real* leave-one-out photos across many golden copies of the same
# label, which is a much richer, more realistic noise sample than app8 has
# available. Here there is only ONE live golden, so the "clean baseline" is
# built entirely from synthesize_probe_goldens()'s synthetic jitter — even
# after widening that jitter below, it still under-represents real
# repeated-capture variability (handheld re-photographing, black-backdrop
# exposure/AWB shift, fine fabric-weave moiré from sub-pixel registration
# residual). Measured on repeated real golden-vs-golden captures against a
# black backdrop: severity_frac reached 0.32 on visually-identical pairs —
# far above what the old 0.15/1.5 combo (effective threshold ~0.025) would
# tolerate. A higher floor/multiplier here only affects app8's single-golden
# live calibration, not demov3's dataset evaluation.
# Floor fraction of 1.0 makes _adaptive_threshold() a no-op (it can only
# ever return exactly GATE2_KWARGS's global value, never tighten below it —
# see the floor/min-max algebra in _adaptive_threshold's docstring). That's
# intentional here, not a bug: with a floor below 1.0 (0.5, then 0.75, both
# tried and measured), the calibration kept clamping the real per-golden
# threshold BELOW the level validated against repeated live captures of this
# exact golden — e.g. a floor of 0.75 pulled severity_frac's threshold from
# the validated 0.16 back down to 0.12, which was tight enough to still
# false-reject two of six clean repeat captures. A single live golden only
# has synthetic probes to calibrate from (see SYNTHETIC_PROBE_COUNT below),
# and even the widened augment_golden() ranges under-measure real repeated-
# capture variance (handheld re-framing, black-backdrop exposure/AWB shift,
# fine fabric-weave moiré from sub-pixel registration residual) — so letting
# this tighten the already-validated global default reintroduces the exact
# false-reject problem it's meant to guard against. Multi-golden calibration
# (multiple real golden photos, leave-one-out, the way demov3.py's dataset
# evaluation does it) would give a real noise floor worth tightening
# against; a single golden's synthetic jitter does not.
ADAPTIVE_FLOOR_FRACTION = float(os.environ.get("LABEL_ADAPTIVE_FLOOR_FRACTION", "1.0"))
ADAPTIVE_SAFETY_MULTIPLIER = float(os.environ.get("LABEL_ADAPTIVE_SAFETY_MULTIPLIER", "3.0"))

# Comparison-region mask mode. "1" (default) fills the label's own contour, so
# the printed content is inside the compared region. "0" = per-pixel Otsu.
USE_CONTOUR_MASK = os.environ.get("LABEL_USE_CONTOUR_MASK", "1") not in ("0", "", "false", "False")

# Synthetic probes used to calibrate the adaptive thresholds from a single
# golden. 16 is the tuned default; each probe is a full ORB+SSIM comparison,
# so drop it to 8 on a slow Pi with LABEL_PROBE_COUNT=8.
SYNTHETIC_PROBE_COUNT = int(os.environ.get("LABEL_PROBE_COUNT", "16"))


def _adaptive_threshold(baseline_values, global_threshold):
    """min(global, max(floor, baseline_max * safety_multiplier)) — tightens
    only, never loosens past `global_threshold`.

    Loosening was tried (calibrate upward toward a noisy sample's own clean
    baseline) and measured worse on the full 360-case sweep: sample1 went
    FP 10->14 and FN 2->4, while sample2 -- the case it was meant to help --
    came out identical to this version. Reverted; the note is kept so the
    experiment isn't repeated blind. A sample whose own clean-vs-clean
    noise exceeds this threshold (sample1, sample6) is telling you its
    capture setup is inconsistent, not that the threshold is wrong.
    """
    floor = ADAPTIVE_FLOOR_FRACTION * global_threshold
    if not baseline_values:
        return global_threshold
    baseline_max = max(baseline_values)
    return min(global_threshold, max(floor, baseline_max * ADAPTIVE_SAFETY_MULTIPLIER))


# Real deployments won't always have >=2 independent golden photos per
# sample to leave-one-out probe a noise floor from (see MIN_PROBE_SAMPLES
# below) -- a fresh label design often launches with exactly one reference
# photo. Rather than silently falling back to the (too-loose-for-a-clean-
# label) global default in that case, top the probe pool up with small,
# realistic photographic perturbations (rotation/brightness/blur+noise/
# perspective/color -- the same `demov2.augment_golden` techniques
# generate_augmented_dataset.py uses) of whatever real golden(s) ARE
# available. These synthetic images are generated in memory purely to
# estimate this sample's own severity_frac/diff_severity_frac noise floor
# for calibrating the reject threshold -- they are never added to the
# actual reference pool the pipeline matches real candidates against.


def _report_rank_key(report):
    """Lower is better/more-lenient. PASS beats REJECT_GATE2 beats
    REJECT_GATE1; within PASS/REJECT_GATE2, rank by how mild the content
    mismatch was so the single best-matching golden wins."""
    if report.verdict == "PASS":
        severity = report.gate2.severity_frac if report.gate2 is not None else 0.0
        return (0, severity)
    if report.verdict == "REJECT_GATE2":
        severity = report.gate2.severity_frac if report.gate2 is not None else 1.0
        return (1, severity)
    return (2, 0.0)  # REJECT_GATE1


def best_match_report(inspector, golden_bgr_list, candidate_bgr, early_exit=True):
    """Compare candidate against every golden individually and keep the
    single best (most lenient) result — nearest-neighbor style, no
    ensemble statistics.

    Early-exits on the first PASS: `_report_rank_key` ranks every PASS
    (category 0) below every REJECT_GATE2/REJECT_GATE1 (categories 1/2)
    regardless of severity margin, so once any golden yields a PASS, no
    remaining golden -- however well it would have scored -- can change
    the final verdict. Each `inspector.inspect()` call is a full ORB+SSIM
    comparison (~200-300ms); for the common case where a clean candidate
    passes against an early golden in the list, this skips the remaining
    N-1 comparisons entirely. Only changes *which* passing golden gets
    reported/visualized (whichever passed first, not necessarily the
    lowest-severity one) -- never changes the PASS/REJECT verdict itself.
    Faulty candidates (no golden ever passes) still check all N, exactly
    as before.

    `early_exit=False` is REQUIRED for threshold calibration. Stopping at
    the first PASS is only safe when the caller wants the *verdict*: the
    returned severity is then whichever golden happened to pass first, not
    the lowest across the set. Calibration measures that value to build a
    sample's noise floor, so early-exiting there silently biases the
    baseline upward -- measured: it raised zara's clean baseline
    0.0035 -> 0.0348, its threshold 0.0225 -> 0.0523, and buried 10 of 20
    real defects (signal 0.042-0.070) under the bar.
    """
    best_golden, best_report, best_key = None, None, None
    for g in golden_bgr_list:
        report = inspector.inspect(g, candidate_bgr)
        key = _report_rank_key(report)
        if best_key is None or key < best_key:
            best_golden, best_report, best_key = g, report, key
        if early_exit and key[0] == 0:  # PASS -- verdict can no longer change
            break
    return best_report, best_golden


def synthesize_probe_goldens(real_golden_paths, count, tag):
    """Generate `count` synthetic photographic-noise variants of whatever
    real golden(s) are available, cycling through techniques/goldens/seed
    batches until `count` is reached. In-memory only, nothing written to
    disk."""
    out = []
    batch = 0
    while len(out) < count and batch < 50:
        for p in real_golden_paths:
            if len(out) >= count:
                break
            raw = load(p)
            seed_text = f"{tag}_{p.stem}_probe_batch{batch}"
            for _name, aug_img in augment_golden(raw, seed_text, count=5):
                if len(out) >= count:
                    break
                out.append(aug_img)
        batch += 1
    return out


# ##########################################################################
# ##########################################################################
# ##                                                                      ##
# ##   SECTION 3.5 — DIAGNOSTIC VISUALIZATION  (embedded from demov2)      ##
# ##                                                                      ##
# ##########################################################################
# ##########################################################################

# Agg only: this figure is rendered to a PNG on a background thread
# (alongside the rest of the pipeline work in _sample_worker), never shown
# via plt.show(), so an interactive backend (TkAgg etc.) is both unneeded
# and unsafe to touch off the Tk main thread. The resulting PNG is what the
# in-app debug viewer (Section 4) displays back to the user.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _param_lines(g2):
    """One (text, fired) tuple per Gate-2 parameter, value alongside the
    exact threshold it's judged against — 'fired' means this specific
    condition is what's pushing the verdict toward reject, so the caller
    can highlight it."""
    th = g2.thresholds or {}
    lines = []

    def _tag(enabled_key, default=True):
        # A disabled check is not just permissively thresholded — it never
        # participates in the decision at all (see the module-level
        # "...CHECK_ENABLED" globals), so the debug dump says so explicitly
        # rather than showing a value/threshold pair that looks live but isn't.
        return "" if th.get(enabled_key, default) else "  [DISABLED — not used in decision]"

    ssim_enabled = th.get("overall_ssim_check_enabled", True)
    ssim_fired = (
        ssim_enabled
        and g2.ssim_score is not None and th.get("overall_ssim_reject_threshold") is not None
        and g2.ssim_score < th["overall_ssim_reject_threshold"]
        and g2.hotspot_area_px is not None and th.get("reject_hotspot_area_px") is not None
        and g2.hotspot_area_px >= th["reject_hotspot_area_px"]
    )
    lines.append((
        f"ssim_score = {g2.ssim_score:.3f}  (reject if < {th.get('overall_ssim_reject_threshold', '?')} "
        f"AND hotspot_area >= {th.get('reject_hotspot_area_px', '?')}px)"
        f"{_tag('overall_ssim_check_enabled')}", ssim_fired,
    ))
    lines.append((f"hotspot_area = {g2.hotspot_area_px}px  (threshold {th.get('reject_hotspot_area_px', '?')}px, "
                   f"paired with ssim_score above)", False))
    wr_enabled = th.get("weak_registration_check_enabled", True)
    wr_required = th.get("weak_registration_required_matches")
    wr_fired = (
        wr_enabled and wr_required is not None
        and g2.num_good_matches is not None and g2.num_good_matches < wr_required
    )
    wr_thr_desc = (
        f"{wr_required:.0f} = max({th.get('weak_registration_absolute_floor', '?')}, "
        f"{th.get('weak_registration_match_ratio', 0):.0%} of {g2.num_golden_keypoints} golden keypoints)"
        if wr_required is not None else "?"
    )
    lines.append((
        f"num_good_matches (ORB) = {g2.num_good_matches}  (reject if < {wr_thr_desc} — low count means the "
        f"alignment itself, and everything measured against it below, can't be trusted)"
        f"{_tag('weak_registration_check_enabled')}", wr_fired,
    ))
    lines.append((f"num_hotspots = {len(g2.hotspots)}  (informational only — not a reject trigger)", False))
    lines.append((f"hotspot_area_frac = {g2.hotspot_area_frac:.3f}  (informational only — not a reject trigger)", False))

    sev_enabled = th.get("severity_frac_check_enabled", True)
    sev_thr = th.get("severity_frac_reject_threshold")
    sev_fired = sev_enabled and sev_thr is not None and g2.severity_frac is not None and g2.severity_frac >= sev_thr
    lines.append((
        f"severity_frac = {g2.severity_frac:.3f}  (reject if >= {sev_thr}){_tag('severity_frac_check_enabled')}",
        sev_fired,
    ))

    dsev_enabled = th.get("diff_severity_frac_check_enabled", True)
    dsev_thr = th.get("diff_severity_frac_reject_threshold")
    dsev_fired = dsev_enabled and dsev_thr is not None and g2.diff_severity_frac is not None and g2.diff_severity_frac >= dsev_thr
    lines.append((
        f"diff_severity_frac = {g2.diff_severity_frac:.3f}  (reject if >= {dsev_thr})"
        f"{_tag('diff_severity_frac_check_enabled')}", dsev_fired,
    ))

    mh_enabled = th.get("max_hotspot_frac_check_enabled", True)
    mh_thr = th.get("max_hotspot_frac_reject_threshold")
    mh_fired = mh_enabled and mh_thr is not None and g2.max_hotspot_area_frac is not None and g2.max_hotspot_area_frac >= mh_thr
    lines.append((
        f"max_hotspot_area_frac = {g2.max_hotspot_area_frac:.3f}  (reject if >= {mh_thr})"
        f"{_tag('max_hotspot_frac_check_enabled')}", mh_fired,
    ))

    mc_enabled = th.get("missing_content_frac_check_enabled", True)
    mc_thr = th.get("missing_content_frac_reject_threshold")
    mc_fired = mc_enabled and "Confident ORB alignment" in " ".join(g2.reasons)
    lines.append((
        f"missing_content_area_frac = {g2.missing_content_area_frac:.3f}  (reject if >= {mc_thr}, "
        f"only when ORB registration succeeded directly){_tag('missing_content_frac_check_enabled')}", mc_fired,
    ))

    intensity_enabled = th.get("intensity_check_enabled", False)
    intensity_thr = th.get("intensity_reject_threshold")
    intensity_fired = (
        intensity_enabled and intensity_thr is not None
        and g2.peak_intensity is not None and g2.peak_intensity >= intensity_thr
    )
    pctl = th.get("intensity_percentile", 100.0)
    peak_desc = ("the anomaly map's single brightest point"
                 if pctl >= 100.0 else
                 f"the anomaly map's {pctl:g}th percentile inside the compared region")
    lines.append((
        f"peak_intensity = {g2.peak_intensity:.3f}  (reject if >= {intensity_thr}, unweighted by area — "
        f"{peak_desc}){_tag('intensity_check_enabled', default=True)}",
        intensity_fired,
    ))

    # -- app17 diagnostics ------------------------------------------------
    # These do not reject on their own; they are here so the plot says WHY
    # the numbers above look the way they do, which is exactly what app16's
    # plots could not tell you.
    sil_enabled = th.get("silhouette_check_enabled", True)
    sil_thr = th.get("silhouette_diff_reject_threshold")
    if g2.silhouette_diff_frac is not None:
        sil_fired = sil_enabled and sil_thr is not None and g2.silhouette_diff_frac >= sil_thr
        lines.append((
            f"silhouette_diff_frac = {g2.silhouette_diff_frac:.3f}  (reject if >= {sil_thr} — "
            f"label OUTLINE vs the golden's, beyond a "
            f"{th.get('silhouette_edge_tolerance_px')}px position tolerance; the only check here "
            f"that can see a MIS-CUT){_tag('silhouette_check_enabled')}", sil_fired,
        ))

    pm_enabled = th.get("print_margin_check_enabled", True)
    if g2.print_margin_candidate is not None and g2.print_margin_golden is not None:
        sides = ("left", "right", "top", "bottom")
        gm, cm = g2.print_margin_golden, g2.print_margin_candidate
        safety = th.get("print_margin_safety_px", 0.0) or 0.0
        cut_sides = [s for s in sides if gm.get(s, 0) > 0 and cm.get(s, 0) <= safety]
        lines.append((
            "print margins px (clearance between the print and each label edge) — "
            + ", ".join(f"{s}: {cm.get(s)}/{gm.get(s)}" for s in sides)
            + f"  (candidate/golden; reject a side at <= {safety:g})"
            + _tag("print_margin_check_enabled"),
            bool(pm_enabled and cut_sides),
        ))
        gs_enabled = th.get("print_margin_global_check_enabled", True)
        gs_thr = th.get("print_margin_global_shift_px")
        gs_fired = (
            pm_enabled and gs_enabled and not cut_sides
            and gs_thr is not None and g2.print_margin_max_shift_px is not None
            and g2.print_margin_max_shift_px > gs_thr
        )
        lines.append((
            f"print_margin_max_shift = {g2.print_margin_max_shift_px:.0f}px toward the "
            f"{g2.print_margin_shift_side} edge  (reject if > {gs_thr}px even when nothing "
            f"is clipped){_tag('print_margin_global_check_enabled')}", gs_fired,
        ))

    lines.append(("", False))
    lines.append(("app17 diagnostics (none of these reject on their own):", False))
    if g2.registration_untrusted:
        lines.append((
            "  registration_untrusted = True  — the scores above measure the ALIGNMENT, "
            "not the label; this pair is UNVERIFIABLE, not confirmed-faulty.", True,
        ))
    if g2.sharpness_ratio is not None:
        floor = th.get("sharpness_ratio_min")
        lines.append((
            f"  sharpness_ratio = {g2.sharpness_ratio:.3f}  (candidate high-frequency detail as a "
            f"fraction of the golden's; flagged below {floor})"
            + ("  — TOO SOFT: re-capture before trusting the scores above" if g2.low_sharpness else ""),
            bool(g2.low_sharpness),
        ))
    if g2.shift_explained_hotspots:
        tol = th.get("hotspot_shift_tolerance_px")
        lines.append((
            f"  shift_explained = {g2.shift_explained_hotspots} hot spot(s), "
            f"{g2.shift_explained_area_px}px  (matched the golden once shifted by <= {tol}px — "
            f"same content, moved; excluded from the severity scores above)", False,
        ))
    if g2.local_refine_rms_px is not None:
        lines.append((
            f"  local_refine = {g2.local_refine_rms_px:.2f}px rms, "
            f"{g2.local_refine_spread_px:.2f}px spread  (residual the global transform left "
            f"behind; SPREAD is the part no homography can absorb)", False,
        ))
    return lines


# --------------------------------------------------------------------------
# Deferred debug plots
# --------------------------------------------------------------------------
#
# visualize() costs ~3.8s per detection on a Pi -- and ~3.3s of that is
# plt.savefig() PNG-compressing a 1950x2340 figure. Rendering one per
# detection inline made the debug plots ~76% of a CAPTURE SAMPLE's total
# time, paid on every capture whether or not anyone ever looked at them.
#
# So the capture now stores a DebugJob per detection and renders nothing.
# The plot is drawn the first time that detection is actually opened in
# the DEBUG PLOTS window, cached for as long as the result is on screen,
# and dropped on CONTINUE.
#
# What a job holds is deliberately the minimum visualize() reads, because
# the alternative -- keeping whole Gate2Results alive across the frame --
# carries ~70% dead weight (measured 8.7MB over 5 detections, vs 6.1MB for
# what is actually drawn). See trim_report_for_debug().


def trim_report_for_debug(report):
    """Drop the arrays visualize() never reads, in place.

    diff_map and combined_defect_mask are inputs to the verdict, not
    panels in the figure, and ssim_map is only ever consumed as
    ((1 - ssim_map) * 255) -> uint8, so float64 precision is dead weight
    once the verdict exists. Called on reports being parked for deferred
    rendering, never on one still being scored.
    """
    g2 = getattr(report, "gate2", None)
    if g2 is None:
        return report
    g2.diff_map = None
    g2.combined_defect_mask = None
    if g2.ssim_map is not None and g2.ssim_map.dtype != np.float32:
        g2.ssim_map = g2.ssim_map.astype(np.float32)
    return report


@dataclass
class DebugJob:
    """One detection's deferred visualize() call, plus its rendered path."""
    set_name: str
    golden_bgr: np.ndarray            # shared reference, not a per-job copy
    candidate_bgr: np.ndarray
    report: object
    out_path: Path
    golden_label: Optional[str] = None
    candidate_label: Optional[str] = None
    rendered: bool = False

    def render(self):
        """Draw the figure if it has not been drawn yet; return its path."""
        if not self.rendered or not self.out_path.exists():
            visualize(self.set_name, self.golden_bgr, self.candidate_bgr,
                      self.report, self.out_path,
                      golden_label=self.golden_label,
                      candidate_label=self.candidate_label)
            self.rendered = True
        return self.out_path


@timed("debug_plot_render")
def visualize(set_name, golden_bgr, candidate_bgr, report, out_path, mirror_paths=None,
              golden_label=None, candidate_label=None):
    """Exactly demov2.visualize(): the same 2x3 image grid (golden, candidate
    + Gate 1 box, Gate 1 binary mask / aligned candidate, SSIM anomaly map,
    hot spots) plus the full Gate 2 parameter dump text row, with whichever
    condition(s) actually fired the reject picked out in red. This is the
    per-case debug report demov3.py saves for every evaluated case; here it
    is generated for every live CAPTURE SAMPLE detection instead of every
    dataset case."""
    param_lines = _param_lines(report.gate2) if report.gate2 is not None else []
    text_row_in = 0.62 + 0.235 * (len(param_lines) + 1)
    image_rows_in = 9.0
    fig_h = image_rows_in + text_row_in
    fig = plt.figure(figsize=(15, fig_h))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, text_row_in / (image_rows_in / 2)],
                           hspace=0.35, wspace=0.15)
    axes = np.array([[fig.add_subplot(gs[r, c]) for c in range(3)] for r in range(2)])
    text_ax = fig.add_subplot(gs[2, :])
    text_ax.axis("off")
    fig.suptitle(f"Label Inspection — {set_name} — verdict: {report.verdict}", fontsize=14)

    def show(ax, img_bgr, title, cmap=None):
        if img_bgr is None:
            ax.set_title(title + " (n/a)")
            ax.axis("off")
            return
        if cmap:
            ax.imshow(img_bgr, cmap=cmap)
        else:
            ax.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        ax.set_title(title)
        ax.axis("off")

    golden_title = "Golden Reference"
    if golden_label:
        golden_title += f"\n{golden_label}"
    show(axes[0, 0], golden_bgr, golden_title)

    cand_annot = candidate_bgr.copy()
    if report.gate1.box_points is not None:
        cv2.drawContours(cand_annot, [np.int32(report.gate1.box_points)], 0, (0, 255, 0), 2)
    cand_title = "Candidate + Gate1 box"
    if candidate_label:
        cand_title += f"\n{candidate_label}"
    if report.gate1.angle_deg is not None:
        cand_title += f"\nskew={report.gate1.angle_deg:.2f} deg"
    show(axes[0, 1], cand_annot, cand_title)

    show(axes[0, 2], report.gate1.mask, "Gate 1 binary mask", cmap="gray")

    if report.gate2 is not None:
        show(axes[1, 0], report.gate2.aligned_candidate, "Aligned candidate (registered)")

        ssim_vis = ((1 - report.gate2.ssim_map) * 255).clip(0, 255).astype(np.uint8)
        show(axes[1, 1], ssim_vis, f"SSIM anomaly map\nscore={report.gate2.ssim_score:.3f}", cmap="inferno")

        annotated = report.gate2.aligned_candidate.copy()
        for hs in report.gate2.hotspots:
            x, y, w, h = hs.bbox
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 0, 255), 2)
            label = f"{hs.defect_class} ({hs.confidence:.2f})" if hs.defect_class else "?"
            cv2.putText(annotated, label, (x, max(0, y - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1, cv2.LINE_AA)
        show(axes[1, 2], annotated, f"Hot spots ({len(report.gate2.hotspots)})")
    else:
        for ax in axes[1, :]:
            ax.axis("off")
            ax.set_title("Gate 2 skipped (Gate 1 rejected)")

    if param_lines:
        text_ax.text(0.0, 1.0, "Gate 2 parameters (value, threshold in parentheses; red = this condition fired):",
                     fontsize=9.5, fontfamily="monospace", fontweight="bold", color="#333333",
                     transform=text_ax.transAxes, va="top")
        n = len(param_lines)
        for i, (text, fired) in enumerate(param_lines):
            y = 1.0 - (i + 1.5) / (n + 1.5)
            text_ax.text(0.01, y, text, fontsize=9, fontfamily="monospace",
                         color="#c0392b" if fired else "#333333",
                         fontweight="bold" if fired else "normal",
                         transform=text_ax.transAxes, va="top")
    else:
        text_ax.text(0.0, 1.0, "Gate 2 skipped (Gate 1 rejected) — no parameters to show.",
                     fontsize=9.5, fontfamily="monospace", color="#333333",
                     transform=text_ax.transAxes, va="top")

    plt.savefig(str(out_path), dpi=130)
    for extra_path in mirror_paths or []:
        plt.savefig(str(extra_path), dpi=130)
    plt.close(fig)
    return str(out_path)


# ##########################################################################
# ##########################################################################
# ##                                                                      ##
# ##   SECTION 4 — DETECTOR, CAMERA AND GUI APPLICATION                    ##
# ##                                                                      ##
# ##########################################################################
# ##########################################################################

BASE_DIR = Path(__file__).resolve().parent
os.chdir(BASE_DIR)
sys.path.insert(0, str(BASE_DIR))

import detect_labels    # the classical (non-ONNX) cropper — see detect_classical() below

MODEL_PATH = BASE_DIR / "best.onnx"

GOLDEN_DIR = BASE_DIR / "golden"
SAMPLE_DIR = BASE_DIR / "sample"
RESULTS_DIR = BASE_DIR / "results"
DEBUG_DIR = RESULTS_DIR / "debug_plots"      # per-detection visualize() reports
CLASSIFY_DIR = RESULTS_DIR / "classification"   # CLASSIFY mode frames/crops/reports

for _d in (GOLDEN_DIR, SAMPLE_DIR, RESULTS_DIR, DEBUG_DIR, CLASSIFY_DIR):
    _d.mkdir(parents=True, exist_ok=True)

GOLDEN_CROP_NAME = "golden_crop.jpg"      # the ONE image kept in golden/
SAMPLE_FRAME_NAME = "sample_frame.jpg"    # the captured frame kept in sample/

# -- detector --
IMG_SIZE = 640
# 0 = let onnxruntime choose (one thread per physical core). The Pi 4/5 has
# 4, and the inspection worker is the only thing competing for them during
# a capture, so there is nothing to leave idle.
DETECTOR_NUM_THREADS = int(os.environ.get("LABEL_DETECTOR_THREADS", "0"))
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
CLASS_NAMES = {0: "label", 1: "not_label"}
PREFER_CLASS = "label"                    # golden crop is taken from this class

# -- camera --
# FULL SENSOR FIELD OF VIEW, not a crop. The IMX477's pixel array is
# 4056x3040 (4:3). Asking for a 16:9 output (the old 1920x1080) makes
# libcamera pick a 16:9 SENSOR MODE — 2028x1080 — which is a vertical
# crop of the array: roughly the middle 71% of the height, with the top
# and bottom of the scene simply not captured. 2028x1520 is the 2x2
# binned mode that reads the WHOLE array, so nothing is cut off, and it
# is a native mode so no scaling happens either.
CAMERA_WIDTH = 2028
CAMERA_HEIGHT = 1520
PREVIEW_WIDTH = 860
PREVIEW_HEIGHT = 484
THUMB_WIDTH = 300
THUMB_HEIGHT = 260

# -- pipeline --
MAX_DIM = 700                             # same normalization as load()
# Every Gate 1 / Gate 2 tunable lives as its own module-level global (rather
# than a fixed dict literal) so the SETTINGS window can change it live: every
# function below that uses one of these re-reads the bare global by name at
# call time (already true of CONF_THRESHOLD/IOU_THRESHOLD/ADAPTIVE_* further
# down, which this just extends to the rest), and current_gate1_kwargs() /
# current_gate2_kwargs() assemble the LabelInspector kwargs fresh from
# whatever these currently hold, instead of a dict frozen once at import
# time. See SETTING_SPECS below for the one-line description shown for each
# in the SETTINGS window.
SIZE_TOLERANCE_PCT = 0.35
MAX_SKEW_DEG = 6.0
MIN_AREA_FRAC = 0.05
# app17: aspect-ratio tolerance. SIZE_TOLERANCE_PCT above has to stay loose
# because absolute pixel size moves with camera distance; aspect ratio does
# not, so it can be held tight. Measured over 19 captures: 0.918-1.018 of
# the golden's aspect across 16 good labels, 0.809/0.821/0.822 across 3
# captures of a mis-cut one. 0.12 sits in the gap with margin either side.
# OFF by default. It was shipped on at 0.12 and that was a mistake: the
# tolerance had been fitted to 19 captures, and on a wider sample of 31
# genuine captures of one unchanged label design the measured aspect ran
# 0.894 to 1.110 of the golden's — a +/-11% spread all by itself, because
# minAreaRect on a bowed fabric label is sensitive to perspective and to how
# much of the edge the segmentation catches. The three mis-cut labels this
# check was added for measured 0.856 / 0.872 / 0.893, and that 0.893 sits
# INSIDE the genuine range. There is no tolerance that separates them, so
# the check cannot do the job it was added for and only costs false
# rejects at Gate 1.
#
# ContentGate's silhouette_diff_frac is the reliable axis for a mis-cut and
# stays on: across those same 31 genuine captures it read <= 0.087 (30 of
# 31 at <= 0.024) against a 0.11 threshold, and it caught the mis-cut that
# aspect missed at 0.147.
#
# Turn this on only for a label whose proportions are genuinely tight, and
# widen the tolerance first — 0.20 leaves headroom over the spread measured
# above, 0.12 does not.
ASPECT_CHECK_ENABLED = False
ASPECT_TOLERANCE_PCT = 0.20
RIBBON_BRIDGE_KERNEL_SIZE = 41
# severity/diff thresholds set explicitly (rather than left at ContentGate's
# built-in 0.15 / 0.05) so the numbers actually in force are visible here,
# and so ADAPTIVE_SAFETY_MULTIPLIER/FLOOR below have real headroom to work
# with instead of being silently capped by a smaller implicit default. See
# the ADAPTIVE_* comment and the (9,9) blur comment in ContentGate.inspect
# for why both needed raising after testing against a black backdrop.
#
# NOTE ON SENSITIVITY: these four values (plus the (13,13) edge erosion and
# (9,9) blur in ContentGate.inspect) were raised/widened specifically to
# stop clean, repeated live captures — including multiple labels detected
# in one frame, each a much smaller crop — from false-rejecting on this
# setup's own registration/edge noise (see the erosion and blur comments).
# Verified against 9 real repeat captures of one golden (all now PASS) and
# a synthetic defect-injection check: a large (~30%-of-label-area) defect
# is still caught in most of those same 9 pairings, but a moderate
# (~18%-of-label-area) defect is NOT reliably caught anymore at this
# tolerance — the live noise floor from handheld/black-backdrop capture is
# genuinely close to what a real defect of that size looks like, and no
# threshold can separate the two without more signal. The real fix for that
# is capture consistency (a fixed mount, steady distance/lighting/angle)
# and/or calibrating from several real golden photos instead of one, not
# a further tolerance increase.
# MIDDLE-GROUND THRESHOLD (this file, vs app8.py's 0.20 and app9.py's
# 0.026) — chosen from the full clean-noise population actually observed,
# not a guess between the two extremes.
#
# app9.py's 0.026 was picked to catch one specific hard case (a
# wrong-printed-size label) and, doing so, rejected 4 different confirmed-
# clean captures — because that defect's own severity (0.0259) sits BELOW
# several genuinely clean captures' severity on OTHER goldens. Pulling
# together every real severity_frac this pipeline has measured on
# confirmed-clean captures across three different goldens (sparse
# size-chart, multi-language care label, bonprix ribbon — the last one
# from 8 back-to-back live captures of one unchanged physical label, no
# defect, values ranging 0.0008 to 0.0762 purely from handheld
# capture-to-capture registration variance):
#
#   dataset            clean severity_frac range (n)
#   sparse size-chart  0.0000 - 0.0403          (5 clean captures)
#   multi-lang label   0.0000 - 0.1015          (3 clean captures)
#   bonprix ribbon     0.0008 - 0.0762          (8 clean captures, 1 golden)
#
# The highest clean value seen anywhere is 0.1015. The wrong-printed-size
# defect (0.0259-0.075 depending on which specific photo pair) sits INSIDE
# this range, at every point — no threshold can separate it from clean
# noise without also rejecting confirmed-clean captures; app9.py's sweep
# already demonstrated this concretely. The stained-label defect (0.19) is
# comfortably clear of all of it.
#
# 0.12 sat just above the highest clean value observed (0.1015) and was
# this file's measured, evidence-backed default through app12 — it caught
# the large, obvious defect (stain) with margin and produced ZERO false
# positives across 16 clean captures. app13 raises the DEFAULT to 0.5 on
# explicit request ("keep the default of severity_frac as 0.5") rather
# than the measured value: 0.5 is deliberately loose (it will pass most of
# the "localized textured defect" evidence this file's own analysis found
# above 0.1015 but below 0.5) and trades away exactly the sensitivity the
# 0.12 default existed to provide. It remains fully tunable from the
# SETTINGS window, and can now also be switched off entirely (see
# SEVERITY_FRAC_CHECK_ENABLED below) rather than only re-thresholded.
# diff_severity_frac's threshold (0.07) is unchanged and still set the old
# way: just above the highest clean diff_severity_frac observed
# (smudge_clean_2, 0.0615), not as a fixed ratio of severity's threshold.
# app17: was "0.5" in app16, but every recent run had this changed live
# in SETTINGS to 0.05 — that is the value tuned against real samples, so
# it ships as the default here.
SEVERITY_FRAC_REJECT_THRESHOLD = float(os.environ.get("LABEL_SEVERITY_FRAC_REJECT_THRESHOLD", "0.05"))
DIFF_SEVERITY_FRAC_REJECT_THRESHOLD = float(os.environ.get("LABEL_DIFF_SEVERITY_FRAC_REJECT_THRESHOLD", "0.07"))
# Raised 7 -> 11 (still tunable live, 3-31 odd, from the SETTINGS window):
# on a repetitive weave/sheen texture, a window narrower than roughly one
# thread period is maximally sensitive to sub-pixel registration phase
# (see the ContentGate.deperiodize_enabled docstring for the full
# mechanism) — widening it so each window spans more than one period
# averages a chunk of that phase noise out, the same idea
# _geometric_align's own 0/180-tiebreak already uses (win=21 there) to
# separate real structural mismatch from weave-scale noise. Paired with
# DEPERIODIZE_* below, which is the primary fix for the same problem;
# this is a secondary, complementary nudge, not a substitute for it.
SSIM_WIN_SIZE = 11
SSIM_DEFECT_THRESHOLD = 0.55
DIFF_NOISE_FLOOR = 28
MIN_HOTSPOT_AREA = 25
OVERALL_SSIM_REJECT_THRESHOLD = 0.72
MIN_GOOD_MATCHES = 4
ORB_FEATURES = 3000
# app19: ORB's FAST *contrast* threshold, which app17/app18 left at OpenCV's
# default of 20 and never exposed. On a faint woven label nothing clears 20,
# so ORB returned 2 keypoints and registration failed on every single capture
# (0/16 measured) -- which in turn made registration_untrusted True every
# time, withholding every Gate-2 score. At 5 the same golden yields 695
# keypoints and registration succeeds 16/16. See ContentGate.__init__.
ORB_FAST_THRESHOLD = 5
MAX_HOTSPOT_FRAC_REJECT_THRESHOLD = 0.85
MISSING_CONTENT_FRAC_REJECT_THRESHOLD = 0.2
WEAK_REGISTRATION_MATCH_RATIO = 0.06
WEAK_REGISTRATION_ABSOLUTE_FLOOR = 20
PRE_SSIM_BLUR_KERNEL = 9
EDGE_EROSION_KERNEL = 13

# -- periodicity suppression (app13) --------------------------------------
# See ContentGate.deperiodize_enabled's docstring for the full mechanism:
# notches the golden's own periodic weave/sheen frequency band out of both
# images before SSIM/diff, so that background texture stops competing with
# real (non-periodic) defect evidence.
DEPERIODIZE_ENABLED = True
DEPERIODIZE_EDGE_TAPER = 0.1
DEPERIODIZE_MIN_RADIUS_PX = 3.0
DEPERIODIZE_BASELINE_WINDOW = 9
DEPERIODIZE_PEAK_RATIO = 1.5
DEPERIODIZE_MAX_SUPPRESSION = 0.95

# -- illumination (background-shading) normalization (app15) --------------
# See ContentGate._normalize_illumination's docstring for the full
# mechanism: flattens uneven scene lighting on both golden and candidate,
# on LAB's L channel only, before anything else in Gate 2 sees them.
ILLUM_NORMALIZE_ENABLED = True
ILLUM_NORMALIZE_BG_SIZE = 250
ILLUM_NORMALIZE_BLUR_KERNEL = 101
ILLUM_NORMALIZE_TARGET_SCALE = 110.0

# -- per-check on/off switches --------------------------------------------
# Every reject condition below can be turned completely off ("we wont use
# that parameter at all") rather than just re-thresholded — useful when a
# particular label design makes one signal unreliable (e.g. a sparse label
# where missing_content false-fires) but the others still work fine.
# Disabling a check removes it from passed's OR entirely: it can no longer
# reject on its own, and its "reasons" message is suppressed too, so a
# disabled check leaves no trace in the report.
OVERALL_SSIM_CHECK_ENABLED = True
SEVERITY_FRAC_CHECK_ENABLED = True
MAX_HOTSPOT_FRAC_CHECK_ENABLED = True
DIFF_SEVERITY_FRAC_CHECK_ENABLED = True
MISSING_CONTENT_FRAC_CHECK_ENABLED = True
WEAK_REGISTRATION_CHECK_ENABLED = True

# -- peak-intensity reject (new in app13) ---------------------------------
# severity_frac/diff_severity_frac are AREA-weighted: a tiny but very dark
# anomaly and a large but faint one can land on the same side of the same
# threshold. This is a different axis entirely — the single brightest point
# of the anomaly map, regardless of how much area it covers — for the case
# where "the anomaly map lights up brightly anywhere at all" should reject
# even if that hot pixel's surrounding area is too small to move
# severity_frac. Computed as 1 - ssim_map.min() (ssim_map is already forced
# to 1.0 — perfect similarity — outside the compared region, so background
# never contributes a spurious peak). Off by default per explicit request
# ("intensity parameter... default is no-use") since it has not been
# validated against real captures the way severity_frac/diff_severity_frac
# were — turning it on requires picking a threshold empirically first.
# app17: app16 shipped this off, at 0.85. Every recent run had it turned ON
# at 1.5 in SETTINGS, which is the combination tuned against real samples,
# so that is what ships as the default here.
INTENSITY_CHECK_ENABLED = True
INTENSITY_REJECT_THRESHOLD = 1.5
# Percentile of the anomaly map used for peak_intensity. 100.0 = the single
# brightest pixel, which is app16's behaviour and stays the default so the
# 1.5 threshold above keeps meaning exactly what it meant when it was tuned.
# Turning it down (99.5 is a sensible first try) stops one outlying pixel
# deciding a verdict; re-check the threshold if you do.
INTENSITY_PERCENTILE = 100.0

# -- app17 fixes for the SSIM anomaly map ---------------------------------
# See the module docstring for the measurements behind each of these, and
# the ContentGate.__init__ comment on each parameter for what it does.
# Every one can be switched off here or live in SETTINGS.

# Mask out pixels the warp had no candidate data for (median 12.8%, up to
# 36%, of app16's anomaly energy sat in that band).
WARP_VALIDITY_ENABLED = True
WARP_VALIDITY_EROSION = 9

# Spread ORB keypoints over a grid so one high-texture element cannot own
# the fit (measured 92.1% of keypoints on a single QR code).
ORB_BUCKET_ENABLED = True
ORB_BUCKET_GRID = 6

# Piecewise translation refinement after the global transform, for the
# residual that varies across the label and which no single homography can
# absorb (median spread 1.82px on rejected pairs vs 0.73px on accepted).
LOCAL_REFINE_ENABLED = True
LOCAL_REFINE_GRID = 6
LOCAL_REFINE_MAX_SHIFT = 12.0
LOCAL_REFINE_MIN_RESPONSE = 0.25

# Equalise sharpness before comparing (an 8% swing in high-frequency
# content flipped the verdict on three identical captures of one label).
BLUR_MATCH_ENABLED = True
BLUR_MATCH_MAX_SIGMA = 2.0
BLUR_MATCH_TOLERANCE = 0.05

# Report a too-soft capture as its own condition instead of as severity.
# Reported only — never rejects on its own.
SHARPNESS_GATE_ENABLED = True
SHARPNESS_RATIO_MIN = 0.55

# The positional margin of error, in px: a hot spot whose content matches
# the golden once shifted by up to this much is registration slop, not a
# defect, and is left out of the severity scores. Content still has to
# match exactly — only its position is allowed to drift.
HOTSPOT_SHIFT_TEST_ENABLED = True
HOTSPOT_SHIFT_TOLERANCE_PX = 6.0
HOTSPOT_SHIFT_MIN_NCC = 0.80

# When registration cannot be trusted, say so once instead of reporting
# severity/diff/peak numbers that only measure the alignment.
# app19: SHIPPED OFF (app17/app18 shipped it on).
#
# What it does when on: whenever registration is untrusted, every Gate-2
# score is withdrawn and the pair is reported as UNVERIFIABLE instead of
# being judged. That was the right call while registration was failing for
# a reason the pipeline could not fix -- see the app17 note below.
#
# Why app19 ships it off: the thing it was protecting against is now fixed
# upstream. ORB was starved by a FAST contrast threshold of 20 (see
# ORB_FAST_THRESHOLD), which made H None on EVERY capture of a faint label
# -- registration_untrusted was therefore permanently True there, every
# score was permanently withheld, and such a label could never be judged on
# its content at all. Observed live: peak_intensity 1.642 against a 1.5
# threshold, drawn red in the plot, yet ACCEPTED, because the value had been
# withdrawn from the decision after the reason string was already written.
#
# KNOW WHAT THIS GIVES UP. With this off, a pair whose registration really
# did fail is scored anyway, and those scores measure the ALIGNMENT rather
# than the label. That is exactly app16's failure: a detection that was a
# bare patch of background mat reported severity_frac=0.615 and
# peak_intensity=1.699 as defect evidence. The protection against that is
# now ORB_FAST_THRESHOLD keeping registration working, plus the
# weak-registration check below -- so if registration starts failing again,
# turn this back on rather than trusting the numbers.
UNTRUSTED_REGISTRATION_BLOCKS_METRICS = False

# Stop illumination normalisation amplifying sensor noise on flat regions.
ILLUM_NOISE_GUARD_ENABLED = True
ILLUM_MIN_LOCAL_CONTRAST = 6.0

# Sharpness below which the hot-spot shift test is switched off instead of
# trusted: on a soft enough capture everything correlates with everything.
# Observed at 0.144, where it explained away all 18 hot spots and drove the
# severity scores to exactly 0.000.
HOTSPOT_SHIFT_MIN_SHARPNESS = 0.25

# -- Mis-cut / wrong-shape detection --------------------------------------
# The only check here that can see a label cut to the wrong SHAPE. Every
# mask the rest of Gate 2 uses is an intersection of the golden's and the
# candidate's silhouettes, which by construction hides any disagreement
# between them — so a mis-cut unit whose print matches perfectly scores
# 0.000 on severity, diff and max-hotspot alike. Measured over 19 captures:
# 0.006-0.072 across 16 good labels, 0.166/0.173/0.175 across 3 captures of
# the mis-cut one.
SILHOUETTE_CHECK_ENABLED = True
SILHOUETTE_DIFF_REJECT_THRESHOLD = 0.11
SILHOUETTE_EDGE_TOLERANCE_PX = 6

# -- app18: per-side print-margin (cutting) check --------------------------
# "Is the print cut off?", asked the way the fault actually works: on the
# golden the content stops some distance short of each of the label's own
# edges, and THAT distance is how far the content may drift toward that edge
# before the edge starts clipping it. Four separate allowances, each read off
# the golden itself, not one tuned number. Measured on the shipped golden
# (719x295): left 166px, top 26px, right 34px, bottom 28px.
# Over 13 good and 23 faulty captures of that design the worst remaining
# clearance was 21..27px on every good one and went as low as -33px on the
# cuts, with no overlap.
PRINT_MARGIN_CHECK_ENABLED = True
# Subtracted from every side's allowance. 0.0 = "cut when the clearance is
# gone"; raise it to flag a label before the print is physically clipped.
PRINT_MARGIN_SAFETY_PX = 0.0
# The backstop for content that moved a long way but still sits inside the
# label, so nothing is clipped and the per-side rule stays silent. Good
# captures never drifted more than 13px on any side; near-miss cuts sat at
# 20/29/32px, so 18 separates them with headroom either way.
PRINT_MARGIN_GLOBAL_CHECK_ENABLED = True
PRINT_MARGIN_GLOBAL_SHIFT_PX = 18.0
# How far inside the outline to look for print. Exists to keep the label's own
# dark cut edge (a 3-4px ring on a JPEG crop) from being read as print, which
# would peg all four margins at 0 and silently disable the check. Measured
# stable anywhere from 4 to 14 on the shipped golden.
PRINT_MARGIN_INK_EROSION_PX = 6
PRINT_MARGIN_MIN_INK_BLOB_PX = 20

# -- cropper: which detector produces the boxes CAPTURE GOLDEN/SAMPLE crop --
#   "onnx"      the trained YOLO model (best.onnx), as in every app7-11 file.
#   "classical" detect_labels.py's cv2-only rotated-rect detector — no
#               training/GPU, recall-first, meant for garment labels on
#               fabric. See detect_classical() below for the adapter.
CROPPER_MODE = os.environ.get("LABEL_CROPPER_MODE", "onnx").strip().lower()
if CROPPER_MODE not in ("onnx", "classical"):
    CROPPER_MODE = "onnx"


# -- comparison backend: how a candidate crop is judged against the golden --
#   "ssim"     the classic two-gate ORB+SSIM pipeline (unchanged default).
#   "convnext" the trained PairNet (golden-vs-candidate) via ONNX — see
#              pairnet_onnx.py and export_pairnet_onnx.py. Needs pairnet_encoder.onnx,
#              pairnet_head.onnx and pairnet_meta.json next to this file; if they are
#              absent the app silently stays on "ssim".
#
# Production choices baked in here (see pairnet_onnx.py for the full reasoning):
#   * ONE fold, not the 5-fold ensemble. Folds split candidates, not samples, so a single
#     fold already generalises across every sample type; ensembling would 5x the Pi cost
#     for a fraction of a point. Export the best-held-out fold (fold2 in our run).
#   * The sample id is never used at inference — only (golden, candidate) — which is exactly
#     production, where the sample is unknown but a golden reference has been captured.
COMPARE_MODE = os.environ.get("LABEL_COMPARE_MODE", "ssim").strip().lower()
if COMPARE_MODE not in ("ssim", "convnext"):
    COMPARE_MODE = "ssim"
# fault if P(faulty) >= this. Tune on your line; 0.5 is the calibrated default.
PAIRNET_THRESHOLD = float(os.environ.get("LABEL_PAIRNET_THRESHOLD", "0.5"))
# INT8 is smaller but can be SLOWER than fp32 on some CPUs (ConvNeXt is conv-heavy) —
# benchmark on the actual Pi before turning this on.
PAIRNET_INT8 = os.environ.get("LABEL_PAIRNET_INT8", "0").strip() in ("1", "true", "yes")
# app21: where the ConvNeXt backbone actually runs.
#   ""                      -> on this Pi, exactly as app20 did.
#   "http://192.168.0.x:8765" -> on that machine, via pairnet_server.py.
# A bare "host:port" is accepted and gets http:// prefixed. The remote is probed
# once at startup; if the probe fails the app falls back to the local CPU backend
# (if the .onnx files are present) and otherwise to SSIM, and says which it chose.
PAIRNET_REMOTE_URL = os.environ.get("LABEL_PAIRNET_REMOTE_URL", "").strip()
# How the candidate crop is put on the wire. Both are LOSSLESS, so they score
# identically; they trade Pi CPU against bytes. Measured on a 700x322 crop,
# this Pi on 2.4 GHz Wi-Fi (~5 MB/s):
#   "png"  308 KB, 41 ms encode -> ~122 ms   <- default; half the airtime
#   "raw"  676 KB,  1 ms encode -> ~156 ms   <- better on wired gigabit (~8 ms)
# Switch to "raw" if you plug the Pi into ethernet; there the PNG encode
# dominates and the bytes are free.
PAIRNET_WIRE = os.environ.get("LABEL_PAIRNET_WIRE", "png").strip().lower()
if PAIRNET_WIRE not in ("png", "raw"):
    PAIRNET_WIRE = "png"


def convnext_report(prob, threshold):
    """Wrap a PairNet fault probability in an InspectionReport so the whole DETECT
    pipeline (verdict, result text, debug plot) consumes it unchanged. gate2 is None,
    like a Gate-1 reject, because there is no SSIM map to show."""
    faulty = prob >= threshold
    reason = f"ConvNeXt PairNet: P(faulty)={prob:.3f} (threshold {threshold:.2f})"
    return InspectionReport(
        verdict=("REJECT_GATE2" if faulty else "PASS"),
        gate1=Gate1Result(passed=True, reasons=[reason]),
        gate2=None,
    )


def current_gate1_kwargs():
    """Built fresh on every call from the module globals above, so a
    SETTINGS change takes effect on the next CAPTURE GOLDEN/rebuild without
    needing a code change or restart."""
    return dict(
        size_tolerance_pct=SIZE_TOLERANCE_PCT,
        max_skew_deg=MAX_SKEW_DEG,
        min_area_frac=MIN_AREA_FRAC,
        ribbon_bridge_kernel_size=RIBBON_BRIDGE_KERNEL_SIZE,
        aspect_check_enabled=ASPECT_CHECK_ENABLED,
        aspect_tolerance_pct=ASPECT_TOLERANCE_PCT,
    )


def current_gate2_kwargs():
    return dict(
        ssim_win_size=SSIM_WIN_SIZE,
        ssim_defect_threshold=SSIM_DEFECT_THRESHOLD,
        diff_noise_floor=DIFF_NOISE_FLOOR,
        min_hotspot_area=MIN_HOTSPOT_AREA,
        overall_ssim_reject_threshold=OVERALL_SSIM_REJECT_THRESHOLD,
        min_good_matches=MIN_GOOD_MATCHES,
        orb_features=ORB_FEATURES,
        orb_fast_threshold=ORB_FAST_THRESHOLD,
        severity_frac_reject_threshold=SEVERITY_FRAC_REJECT_THRESHOLD,
        diff_severity_frac_reject_threshold=DIFF_SEVERITY_FRAC_REJECT_THRESHOLD,
        max_hotspot_frac_reject_threshold=MAX_HOTSPOT_FRAC_REJECT_THRESHOLD,
        missing_content_frac_reject_threshold=MISSING_CONTENT_FRAC_REJECT_THRESHOLD,
        weak_registration_match_ratio=WEAK_REGISTRATION_MATCH_RATIO,
        weak_registration_absolute_floor=WEAK_REGISTRATION_ABSOLUTE_FLOOR,
        use_contour_mask=USE_CONTOUR_MASK,
        pre_ssim_blur_kernel=PRE_SSIM_BLUR_KERNEL,
        edge_erosion_kernel=EDGE_EROSION_KERNEL,
        overall_ssim_check_enabled=OVERALL_SSIM_CHECK_ENABLED,
        severity_frac_check_enabled=SEVERITY_FRAC_CHECK_ENABLED,
        max_hotspot_frac_check_enabled=MAX_HOTSPOT_FRAC_CHECK_ENABLED,
        diff_severity_frac_check_enabled=DIFF_SEVERITY_FRAC_CHECK_ENABLED,
        missing_content_frac_check_enabled=MISSING_CONTENT_FRAC_CHECK_ENABLED,
        weak_registration_check_enabled=WEAK_REGISTRATION_CHECK_ENABLED,
        intensity_check_enabled=INTENSITY_CHECK_ENABLED,
        intensity_reject_threshold=INTENSITY_REJECT_THRESHOLD,
        deperiodize_enabled=DEPERIODIZE_ENABLED,
        deperiodize_edge_taper=DEPERIODIZE_EDGE_TAPER,
        deperiodize_min_radius_px=DEPERIODIZE_MIN_RADIUS_PX,
        deperiodize_baseline_window=DEPERIODIZE_BASELINE_WINDOW,
        deperiodize_peak_ratio=DEPERIODIZE_PEAK_RATIO,
        deperiodize_max_suppression=DEPERIODIZE_MAX_SUPPRESSION,
        illum_normalize_enabled=ILLUM_NORMALIZE_ENABLED,
        illum_normalize_bg_size=ILLUM_NORMALIZE_BG_SIZE,
        illum_normalize_blur_kernel=ILLUM_NORMALIZE_BLUR_KERNEL,
        illum_normalize_target_scale=ILLUM_NORMALIZE_TARGET_SCALE,
        # -- app17 --
        intensity_percentile=INTENSITY_PERCENTILE,
        warp_validity_enabled=WARP_VALIDITY_ENABLED,
        warp_validity_erosion=WARP_VALIDITY_EROSION,
        orb_bucket_enabled=ORB_BUCKET_ENABLED,
        orb_bucket_grid=ORB_BUCKET_GRID,
        local_refine_enabled=LOCAL_REFINE_ENABLED,
        local_refine_grid=LOCAL_REFINE_GRID,
        local_refine_max_shift=LOCAL_REFINE_MAX_SHIFT,
        local_refine_min_response=LOCAL_REFINE_MIN_RESPONSE,
        blur_match_enabled=BLUR_MATCH_ENABLED,
        blur_match_max_sigma=BLUR_MATCH_MAX_SIGMA,
        blur_match_tolerance=BLUR_MATCH_TOLERANCE,
        sharpness_gate_enabled=SHARPNESS_GATE_ENABLED,
        sharpness_ratio_min=SHARPNESS_RATIO_MIN,
        hotspot_shift_test_enabled=HOTSPOT_SHIFT_TEST_ENABLED,
        hotspot_shift_tolerance_px=HOTSPOT_SHIFT_TOLERANCE_PX,
        hotspot_shift_min_ncc=HOTSPOT_SHIFT_MIN_NCC,
        untrusted_registration_blocks_metrics=UNTRUSTED_REGISTRATION_BLOCKS_METRICS,
        illum_noise_guard_enabled=ILLUM_NOISE_GUARD_ENABLED,
        illum_min_local_contrast=ILLUM_MIN_LOCAL_CONTRAST,
        hotspot_shift_min_sharpness=HOTSPOT_SHIFT_MIN_SHARPNESS,
        silhouette_check_enabled=SILHOUETTE_CHECK_ENABLED,
        print_margin_check_enabled=PRINT_MARGIN_CHECK_ENABLED,
        print_margin_safety_px=PRINT_MARGIN_SAFETY_PX,
        print_margin_global_check_enabled=PRINT_MARGIN_GLOBAL_CHECK_ENABLED,
        print_margin_global_shift_px=PRINT_MARGIN_GLOBAL_SHIFT_PX,
        print_margin_ink_erosion_px=PRINT_MARGIN_INK_EROSION_PX,
        print_margin_min_ink_blob_px=PRINT_MARGIN_MIN_INK_BLOB_PX,
        silhouette_diff_reject_threshold=SILHOUETTE_DIFF_REJECT_THRESHOLD,
        silhouette_edge_tolerance_px=SILHOUETTE_EDGE_TOLERANCE_PX,
    )

# -- classifier (CLASSIFY FAULTS mode) --
# Everything here mirrors resnet50-train.ipynb exactly; changing a value
# without retraining silently degrades the predictions.
CLASSIFIER_PATH = BASE_DIR / "best_model.onnx"     # exported ResNet50 classifier
# ImageFolder class order == sorted folder names in the training set.
CLASSIFIER_CLASSES = [
    "Cutting",
    "Folding",
    "Non_Faulty",
    "Shade_color",
    "Text_distortion",
    "Weaving_Peak",
    "Yarn_Missing",
]
CLASSIFIER_OK_CLASS = "Non_Faulty"                    # the one non-defect class
CLASSIFIER_INPUT_SIZE = (256, 640)                    # (height, width) — notebook TARGET_SIZE
CLASSIFIER_MEAN = (0.485, 0.456, 0.406)
CLASSIFIER_STD = (0.229, 0.224, 0.225)
# Only annotates the report; a low-confidence prediction is still reported as
# the predicted class rather than silently turned into something else.
CLASSIFIER_LOW_CONF = float(os.environ.get("LABEL_CLASSIFY_LOW_CONF", "0.60"))

START_MODE = os.environ.get("LABEL_APP_MODE", "detect").strip().lower()
if START_MODE not in ("detect", "classify"):
    START_MODE = "detect"

MODE_SUBTITLE = {
    # Kept short deliberately: the header row (title + subtitle + both mode
    # buttons) has to fit inside a FIXED 1280px window — a longer subtitle
    # here is exactly what pushed content off the visible edge before (see
    # the SETTINGS-button comment further down for the measured numbers).
    "detect": "YOLO • Gate 1+2 (golden vs sample)",
    "classify": "YOLO • ResNet50 classifier",
}

# -- colors --
BG = "#181a1d"
PANEL = "#23262b"
FG = "#f2f4f7"
MUTED = "#a8b0bb"
GREEN = "#00aa55"
BLUE = "#0077cc"
GREY = "#555b63"
GOLD = "#b8860b"


# ============================================================
# SETTINGS REGISTRY — everything the SETTINGS window can edit
# ============================================================
#
# One entry per tunable: which module-level global it reads/writes, the
# label + one-line description shown in the SETTINGS window, its type, and
# (for numbers) a sane min/max/step for the spinbox. "group" controls which
# labeled section of the Thresholds tab it appears under. Nothing here is
# consulted by the pipeline directly — the pipeline only ever reads the
# bare global (e.g. SEVERITY_FRAC_REJECT_THRESHOLD); this registry exists
# purely to let the SETTINGS window edit those globals generically instead
# of needing one hand-written widget per setting.
SettingSpec = dataclasses.make_dataclass(
    "SettingSpec",
    ["key", "group", "label", "description", "kind", "default",
     ("minimum", float, 0.0), ("maximum", float, 1.0), ("step", float, 0.01)],
)

SETTING_SPECS = [
    # -- Gate 1: structural (shape/size) --
    SettingSpec("SIZE_TOLERANCE_PCT", "Gate 1 — Structural", "Size tolerance",
                "How far width/height may deviate from the golden's size before rejecting as chopped/oversized (fraction, e.g. 0.35 = ±35%).",
                "float", SIZE_TOLERANCE_PCT, 0.05, 1.0, 0.01),
    SettingSpec("MAX_SKEW_DEG", "Gate 1 — Structural", "Max skew (deg)",
                "Corner-skew tolerance in degrees — currently has NO effect, the skew-reject check is disabled in the pipeline.",
                "float", MAX_SKEW_DEG, 0.0, 45.0, 0.5),
    SettingSpec("MIN_AREA_FRAC", "Gate 1 — Structural", "Min blob area",
                "Minimum contour area, as a fraction of the crop, to be treated as a real blob instead of noise.",
                "float", MIN_AREA_FRAC, 0.005, 0.5, 0.005),
    SettingSpec("RIBBON_BRIDGE_KERNEL_SIZE", "Gate 1 — Structural", "Ribbon-bridge kernel (px)",
                "How wide a gap (e.g. a printed divider line) can span and still be treated as one label instead of a false 'uncut ribbon' reject.",
                "int", RIBBON_BRIDGE_KERNEL_SIZE, 3, 121, 2),

    # -- Gate 2: registration / image processing --
    SettingSpec("PRE_SSIM_BLUR_KERNEL", "Gate 2 — Image processing", "Pre-SSIM blur (px)",
                "Gaussian blur applied to both images before SSIM/diff comparison — higher suppresses fine fabric-weave noise but can hide small real defects. Preview this on the Image Preview tab.",
                "int", PRE_SSIM_BLUR_KERNEL, 1, 31, 2),
    SettingSpec("EDGE_EROSION_KERNEL", "Gate 2 — Image processing", "Edge erosion (px)",
                "How far the compared region is pulled in from the label's outer edge — higher avoids edge/registration noise but shrinks the area actually checked.",
                "int", EDGE_EROSION_KERNEL, 1, 61, 2),
    SettingSpec("SSIM_WIN_SIZE", "Gate 2 — Image processing", "SSIM window (px)",
                "SSIM's local comparison window size — smaller finds finer defects but is noisier.",
                "int", SSIM_WIN_SIZE, 3, 31, 2),
    SettingSpec("USE_CONTOUR_MASK", "Gate 2 — Image processing", "Use full-silhouette mask",
                "Compare using the label's whole filled silhouette (on) vs. only per-pixel bright regions (off) — on helps low-contrast prints but can add edge noise.",
                "bool", USE_CONTOUR_MASK, 0, 1, 1),

    # -- Gate 2: periodicity suppression --
    SettingSpec("DEPERIODIZE_ENABLED", "Gate 2 — Periodicity suppression", "Suppress periodic texture — enabled",
                "Notch the golden's own periodic weave/sheen frequency band out of both images before SSIM/diff. Untick to compare on the raw (still blurred/masked) images as before.",
                "bool", DEPERIODIZE_ENABLED, 0, 1, 1),
    SettingSpec("DEPERIODIZE_PEAK_RATIO", "Gate 2 — Periodicity suppression", "Periodicity sensitivity",
                "How far a frequency band's energy must sit above its local natural-image baseline before it's treated as background texture and suppressed. Lower = more aggressive.",
                "float", DEPERIODIZE_PEAK_RATIO, 1.05, 5.0, 0.05),
    SettingSpec("DEPERIODIZE_MAX_SUPPRESSION", "Gate 2 — Periodicity suppression", "Max suppression",
                "Ceiling on how much of a flagged frequency band's energy gets removed (never a hard notch to zero).",
                "float", DEPERIODIZE_MAX_SUPPRESSION, 0.0, 1.0, 0.05),
    SettingSpec("DEPERIODIZE_MIN_RADIUS_PX", "Gate 2 — Periodicity suppression", "Protected low-frequency radius (bins)",
                "Frequency-domain radius below this (large-scale content: overall shading, the print/logo's own coarse shape) is never suppressed, however periodic it looks.",
                "float", DEPERIODIZE_MIN_RADIUS_PX, 0.0, 30.0, 1.0),
    SettingSpec("DEPERIODIZE_BASELINE_WINDOW", "Gate 2 — Periodicity suppression", "Baseline smoothing (bins)",
                "2D neighborhood size (frequency bins) averaged around each bin to estimate its local 'natural image' baseline before flagging it as periodic — per-bin, so directional (e.g. twill/satin) weave peaks are caught, not just isotropic ones.",
                "int", DEPERIODIZE_BASELINE_WINDOW, 3, 51, 2),
    SettingSpec("DEPERIODIZE_EDGE_TAPER", "Gate 2 — Periodicity suppression", "FFT edge taper",
                "Tukey-window edge taper (fraction of each axis) applied before the FFT, purely to stop the label crop's hard boundary from leaking spurious low-frequency energy into the spectrum.",
                "float", DEPERIODIZE_EDGE_TAPER, 0.0, 0.9, 0.05),

    # -- Gate 2: illumination normalization --
    SettingSpec("ILLUM_NORMALIZE_ENABLED", "Gate 2 — Illumination normalization", "Flatten scene lighting — enabled",
                "Estimate a smooth background-brightness field on both golden and candidate and divide it back out, before anything else in Gate 2 sees them — corrects a lighting gradient/vignetting/a shadow across the label, not just overall exposure.",
                "bool", ILLUM_NORMALIZE_ENABLED, 0, 1, 1),
    SettingSpec("ILLUM_NORMALIZE_TARGET_SCALE", "Gate 2 — Illumination normalization", "Target background brightness",
                "Output grey level a pixel that exactly matches its own local background estimate maps to (fixed, not exposure-dependent — the division already cancels out overall brightness).",
                "float", ILLUM_NORMALIZE_TARGET_SCALE, 50.0, 200.0, 5.0),
    SettingSpec("ILLUM_NORMALIZE_BG_SIZE", "Gate 2 — Illumination normalization", "Background estimate resolution (px)",
                "Fixed square resolution the smooth background field is built at, regardless of the input crop's own size — keeps the blur's effective radius consistent across different crop sizes.",
                "int", ILLUM_NORMALIZE_BG_SIZE, 50, 500, 10),
    SettingSpec("ILLUM_NORMALIZE_BLUR_KERNEL", "Gate 2 — Illumination normalization", "Background blur kernel (px)",
                "Gaussian blur kernel at that fixed resolution used to estimate the background — large on purpose, so fine print/texture is averaged away entirely and only the slow lighting gradient remains.",
                "int", ILLUM_NORMALIZE_BLUR_KERNEL, 11, 201, 10),

    # -- Gate 2: registration confidence --
    SettingSpec("MIN_GOOD_MATCHES", "Gate 2 — Registration", "Min matches to attempt fit",
                "Minimum ORB keypoint matches needed before even attempting a registration fit (below this, falls back to geometric alignment).",
                "int", MIN_GOOD_MATCHES, 4, 100, 1),
    SettingSpec("ORB_FEATURES", "Gate 2 — Registration", "Max ORB keypoints",
                "Max ORB keypoints detected per image — more can help texture-poor labels but is slower.",
                "int", ORB_FEATURES, 200, 8000, 100),
    SettingSpec("ORB_FAST_THRESHOLD", "Gate 2 — Registration", "ORB FAST contrast threshold",
                "How much a pixel must differ from its surroundings to count as a corner. This, not 'Max ORB keypoints', is what starves a faint low-contrast label: OpenCV's default of 20 (used by app17/app18) returned 2 keypoints on the lowest-texture golden here and registration failed 16/16 times, withholding every Gate 2 score. At 5 the same golden gives 695 keypoints and registration succeeds 16/16. Lower = more keypoints on faint labels; raise toward 20 for the old behaviour.",
                "int", ORB_FAST_THRESHOLD, 1, 60, 1),
    SettingSpec("WEAK_REGISTRATION_MATCH_RATIO", "Gate 2 — Registration", "Weak-registration ratio",
                "Minimum ORB matches required, as a fraction of the golden's own keypoint count, before the alignment is trusted at all.",
                "float", WEAK_REGISTRATION_MATCH_RATIO, 0.0, 1.0, 0.01),
    SettingSpec("WEAK_REGISTRATION_ABSOLUTE_FLOOR", "Gate 2 — Registration", "Weak-registration floor",
                "Minimum ORB matches required no matter how few keypoints the golden itself has.",
                "int", WEAK_REGISTRATION_ABSOLUTE_FLOOR, 0, 500, 5),

    # -- Gate 2: reject thresholds --
    # Each reject condition has a companion "...CHECK_ENABLED" tickbox
    # directly below it. Unticked means that condition is never evaluated
    # against the decision at all — not just re-thresholded to something
    # permissive — so a disabled check also cannot appear in the report's
    # reasons list.
    SettingSpec("OVERALL_SSIM_REJECT_THRESHOLD", "Gate 2 — Reject thresholds", "Overall SSIM floor",
                "Reject if whole-label SSIM similarity falls below this AND there's enough hot-spot area to back it up.",
                "float", OVERALL_SSIM_REJECT_THRESHOLD, 0.0, 1.0, 0.01),
    SettingSpec("OVERALL_SSIM_CHECK_ENABLED", "Gate 2 — Reject thresholds", "Overall SSIM floor — enabled",
                "Untick to turn this check off completely: overall SSIM will never reject on its own.",
                "bool", OVERALL_SSIM_CHECK_ENABLED, 0, 1, 1),
    SettingSpec("SEVERITY_FRAC_REJECT_THRESHOLD", "Gate 2 — Reject thresholds", "Severity fraction",
                "Reject if the area-weighted structural mismatch (texture/shape defects) exceeds this fraction of the label.",
                "float", SEVERITY_FRAC_REJECT_THRESHOLD, 0.0, 1.0, 0.005),
    SettingSpec("SEVERITY_FRAC_CHECK_ENABLED", "Gate 2 — Reject thresholds", "Severity fraction — enabled",
                "Untick to turn this check off completely: severity_frac will never reject on its own.",
                "bool", SEVERITY_FRAC_CHECK_ENABLED, 0, 1, 1),
    SettingSpec("DIFF_SEVERITY_FRAC_REJECT_THRESHOLD", "Gate 2 — Reject thresholds", "Diff-severity fraction",
                "Reject if the area-weighted raw pixel-value mismatch (flat/solid defects, e.g. missing print) exceeds this fraction.",
                "float", DIFF_SEVERITY_FRAC_REJECT_THRESHOLD, 0.0, 1.0, 0.005),
    SettingSpec("DIFF_SEVERITY_FRAC_CHECK_ENABLED", "Gate 2 — Reject thresholds", "Diff-severity fraction — enabled",
                "Untick to turn this check off completely: diff_severity_frac will never reject on its own.",
                "bool", DIFF_SEVERITY_FRAC_CHECK_ENABLED, 0, 1, 1),
    SettingSpec("MAX_HOTSPOT_FRAC_REJECT_THRESHOLD", "Gate 2 — Reject thresholds", "Max single hot-spot fraction",
                "Reject if any single hot spot covers more than this fraction of the label.",
                "float", MAX_HOTSPOT_FRAC_REJECT_THRESHOLD, 0.0, 1.0, 0.01),
    SettingSpec("MAX_HOTSPOT_FRAC_CHECK_ENABLED", "Gate 2 — Reject thresholds", "Max single hot-spot fraction — enabled",
                "Untick to turn this check off completely: max_hotspot_frac will never reject on its own.",
                "bool", MAX_HOTSPOT_FRAC_CHECK_ENABLED, 0, 1, 1),
    SettingSpec("MIN_HOTSPOT_AREA", "Gate 2 — Reject thresholds", "Min hot-spot area (px)",
                "Hot-spot regions smaller than this many pixels are discarded as noise.",
                "int", MIN_HOTSPOT_AREA, 1, 2000, 5),
    SettingSpec("DIFF_NOISE_FLOOR", "Gate 2 — Reject thresholds", "Diff noise floor (0-255)",
                "Raw pixel-brightness difference below this is ignored as camera/lighting noise, not a real difference.",
                "int", DIFF_NOISE_FLOOR, 0, 255, 1),
    SettingSpec("SSIM_DEFECT_THRESHOLD", "Gate 2 — Reject thresholds", "Local SSIM defect cutoff",
                "Local SSIM below this value marks that pixel as anomalous (part of a hot spot).",
                "float", SSIM_DEFECT_THRESHOLD, 0.0, 1.0, 0.01),
    SettingSpec("MISSING_CONTENT_FRAC_REJECT_THRESHOLD", "Gate 2 — Reject thresholds", "Missing-content fraction",
                "Reject if this much of the golden's label area has no corresponding candidate data after a confident alignment (e.g. a cut/rolled print).",
                "float", MISSING_CONTENT_FRAC_REJECT_THRESHOLD, 0.0, 1.0, 0.01),
    SettingSpec("MISSING_CONTENT_FRAC_CHECK_ENABLED", "Gate 2 — Reject thresholds", "Missing-content fraction — enabled",
                "Untick to turn this check off completely: missing content will never reject on its own.",
                "bool", MISSING_CONTENT_FRAC_CHECK_ENABLED, 0, 1, 1),
    SettingSpec("WEAK_REGISTRATION_CHECK_ENABLED", "Gate 2 — Reject thresholds", "Weak-registration reject — enabled",
                "Untick to turn this check off completely: too-few-ORB-matches will never reject on its own (the ratio/floor settings are on the Registration group above).",
                "bool", WEAK_REGISTRATION_CHECK_ENABLED, 0, 1, 1),
    SettingSpec("INTENSITY_REJECT_THRESHOLD", "Gate 2 — Reject thresholds", "Peak intensity",
                "Reject if the single brightest point of the anomaly map (1 - local SSIM, at its most anomalous pixel) exceeds this — independent of how much AREA that point covers, unlike severity_frac.",
                "float", INTENSITY_REJECT_THRESHOLD, 0.0, 2.0, 0.01),
    SettingSpec("INTENSITY_CHECK_ENABLED", "Gate 2 — Reject thresholds", "Peak intensity — enabled",
                "On by default in app17 at 1.5 (the value these samples were tuned with). Untick to drop peak anomaly intensity from the reject logic entirely.",
                "bool", INTENSITY_CHECK_ENABLED, 0, 1, 1),
    SettingSpec("INTENSITY_PERCENTILE", "Gate 2 — Reject thresholds", "Peak intensity — percentile",
                "Which percentile of the anomaly map peak_intensity reads. 100 = the single brightest pixel (app16's behaviour, and what the threshold above was tuned against). Lower it (99.5) so one outlying pixel cannot decide a verdict — then re-check the threshold.",
                "float", INTENSITY_PERCENTILE, 50.0, 100.0, 0.1),

    # -- app17: fixes for the SSIM anomaly map ----------------------------
    # Each of these addresses a specific, measured cause of anomaly-map
    # energy that was not a defect. See the module docstring for the
    # numbers. All default ON; untick any one to back it out live.
    SettingSpec("WARP_VALIDITY_ENABLED", "Gate 2 — app17 anomaly-map fixes", "Warp-validity mask",
                "Exclude pixels the warp had no candidate data for, derived from the transform itself rather than approximated by eroding the golden's mask inward. A median 12.8% (up to 36%) of app16's anomaly energy sat in that band.",
                "bool", WARP_VALIDITY_ENABLED, 0, 1, 1),
    SettingSpec("WARP_VALIDITY_EROSION", "Gate 2 — app17 anomaly-map fixes", "Warp-validity erosion (px)",
                "How far inside the warp's valid region to pull the compared area, dropping the interpolation fringe where real data blends with the border fill.",
                "int", WARP_VALIDITY_EROSION, 1, 41, 2),
    SettingSpec("ORB_BUCKET_ENABLED", "Gate 2 — app17 anomaly-map fixes", "Grid-bucketed ORB",
                "Detect keypoints per grid cell with a per-cell cap, so one high-texture element cannot own the fit. Measured on the QR/purple-block golden: 92.1% of keypoints on the QR alone, which pinned the homography there and left the far end of the label unconstrained.",
                "bool", ORB_BUCKET_ENABLED, 0, 1, 1),
    SettingSpec("ORB_BUCKET_GRID", "Gate 2 — app17 anomaly-map fixes", "ORB bucket grid (columns)",
                "Number of columns in the keypoint grid; rows are derived from the image's aspect ratio. Higher = more even spatial coverage, fewer keypoints per cell.",
                "int", ORB_BUCKET_GRID, 1, 16, 1),
    SettingSpec("LOCAL_REFINE_ENABLED", "Gate 2 — app17 anomaly-map fixes", "Local (piecewise) refinement",
                "Refine alignment per grid tile after the global fit. A single homography cannot represent a residual that is ~0 at one end of the label and several px at the other; measured spread was 2.5x larger on rejected pairs than on accepted ones. NOT the global ECC pass app13 reverted.",
                "bool", LOCAL_REFINE_ENABLED, 0, 1, 1),
    SettingSpec("LOCAL_REFINE_GRID", "Gate 2 — app17 anomaly-map fixes", "Refinement grid (columns)",
                "Tile count across the label for the per-tile shift estimate. Higher follows finer warping but gives each tile less content to correlate.",
                "int", LOCAL_REFINE_GRID, 2, 16, 1),
    SettingSpec("LOCAL_REFINE_MAX_SHIFT", "Gate 2 — app17 anomaly-map fixes", "Refinement max shift (px)",
                "Largest per-tile correction allowed. This is the cap that stops a real defect being aligned away — keep it near the residual you actually expect, not larger.",
                "float", LOCAL_REFINE_MAX_SHIFT, 1.0, 60.0, 1.0),
    SettingSpec("LOCAL_REFINE_MIN_RESPONSE", "Gate 2 — app17 anomaly-map fixes", "Refinement min response",
                "Phase-correlation response a tile must reach before its shift is trusted. A genuine missing stitch or stain has no matching content to lock onto, so its response stays low and its tile is discarded rather than believed.",
                "float", LOCAL_REFINE_MIN_RESPONSE, 0.0, 1.0, 0.01),
    SettingSpec("BLUR_MATCH_ENABLED", "Gate 2 — app17 anomaly-map fixes", "Match sharpness before SSIM",
                "Soften whichever image is sharper until both carry the same high-frequency energy. Three consecutive captures of ONE unchanged label scored severity 0.060/0.023/0.072 — the only thing tracking the verdict was sharpness (Laplacian variance 101.8/109.3/100.4).",
                "bool", BLUR_MATCH_ENABLED, 0, 1, 1),
    SettingSpec("BLUR_MATCH_MAX_SIGMA", "Gate 2 — app17 anomaly-map fixes", "Blur-match max sigma",
                "Upper bound on the Gaussian sigma the sharpness matcher may apply. Caps how much detail it is allowed to throw away to make the two images agree.",
                "float", BLUR_MATCH_MAX_SIGMA, 0.0, 6.0, 0.1),
    SettingSpec("BLUR_MATCH_TOLERANCE", "Gate 2 — app17 anomaly-map fixes", "Blur-match tolerance",
                "How close the two sharpness measurements must already be before matching is skipped as unnecessary (0.05 = within 5%).",
                "float", BLUR_MATCH_TOLERANCE, 0.0, 0.5, 0.01),
    SettingSpec("SHARPNESS_GATE_ENABLED", "Gate 2 — app17 anomaly-map fixes", "Report low sharpness",
                "Record the candidate/golden sharpness ratio and raise it as its own condition when it is too low. Reported only — it never rejects on its own, so turning it on cannot change a verdict.",
                "bool", SHARPNESS_GATE_ENABLED, 0, 1, 1),
    SettingSpec("SHARPNESS_RATIO_MIN", "Gate 2 — app17 anomaly-map fixes", "Sharpness ratio floor",
                "Below this fraction of the golden's high-frequency detail, the capture is reported as too soft to judge — re-capture rather than treating the scores as a defect.",
                "float", SHARPNESS_RATIO_MIN, 0.0, 1.0, 0.01),
    SettingSpec("HOTSPOT_SHIFT_TEST_ENABLED", "Gate 2 — app17 anomaly-map fixes", "Hot-spot shift test",
                "Test each hot spot for a small offset that explains it. 64-68% of app16's anomaly energy sat on the boundary of the golden's own print, because a sub-pixel residual at a 1-2px stroke decorrelates it completely. Explained hot spots are still listed but excluded from the severity scores.",
                "bool", HOTSPOT_SHIFT_TEST_ENABLED, 0, 1, 1),
    SettingSpec("HOTSPOT_SHIFT_TOLERANCE_PX", "Gate 2 — app17 anomaly-map fixes", "Position tolerance (px)",
                "THE margin-of-error knob: how far content may have moved and still count as the same content. Raise to tolerate sloppier alignment, lower to demand tighter positioning. Content itself still has to match — a wrong character has no offset that makes it fit.",
                "float", HOTSPOT_SHIFT_TOLERANCE_PX, 0.0, 40.0, 1.0),
    SettingSpec("HOTSPOT_SHIFT_MIN_NCC", "Gate 2 — app17 anomaly-map fixes", "Shift-match min NCC",
                "Normalised cross-correlation the best offset must reach before a hot spot is written off as displacement. Higher = stricter (fewer hot spots dismissed), lower = more forgiving.",
                "float", HOTSPOT_SHIFT_MIN_NCC, 0.0, 1.0, 0.01),
    SettingSpec("UNTRUSTED_REGISTRATION_BLOCKS_METRICS", "Gate 2 — app17 anomaly-map fixes", "Withhold untrusted metrics",
                "OFF by default in app19. When ON, an untrusted registration withdraws every Gate 2 score and reports the pair as UNVERIFIABLE. That hid real verdicts once ORB was starved: a label reading peak_intensity 1.642 against a 1.5 threshold was drawn red and still ACCEPTED, because the value had been withdrawn after the reason text was written. app19 fixes the starvation at its source (see ORB FAST contrast threshold) so the scores are trustworthy. Turn this back ON if registration starts failing again — with it off, a genuinely failed alignment is scored anyway, which is how app16 reported severity_frac=0.615 for a bare patch of background mat.",
                "bool", UNTRUSTED_REGISTRATION_BLOCKS_METRICS, 0, 1, 1),
    SettingSpec("ILLUM_NOISE_GUARD_ENABLED", "Gate 2 — app17 anomaly-map fixes", "Illumination noise guard",
                "Fade out illumination normalisation where the region is nearly uniform. There the background estimate IS the signal, so the division amplifies pure sensor noise to full contrast — observed turning a bare patch of mat into a solid field of anomaly.",
                "bool", ILLUM_NOISE_GUARD_ENABLED, 0, 1, 1),
    SettingSpec("ASPECT_CHECK_ENABLED", "Gate 1 — Structural", "Aspect-ratio check",
                "OFF by default. Rejects a label whose height/width ratio differs from the golden's by more than the tolerance below. Measured over 31 genuine captures of one unchanged design, the ratio spans 0.894-1.110 on its own, and the mis-cut labels sat at 0.856-0.893 — overlapping. Use the mis-cut (silhouette) check in Gate 2 instead; turn this on only for a design with genuinely tight proportions.",
                "bool", ASPECT_CHECK_ENABLED, 0, 1, 1),
    SettingSpec("ASPECT_TOLERANCE_PCT", "Gate 1 — Structural", "Aspect-ratio tolerance",
                "How far the candidate's proportions may differ from the golden's. The measured spread on genuine captures of one design is +/-11%, so 0.20 leaves headroom and 0.12 does not.",
                "float", ASPECT_TOLERANCE_PCT, 0.0, 1.0, 0.01),

    SettingSpec("SILHOUETTE_CHECK_ENABLED", "Gate 2 — app17 anomaly-map fixes", "Mis-cut (silhouette) check",
                "Compare the two labels' OUTLINES after alignment. Nothing else in Gate 2 can see a shape defect: every mask it uses is an intersection of the two silhouettes, so a mis-cut unit whose print matches scores 0.000 on severity, diff and max-hotspot alike.",
                "bool", SILHOUETTE_CHECK_ENABLED, 0, 1, 1),
    SettingSpec("SILHOUETTE_DIFF_REJECT_THRESHOLD", "Gate 2 — app17 anomaly-map fixes", "Mis-cut reject threshold",
                "Reject when this fraction of the golden's area is covered by one label but not the other. Its own axis with its own threshold — a shape defect should not have to clear a bar tuned for texture. Measured: 0.006-0.072 good, 0.166-0.175 mis-cut.",
                "float", SILHOUETTE_DIFF_REJECT_THRESHOLD, 0.0, 1.0, 0.01),
    SettingSpec("SILHOUETTE_EDGE_TOLERANCE_PX", "Gate 2 — app17 anomaly-map fixes", "Mis-cut edge tolerance (px)",
                "Width of the band along the golden's outline that is ignored, so ordinary registration slop at the edge cannot accumulate around the perimeter into a false mis-cut. Position may drift this far; shape may not.",
                "int", SILHOUETTE_EDGE_TOLERANCE_PX, 0, 40, 1),
    SettingSpec("PRINT_MARGIN_CHECK_ENABLED", "Gate 2 — app18 cutting check", "Per-side print-margin check",
                "Is the print cut off? On the golden the content stops a set distance short of each label edge; that distance is how far it may drift toward that edge before being clipped. Four allowances, each read off the golden itself, instead of one tuned number. Measured on the shipped golden: left 166px, top 26px, right 34px, bottom 28px.",
                "bool", PRINT_MARGIN_CHECK_ENABLED, 0, 1, 1),
    SettingSpec("PRINT_MARGIN_SAFETY_PX", "Gate 2 — app18 cutting check", "Per-side safety margin (px)",
                "Subtracted from every side's allowance. 0 means 'reject once the clearance is gone', i.e. exactly when the label's edge starts clipping the print. Raise it to flag a unit before the print is physically cut.",
                "float", PRINT_MARGIN_SAFETY_PX, 0.0, 60.0, 0.5),
    SettingSpec("PRINT_MARGIN_GLOBAL_CHECK_ENABLED", "Gate 2 — app18 cutting check", "Global shift check",
                "Catches content that moved a long way but still sits inside the label, so nothing is clipped and the per-side rule stays silent. Without this a badly off-position print on a generously-margined label passes.",
                "bool", PRINT_MARGIN_GLOBAL_CHECK_ENABLED, 0, 1, 1),
    SettingSpec("PRINT_MARGIN_GLOBAL_SHIFT_PX", "Gate 2 — app18 cutting check", "Global shift threshold (px)",
                "How far the content may sit from where the golden puts it, on any side, even when nothing is cut. Calibrated for the shipped golden (short side 295px): good captures never drifted more than 12px, near-miss cuts sat at 19/30/33px. Unlike the per-side allowances above — which the golden supplies and which never need retuning — this is an absolute pixel count, so re-check it when switching to a design with a much larger or smaller crop (measured good drift ran ~1-2% of the short side on the biggest crops and ~14% on the smallest).",
                "float", PRINT_MARGIN_GLOBAL_SHIFT_PX, 0.0, 200.0, 1.0),
    SettingSpec("PRINT_MARGIN_INK_EROSION_PX", "Gate 2 — app18 cutting check", "Ink search inset (px)",
                "How far inside the label's outline to look for print. Keeps the label's own dark cut edge from being read as print, which would peg all four margins at 0 and silently disable the check. Measured stable from 4 to 14 on the shipped golden.",
                "int", PRINT_MARGIN_INK_EROSION_PX, 0, 40, 1),
    SettingSpec("PRINT_MARGIN_MIN_INK_BLOB_PX", "Gate 2 — app18 cutting check", "Min ink blob (px)",
                "Smallest connected ink blob believed to be print. Stops weave texture and sensor speckle from extending the print's bounding box and shrinking a margin that is really there.",
                "int", PRINT_MARGIN_MIN_INK_BLOB_PX, 1, 400, 1),
    SettingSpec("HOTSPOT_SHIFT_MIN_SHARPNESS", "Gate 2 — app17 anomaly-map fixes", "Shift test — sharpness floor",
                "Below this sharpness ratio the hot-spot shift test is switched off rather than trusted: on a soft enough capture everything correlates with everything. Observed at 0.144, where it dismissed all 18 hot spots and zeroed every severity score.",
                "float", HOTSPOT_SHIFT_MIN_SHARPNESS, 0.0, 1.0, 0.01),
    SettingSpec("ILLUM_MIN_LOCAL_CONTRAST", "Gate 2 — app17 anomaly-map fixes", "Noise-guard contrast floor",
                "Local standard deviation (grey levels) below which the illumination correction is faded out. Higher protects more area from noise amplification but corrects less real shading.",
                "float", ILLUM_MIN_LOCAL_CONTRAST, 0.0, 40.0, 0.5),

    # -- Detector (YOLO) --
    SettingSpec("CONF_THRESHOLD", "Detector (YOLO)", "Confidence threshold",
                "Minimum YOLO confidence for a detection to be kept. Only used in ONNX cropper mode.",
                "float", CONF_THRESHOLD, 0.0, 1.0, 0.01),
    SettingSpec("IOU_THRESHOLD", "Detector (YOLO)", "NMS IoU threshold",
                "Overlap threshold for merging duplicate YOLO detections (non-max suppression). Only used in ONNX cropper mode.",
                "float", IOU_THRESHOLD, 0.0, 1.0, 0.01),

    # -- Adaptive calibration --
    SettingSpec("ADAPTIVE_FLOOR_FRACTION", "Calibration", "Adaptive floor fraction",
                "How far below the manual threshold above the adaptive calibration is allowed to tighten (1.0 = never tighten; use the manual value as-is).",
                "float", ADAPTIVE_FLOOR_FRACTION, 0.0, 1.0, 0.05),
    SettingSpec("ADAPTIVE_SAFETY_MULTIPLIER", "Calibration", "Adaptive safety multiplier",
                "Safety margin multiplied onto the measured noise floor whenever tightening below the manual threshold is allowed.",
                "float", ADAPTIVE_SAFETY_MULTIPLIER, 1.0, 10.0, 0.5),
    SettingSpec("SYNTHETIC_PROBE_COUNT", "Calibration", "Synthetic probe count",
                "How many synthetic noise variants of the golden are generated (rotation/brightness/blur/perspective/color) to estimate its noise floor.",
                "int", SYNTHETIC_PROBE_COUNT, 1, 64, 1),

    # -- Classify mode --
    SettingSpec("CLASSIFIER_LOW_CONF", "Classify mode", "Low-confidence cutoff",
                "Predictions below this confidence are still shown as the predicted class, just flagged '[low confidence]'.",
                "float", CLASSIFIER_LOW_CONF, 0.0, 1.0, 0.05),
]

# Defaults captured at import time (before any SETTINGS change), so the
# window's "Reset to defaults" button has something to reset back to.
SETTING_DEFAULTS = {spec.key: spec.default for spec in SETTING_SPECS}


# ============================================================
# PERSISTED SETTINGS  (settings.json)
# ============================================================
#
# Everything the SETTINGS window can change lives in a module-level global
# (see the registry above). Those globals reset to their hard-coded values
# on every launch, so a threshold the operator tuned — or a check they
# switched off — was lost the moment the app closed. This block mirrors
# them into a JSON file next to the app and reads it back at import time,
# BEFORE the GUI is built: `_build_thresholds_tab` seeds each widget from
# `globals()[spec.key]`, so restoring the globals here is all it takes for
# the window to open showing the saved values.
#
# Deliberately loaded AFTER SETTING_DEFAULTS is captured: "Reset to
# Defaults" must mean the factory values, not whatever was last saved.
#
# The file is a plain readable dict of KEY -> value, so it can be diffed,
# version-controlled per machine, or hand-edited between runs.

SETTINGS_FILE = BASE_DIR / "settings.json"
SETTINGS_FILE_VERSION = 1

# Tunables that are not in SETTING_SPECS (they have their own tabs in the
# SETTINGS window) but must survive a restart just the same. Each entry is
# key -> tuple of permitted values, or None for "any value of this type".
EXTRA_PERSISTED = {
    "CROPPER_MODE": ("onnx", "classical"),
    "COMPARE_MODE": ("ssim", "convnext"),
    "PAIRNET_THRESHOLD": None,
    "PAIRNET_REMOTE_URL": None,       # app21; "" = run the backbone on this Pi
    "PAIRNET_WIRE": ("png", "raw"),   # app21; lossless either way
}

# If one of these environment variables is set, it was an explicit choice
# for THIS run and outranks the saved file (the file still keeps whatever
# was saved before, so unsetting the variable restores it).
_ENV_OVERRIDES = {
    "CROPPER_MODE": "LABEL_CROPPER_MODE",
    "COMPARE_MODE": "LABEL_COMPARE_MODE",
    "PAIRNET_THRESHOLD": "LABEL_PAIRNET_THRESHOLD",
    "PAIRNET_REMOTE_URL": "LABEL_PAIRNET_REMOTE_URL",
    "PAIRNET_WIRE": "LABEL_PAIRNET_WIRE",
}


def _coerce_setting(spec, value):
    """Turn a JSON value into the type/range the spec promises the pipeline.

    A hand-edited (or stale, post-upgrade) file must never be able to feed
    the pipeline a string where it expects an int, so every value is
    re-validated here exactly as if it had been typed into the window.
    Raises ValueError/TypeError on anything unusable; the caller drops that
    one key and keeps the rest.
    """
    if spec.kind == "bool":
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return bool(value)
    if spec.kind == "int":
        v = int(round(float(value)))
        v = max(int(spec.minimum), min(int(spec.maximum), v))
        # Kernel-size style settings step by 2 and are only valid odd —
        # cv2 raises on an even Gaussian/morphology kernel.
        if int(spec.step) == 2 and v % 2 == 0:
            v += 1
        return v
    if spec.kind == "float":
        return max(float(spec.minimum), min(float(spec.maximum), float(value)))
    return value


def collect_settings() -> dict:
    """Current value of every persisted tunable, read from the live globals."""
    out = {key: globals()[key] for key in SETTING_DEFAULTS if key in globals()}
    for key in EXTRA_PERSISTED:
        if key in globals():
            out[key] = globals()[key]
    return out


def save_settings(reason: str = "") -> bool:
    """Write the current tunables to settings.json. Never raises.

    Called from each SETTINGS tab's Apply button rather than at exit, so a
    power cut or a kill -9 (both ordinary on a line machine) cannot lose a
    change the operator has already seen take effect.
    """
    payload = {
        "_comment": f"Saved automatically by {Path(__file__).name} when SETTINGS > "
                    f"Apply is pressed. Delete this file to go back to the built-in "
                    f"defaults. (app20 ignores PAIRNET_REMOTE_URL as an unknown key, "
                    f"so the two can share this file.)",
        "version": SETTINGS_FILE_VERSION,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "settings": collect_settings(),
    }
    try:
        # Write-then-rename: a crash mid-write leaves the previous good
        # file in place instead of a truncated one the next launch would
        # have to discard wholesale.
        tmp = SETTINGS_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8")
        tmp.replace(SETTINGS_FILE)
        print(f"[settings] saved {len(payload['settings'])} values to {SETTINGS_FILE.name}"
              + (f" ({reason})" if reason else ""))
        return True
    except Exception as exc:                      # noqa: BLE001
        print(f"[settings] COULD NOT SAVE to {SETTINGS_FILE}: {exc}")
        return False


def load_settings() -> dict:
    """Restore saved tunables into the module globals. Never raises.

    Returns a short report {"loaded": n, "skipped": [...], "path": ...} so
    the GUI can show what happened instead of silently running on values
    the operator cannot see the provenance of.
    """
    report = {"loaded": 0, "skipped": [], "path": SETTINGS_FILE, "existed": False}
    if not SETTINGS_FILE.exists():
        return report
    report["existed"] = True
    try:
        raw = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except Exception as exc:                      # noqa: BLE001
        print(f"[settings] {SETTINGS_FILE.name} is unreadable ({exc}) — using defaults.")
        report["skipped"].append(f"whole file: {exc}")
        return report

    saved = raw.get("settings", raw) if isinstance(raw, dict) else {}
    if not isinstance(saved, dict):
        print(f"[settings] {SETTINGS_FILE.name} has no 'settings' object — using defaults.")
        return report

    specs = {spec.key: spec for spec in SETTING_SPECS}
    for key, value in saved.items():
        env_var = _ENV_OVERRIDES.get(key)
        if env_var and os.environ.get(env_var) is not None:
            report["skipped"].append(f"{key} (overridden by ${env_var})")
            continue
        try:
            if key in specs:
                globals()[key] = _coerce_setting(specs[key], value)
            elif key in EXTRA_PERSISTED:
                allowed = EXTRA_PERSISTED[key]
                if key == "PAIRNET_THRESHOLD":
                    globals()[key] = max(0.0, min(1.0, float(value)))
                elif key == "PAIRNET_REMOTE_URL":
                    # Not lower()ed like the enum keys below: this is a URL, and
                    # case can matter in a path even if it does not in a host.
                    globals()[key] = str(value).strip()
                else:
                    v = str(value).strip().lower()
                    if allowed and v not in allowed:
                        raise ValueError(f"{v!r} not one of {allowed}")
                    globals()[key] = v
            else:
                # An unknown key is almost always a setting that was
                # renamed or removed in a later version — not an error
                # worth refusing the whole file over.
                report["skipped"].append(f"{key} (unknown setting)")
                continue
            report["loaded"] += 1
        except Exception as exc:                  # noqa: BLE001
            report["skipped"].append(f"{key} ({exc})")

    print(f"[settings] restored {report['loaded']} value(s) from {SETTINGS_FILE.name}")
    for note in report["skipped"]:
        print(f"[settings]   skipped {note}")
    return report


SETTINGS_LOAD_REPORT = load_settings()


# ============================================================
# LOAD ONNX MODEL
# ============================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"\nONNX model not found!\n\nExpected:\n{MODEL_PATH}\n")

print("=" * 60)
print("LOADING ONNX MODEL:", MODEL_PATH)
# Explicit SessionOptions, the same ones pairnet_onnx.py already sets for
# its own graphs. This session was created with bare defaults, which is
# fine on a desktop but leaves two things unstated on a 4-core Pi: how many
# threads a single operator may use, and whether the full graph-level
# optimisation pass runs. Pinning them makes the detector's cost
# reproducible instead of dependent on what onnxruntime infers about the
# machine at import time.
_det_so = ort.SessionOptions()
_det_so.intra_op_num_threads = DETECTOR_NUM_THREADS
_det_so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
session = ort.InferenceSession(str(MODEL_PATH), _det_so, providers=["CPUExecutionProvider"])
INPUT_NAME = session.get_inputs()[0].name
print("ONNX Runtime:", ort.__version__, "| providers:", session.get_providers())
print("Input:", INPUT_NAME, session.get_inputs()[0].shape)
for _o in session.get_outputs():
    print("Output:", _o.name, _o.shape)
print("=" * 60)


# ============================================================
# YOLO PRE / POST PROCESSING
# ============================================================

def letterbox(image, new_shape=(640, 640), color=(114, 114, 114)):
    """Resize keeping aspect ratio, pad to the model's square input."""
    h, w = image.shape[:2]
    new_h, new_w = new_shape
    r = min(new_w / w, new_h / h)
    resized_w = int(round(w * r))
    resized_h = int(round(h * r))
    resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
    dw = (new_w - resized_w) / 2
    dh = (new_h - resized_h) / 2
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right,
                                cv2.BORDER_CONSTANT, value=color)
    return padded, r, dw, dh


@timed("det_preprocess")
def preprocess(image_bgr):
    """Frame -> NCHW float tensor, doing the per-pixel work at 640x640.

    The colour conversion used to run on the full frame BEFORE the resize.
    At the camera's 2028x1520 that is 3.1M pixels converted and then thrown
    away by a resize down to 640x480 — 10x the pixels the model will ever
    see. Letterboxing first and converting after is identical arithmetic on
    a tenth of the data.
    """
    image_resized, ratio, dw, dh = letterbox(image_bgr, (IMG_SIZE, IMG_SIZE))
    image_rgb = cv2.cvtColor(image_resized, cv2.COLOR_BGR2RGB)
    # Scale straight into float32 in one pass instead of astype() then a
    # separate divide, which materialises the 640x640x3 array twice.
    chw = image_rgb.transpose(2, 0, 1)
    tensor = np.empty((1, 3, IMG_SIZE, IMG_SIZE), np.float32)
    np.multiply(chw, np.float32(1.0 / 255.0), out=tensor[0], casting="unsafe")
    return tensor, ratio, dw, dh


def nms(boxes, scores, iou_threshold):
    if len(boxes) == 0:
        return []
    boxes = np.array(boxes)
    scores = np.array(scores)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while len(order) > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        width = np.maximum(0, xx2 - xx1 + 1)
        height = np.maximum(0, yy2 - yy1 + 1)
        intersection = width * height
        union = areas[i] + areas[order[1:]] - intersection
        iou = intersection / union
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    return keep


@timed("det_postprocess")
def postprocess(outputs, original_image, ratio, dw, dh):
    """Decode the YOLO head, un-letterbox, NMS.

    Vectorised. The previous version ran a Python `for` over all 8400
    anchors — argmax, compare, four divides and eight clamps each — to
    throw away ~8395 of them. Everything up to the confidence filter is
    now a handful of whole-array numpy ops, and only the survivors (a
    couple of dozen) are turned into Python values. Identical output: the
    same anchors pass the same threshold and reach the same NMS.
    """
    predictions = np.squeeze(outputs[0])
    if predictions.ndim != 2:
        raise RuntimeError(f"Unexpected ONNX output shape: {predictions.shape}")
    if predictions.shape[0] < predictions.shape[1]:
        predictions = predictions.T

    if predictions.shape[1] <= 4:            # boxes but no class scores
        return []

    class_scores = predictions[:, 4:]
    class_ids = class_scores.argmax(axis=1)
    confidences = class_scores[np.arange(class_scores.shape[0]), class_ids]
    keep = confidences >= CONF_THRESHOLD
    if not keep.any():
        return []

    kept = predictions[keep]
    class_ids = class_ids[keep]
    confidences = confidences[keep].astype(np.float64)

    cx, cy, bw, bh = kept[:, 0], kept[:, 1], kept[:, 2], kept[:, 3]
    half_w, half_h = bw / 2.0, bh / 2.0
    original_h, original_w = original_image.shape[:2]

    # xywh -> xyxy, remove the letterbox padding, clamp into the frame
    xy = np.empty((kept.shape[0], 4), np.float64)
    xy[:, 0] = np.clip((cx - half_w - dw) / ratio, 0, original_w - 1)
    xy[:, 1] = np.clip((cy - half_h - dh) / ratio, 0, original_h - 1)
    xy[:, 2] = np.clip((cx + half_w - dw) / ratio, 0, original_w - 1)
    xy[:, 3] = np.clip((cy + half_h - dh) / ratio, 0, original_h - 1)

    boxes = xy.tolist()
    scores = confidences.tolist()
    class_ids = class_ids.tolist()

    detections = []
    for index in nms(boxes, scores, IOU_THRESHOLD):
        detections.append({
            "box": boxes[index],
            "confidence": scores[index],
            "class_id": int(class_ids[index]),
            "class_name": CLASS_NAMES.get(int(class_ids[index]), str(class_ids[index])),
        })
    return detections


@timed("detect_onnx")
def detect_onnx(image_bgr):
    tensor, ratio, dw, dh = preprocess(image_bgr)
    outputs = session.run(None, {INPUT_NAME: tensor})
    return postprocess(outputs, image_bgr, ratio, dw, dh)


@timed("detect_classical")
def detect_classical(image_bgr):
    """Adapts detect_labels.py's cv2-only rotated-rect detector to this
    app's in-memory-frame / detection-dict interface, reusing its actual
    feature/scoring functions (cloth_mask, sources, blobs) via import rather
    than a copy — detect_labels.py's own algorithm improves this too,
    automatically, if it's ever changed. Only the outer loop differs from
    detect_labels.detect(): that one reads a file path with cv2.imread();
    this one takes the frame that's already in memory.

    detect_labels.py locates each label as a MINIMUM-AREA ROTATED rectangle
    (it does not need axis-aligned boxes at all), but every consumer in this
    app (crop_of, draw_verdict_box) expects an axis-aligned [x1,y1,x2,y2]
    box, same as the ONNX detector returns — and Gate 1/Gate 2 already treat
    a rotated label sitting inside a bigger axis-aligned crop as the normal
    case (that happens with the ONNX detector too, any time a label sits at
    an angle in frame). So the rotated rect's own axis-aligned bounding box
    is used here, keeping both cropper modes plugging into the exact same
    downstream code.

    detect_labels.py has no per-box confidence score (it picks one whole-
    frame feature map and keeps every rectangle it found there), so
    confidence is reported as a fixed 1.0 — informational only; nothing
    downstream thresholds on it for this cropper mode.
    """
    img = image_bgr
    sc = 900.0 / max(img.shape[:2])
    small = cv2.resize(img, None, fx=sc, fy=sc)
    area = small.shape[0] * small.shape[1]
    close_px = max(9, int(0.022 * max(small.shape[:2])) | 1)

    cloth = detect_labels.cloth_mask(small)
    scored = []
    for name, feat in detect_labels.sources(small).items():
        found, _mask = detect_labels.blobs(feat, area, close_px, cloth)
        if not found:
            continue
        cover = sum(rect[1][0] * rect[1][1] for rect, _score in found) / area
        rect_score = float(np.mean([score for _rect, score in found]))
        prior = 0.85 if name.startswith("texture") else 1.0
        scored.append((cover * rect_score * prior, name, found))

    if not scored:
        return []
    scored.sort(reverse=True, key=lambda t: t[0])
    best = scored[0][2]

    detections = []
    for (cx, cy), (rw, rh), angle in [rect for rect, _score in best]:
        rect_full = ((cx / sc, cy / sc), (rw / sc, rh / sc), angle)
        box_points = cv2.boxPoints(rect_full)
        x1, y1 = float(box_points[:, 0].min()), float(box_points[:, 1].min())
        x2, y2 = float(box_points[:, 0].max()), float(box_points[:, 1].max())
        detections.append({
            "box": [x1, y1, x2, y2],
            "confidence": 1.0,
            "class_id": 0,
            "class_name": "label",
        })
    return detections


def detect(image_bgr):
    """Dispatches to whichever cropper CROPPER_MODE currently names — see
    the SETTINGS window's Cropper tab. Both branches return the same
    detection-dict shape, so every caller (golden/sample/classify workers)
    is unaffected by which one is active."""
    if CROPPER_MODE == "classical":
        return detect_classical(image_bgr)
    return detect_onnx(image_bgr)


def crop_of(image_bgr, box):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    h, w = image_bgr.shape[:2]
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(x1 + 1, min(x2, w))
    y2 = max(y1 + 1, min(y2, h))
    return image_bgr[y1:y2, x1:x2].copy()


# ============================================================
# PIPELINE GLUE
# ============================================================

@timed("normalize_crop")
def normalize(img_bgr, max_dim=MAX_DIM):
    """Same resize rule as load(), for in-memory crops."""
    h, w = img_bgr.shape[:2]
    scale = max_dim / max(h, w)
    if scale < 1:
        img_bgr = cv2.resize(img_bgr, (int(w * scale), int(h * scale)))
    return img_bgr


def clear_dir(folder):
    for p in folder.iterdir():
        try:
            if p.is_file() or p.is_symlink():
                p.unlink()
            elif p.is_dir():
                shutil.rmtree(p)
        except Exception as exc:
            print("Could not remove", p, exc)


def measure_golden_aspect(golden_bgr, target_size):
    """The golden's own label aspect, measured with the SAME contour code
    Gate 1 applies to every candidate.

    Needed because estimate_target_size() reports the golden crop's IMAGE
    dimensions, which carry whatever background margin the detector's box
    left around a rotated label. Checking a candidate's label aspect against
    that image ratio compares two different measurements and rejects ordinary
    captures at Gate 1. Returns None if the golden's own contour cannot be
    found, in which case the aspect check falls back to the image ratio.
    """
    try:
        probe_kwargs = dict(current_gate1_kwargs())
        probe_kwargs["aspect_check_enabled"] = False     # no self-reference
        probe = StructuralGate(target_size, **probe_kwargs)
        return probe.inspect(golden_bgr).aspect
    except Exception:
        return None


def build_inspector(golden_bgr):
    target_size = estimate_target_size(golden_bgr)
    gate1_kwargs = current_gate1_kwargs()
    gate1_kwargs["target_aspect"] = measure_golden_aspect(golden_bgr, target_size)
    inspector = LabelInspector(
        target_size_px=target_size,
        gate1_kwargs=gate1_kwargs,
        gate2_kwargs=current_gate2_kwargs(),
    )
    return inspector, target_size


def calibrate_thresholds(inspector, golden_bgr, golden_path, tag, progress=None):
    """Per-golden adaptive Gate-2 thresholds.

    With a single golden there is no leave-one-out data to probe a noise floor
    from, so the floor is estimated from synthetic photographic-noise variants
    of that one golden (rotation / brightness / blur+noise / perspective /
    color shift). These synthetics live in memory only and are NEVER used as
    references for real comparisons — they exist purely to measure how much
    this label's own severity_frac / diff_severity_frac wobbles under normal
    capture noise, so the reject threshold can be tightened toward it.
    """
    synthetic_imgs = synthesize_probe_goldens([Path(golden_path)], SYNTHETIC_PROBE_COUNT, tag)
    severity_baseline, diff_baseline = [], []

    for i, synth in enumerate(synthetic_imgs, start=1):
        if progress is not None:
            progress(i, len(synthetic_imgs))
        probe_report, _ = best_match_report(inspector, [golden_bgr], synth, early_exit=False)
        g2 = probe_report.gate2
        # A pair that fell back to geometric alignment describes a registration
        # FAILURE, not this label's noise — including it would inflate the very
        # threshold real defects have to clear.
        if g2 is None or g2.homography is None:
            continue
        if g2.severity_frac is not None:
            severity_baseline.append(g2.severity_frac)
        if g2.diff_severity_frac is not None:
            diff_baseline.append(g2.diff_severity_frac)

    global_sev = inspector.gate2.severity_frac_reject_threshold
    global_diff = inspector.gate2.diff_severity_frac_reject_threshold
    adaptive_sev = _adaptive_threshold(severity_baseline, global_sev)
    adaptive_diff = _adaptive_threshold(diff_baseline, global_diff)
    inspector.gate2.severity_frac_reject_threshold = adaptive_sev
    inspector.gate2.diff_severity_frac_reject_threshold = adaptive_diff

    print(
        f"adaptive thresholds ({len(severity_baseline)}/{len(synthetic_imgs)} usable probes): "
        f"severity_frac {global_sev:.4f} -> {adaptive_sev:.4f}; "
        f"diff_severity_frac {global_diff:.4f} -> {adaptive_diff:.4f}"
    )
    return {
        "n_probes": len(synthetic_imgs),
        "n_usable": len(severity_baseline),
        "global_severity": global_sev,
        "adaptive_severity": adaptive_sev,
        "global_diff": global_diff,
        "adaptive_diff": adaptive_diff,
    }


def draw_verdict_box(image_bgr, box, accepted, text):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    color = (0, 200, 0) if accepted else (0, 0, 255)
    cv2.rectangle(image_bgr, (x1, y1), (x2, y2), color, 3)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thick = 0.7, 2
    (tw, th), base = cv2.getTextSize(text, font, scale, thick)
    ty1 = max(0, y1 - th - base - 8)
    cv2.rectangle(image_bgr, (x1, ty1), (x1 + tw + 8, y1), color, -1)
    cv2.putText(image_bgr, text, (x1 + 4, y1 - 6), font, scale, (255, 255, 255),
                thick, cv2.LINE_AA)


# ============================================================
# FAULT CLASSIFIER  (ResNet50 — resnet50-train.ipynb / best_model.pth)
# ============================================================

class ResizePad:
    """resnet50-train.ipynb's ResizePad, verbatim.

    Aspect-preserving resize onto a fixed (height, width) black canvas. The
    classifier only ever saw labels framed this way, so inference has to use
    the same geometry — a plain resize would squash the aspect ratio the model
    learned on.
    """

    def __init__(self, size, fill=0):
        self.target_h, self.target_w = size
        self.fill = fill

    def __call__(self, img):
        w, h = img.size                       # PIL: (width, height)
        scale = min(self.target_w / w, self.target_h / h)
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        img = img.resize((new_w, new_h), _PIL_BILINEAR)
        canvas = Image.new(img.mode, (self.target_w, self.target_h), color=self.fill)
        canvas.paste(img, ((self.target_w - new_w) // 2, (self.target_h - new_h) // 2))
        return canvas


# Pillow >= 9.1 moved the filters onto Image.Resampling.
_PIL_BILINEAR = getattr(getattr(Image, "Resampling", Image), "BILINEAR")
_CLASSIFIER_RESIZE_PAD = ResizePad(CLASSIFIER_INPUT_SIZE)


def classifier_preprocess(crop_bgr):
    """The notebook's val_transform, on an OpenCV BGR crop.

        Grayscale(num_output_channels=3) -> ResizePad(256, 640)
        -> ToTensor() -> Normalize(ImageNet mean/std)

    Returns a contiguous float32 array shaped (1, 3, H, W), ready for ONNX Runtime.
    Done with PIL/NumPy so no torchvision dependency is needed at runtime.
    """
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    # .convert("L").convert("RGB") == transforms.Grayscale(num_output_channels=3):
    # one luma channel (ITU-R 601-2) replicated across three.
    pil = Image.fromarray(rgb).convert("L").convert("RGB")
    pil = _CLASSIFIER_RESIZE_PAD(pil)
    arr = np.asarray(pil, dtype=np.float32) / 255.0                 # ToTensor
    arr = (arr - np.asarray(CLASSIFIER_MEAN, np.float32)) / np.asarray(CLASSIFIER_STD, np.float32)
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None])       # HWC -> 1CHW


class FaultClassifier:
    """ONNX Runtime ResNet50 defect classifier.

    The model must be exported once from the training checkpoint
    (best_model.zip -> best_model.onnx). Runtime inference on the Raspberry Pi
    uses ONNX Runtime only: no torch or torchvision is imported here.

    The preprocessing intentionally matches the training notebook:
        grayscale -> aspect-preserving ResizePad(256, 640)
        -> float32 / 255 -> ImageNet normalization -> NCHW
    """

    def __init__(self, path=CLASSIFIER_PATH, classes=None):
        self.path = Path(path)
        self.classes = list(classes) if classes else list(CLASSIFIER_CLASSES)
        self.session = None
        self.info = {}

    def load(self, status=None):
        """Create the ONNX Runtime session and validate the model metadata."""
        if self.session is not None:
            return self.info

        def say(message):
            print(message)
            if status is not None:
                status(message)

        if not self.path.exists():
            raise FileNotFoundError(
                f"ONNX classifier not found: {self.path}\n\n"
                f"Convert your best_model.zip to best_model.onnx first, then "
                f"place best_model.onnx next to app11.py."
            )

        say(f"Loading ONNX classifier: {self.path}")
        session_options = ort.SessionOptions()
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            str(self.path),
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )

        if not self.session.get_inputs():
            raise RuntimeError("The ONNX classifier has no input tensor.")
        if not self.session.get_outputs():
            raise RuntimeError("The ONNX classifier has no output tensor.")

        input_meta = self.session.get_inputs()[0]
        output_meta = self.session.get_outputs()[0]
        input_shape = list(input_meta.shape)

        # Expected exported tensor: [batch, 3, 256, 640].
        # Batch may be dynamic.
        if len(input_shape) != 4:
            raise RuntimeError(
                f"Unexpected classifier input rank {len(input_shape)}; expected 4-D NCHW."
            )

        channel_dim = input_shape[1]
        if isinstance(channel_dim, int) and channel_dim != 3:
            raise RuntimeError(
                f"Unexpected classifier channel count: {channel_dim}; expected 3."
            )

        height_dim = input_shape[2]
        width_dim = input_shape[3]
        if isinstance(height_dim, int) and height_dim != CLASSIFIER_INPUT_SIZE[0]:
            raise RuntimeError(
                f"Unexpected classifier height: {height_dim}; "
                f"expected {CLASSIFIER_INPUT_SIZE[0]}."
            )
        if isinstance(width_dim, int) and width_dim != CLASSIFIER_INPUT_SIZE[1]:
            raise RuntimeError(
                f"Unexpected classifier width: {width_dim}; "
                f"expected {CLASSIFIER_INPUT_SIZE[1]}."
            )

        metadata = self.session.get_modelmeta().custom_metadata_map or {}

        # Prefer metadata written by the conversion script, but keep the
        # hard-coded ImageFolder order as a safe fallback.
        metadata_classes = metadata.get("classes")
        if metadata_classes:
            parsed_classes = [c.strip() for c in metadata_classes.split("|") if c.strip()]
            if parsed_classes:
                self.classes = parsed_classes

        num_outputs = output_meta.shape[-1] if len(output_meta.shape) >= 2 else None
        if isinstance(num_outputs, int) and num_outputs != len(self.classes):
            raise RuntimeError(
                f"Classifier output has {num_outputs} classes, but "
                f"{len(self.classes)} class names are configured."
            )

        self.info = {
            "source": str(self.path),
            "epoch": metadata.get("epoch"),
            "best_acc": metadata.get("best_acc"),
            "classes": list(self.classes),
            "input_size": CLASSIFIER_INPUT_SIZE,
            "input_name": input_meta.name,
            "output_name": output_meta.name,
            "provider": "CPUExecutionProvider",
        }
        say(
            f"Classifier ready — {len(self.classes)} classes, "
            f"ONNX Runtime {ort.__version__}"
        )
        return self.info

    @timed("fault_classifier")
    def classify(self, crop_bgr, top_k=3):
        """Classify one label crop using ONNX Runtime.

        Returns [(class_name, probability), ...] sorted most-likely first.
        """
        if self.session is None:
            self.load()

        input_name = self.info["input_name"]
        output_name = self.info["output_name"]

        tensor = classifier_preprocess(crop_bgr).astype(np.float32, copy=False)
        outputs = self.session.run([output_name], {input_name: tensor})
        values = np.asarray(outputs[0], dtype=np.float32)

        if values.ndim != 2 or values.shape[0] != 1:
            raise RuntimeError(
                f"Unexpected classifier output shape: {values.shape}; expected [1, N]."
            )

        values = values[0]

        # The conversion script exports probabilities, but accept logits too:
        # this makes the app tolerant of a manually exported ResNet50 whose
        # final graph does not include Softmax.
        if (
            np.all(values >= 0.0)
            and np.all(values <= 1.0)
            and abs(float(values.sum()) - 1.0) < 1e-3
        ):
            probabilities = values
        else:
            shifted = values - np.max(values)
            exp_values = np.exp(shifted)
            probabilities = exp_values / np.sum(exp_values)

        order = np.argsort(probabilities)[::-1]
        ranked = [
            (self.classes[int(i)], float(probabilities[int(i)]))
            for i in order
        ]
        return ranked[:top_k] if top_k else ranked


# ============================================================
# CAMERA
# ============================================================

class Camera:
    """Picamera2 when available, otherwise a plain OpenCV capture."""

    def __init__(self):
        self.backend = None
        self.picam2 = None
        self.cap = None
        try:
            from picamera2 import Picamera2
            self.picam2 = Picamera2()
            # `sensor=` pins the sensor mode explicitly instead of letting
            # libcamera infer one from the output size — without it the
            # picked mode can be a cropped region of the array (see the
            # CAMERA_WIDTH/CAMERA_HEIGHT note). Pinning the full-FoV mode
            # guarantees the whole scene reaches the ISP.
            try:
                config = self.picam2.create_preview_configuration(
                    main={"size": (CAMERA_WIDTH, CAMERA_HEIGHT), "format": "RGB888"},
                    sensor={"output_size": (CAMERA_WIDTH, CAMERA_HEIGHT)},
                )
            except TypeError:
                # Older picamera2 without the `sensor=` argument.
                config = self.picam2.create_preview_configuration(
                    main={"size": (CAMERA_WIDTH, CAMERA_HEIGHT), "format": "RGB888"}
                )
            self.picam2.configure(config)
            self.picam2.start()
            # Second place a crop can creep in: ScalerCrop is the ISP's
            # digital crop inside the sensor mode. Force it to the maximum
            # so the preview is the full frame and not a zoomed centre.
            try:
                full = self.picam2.camera_properties.get("ScalerCropMaximum")
                if full and full[2] > 0 and full[3] > 0:
                    self.picam2.set_controls({"ScalerCrop": full})
            except Exception as crop_exc:
                print(f"Could not reset ScalerCrop to full frame ({crop_exc})")
            time.sleep(2)
            self.backend = "picamera2"
        except Exception as exc:
            print(f"Picamera2 unavailable ({exc}) — falling back to cv2.VideoCapture(0)")
            self.cap = cv2.VideoCapture(0)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
            if not self.cap.isOpened():
                raise RuntimeError("No camera available (picamera2 and /dev/video0 both failed).")
            self.backend = "opencv"
        print("Camera backend:", self.backend)

    def read_bgr(self):
        if self.backend == "picamera2":
            frame = self.picam2.capture_array()          # RGB888
            return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        ok, frame = self.cap.read()
        return frame if ok else None

    def stop(self):
        try:
            if self.picam2 is not None:
                self.picam2.stop()
            if self.cap is not None:
                self.cap.release()
        except Exception:
            pass


# ============================================================
# GUI APPLICATION
# ============================================================

class InspectionApp:

    def __init__(self, root):
        self.root = root
        self.camera = Camera()

        self.running = True
        self.busy = False
        self.result_mode = False

        self.latest_frame = None          # BGR
        self.preview_photo = None
        self.thumb_photo = None

        self.golden_img = None            # normalized BGR crop used as reference
        self.golden_path = None
        self.inspector = None
        self.target_size = None
        self.threshold_info = None

        # ConvNeXt PairNet backend (optional) + cached golden encoding. The golden is
        # encoded ONCE (backbone pass) and reused for every candidate, so inspections
        # only run the backbone on the candidate.
        self.pairnet = None
        self.pairnet_golden = None        # cached (tokens, pooled) for self.golden_img
        self.pairnet_is_remote = False
        self.pairnet_note = ""            # one line for SETTINGS > Compare
        self._pairnet_degraded = ""       # set when a run falls back mid-inspection
        self._init_pairnet()

        self.debug_jobs = []              # deferred visualize() calls from the last capture
        self.debug_index = 0
        self.debug_rendering = False      # a render thread is in flight
        self.debug_win = None
        self.debug_image_label = None
        self.debug_counter_label = None
        self.debug_photo = None

        # -- CLASSIFY FAULTS mode --
        self.mode = START_MODE                # "detect" | "classify"
        self.classifier = FaultClassifier()
        self.classifier_ready = False
        self.classify_thumb_photo = None

        # -- SETTINGS window --
        self.settings_win = None
        self.settings_vars = {}           # key -> (tk.Variable, SettingSpec)
        self.cropper_var = None           # tk.StringVar, built lazily with the window
        self.preview_source_bgr = None    # snapshot the Image Preview tab transforms
        self.preview_before_photo = None
        self.preview_after_photo = None
        self.preview_blur_var = None      # tk.IntVar, built lazily with the Image Preview tab

        self._build_ui()
        self._restore_previous_golden()
        if self.mode == "classify":
            self._start_classifier_load()
        self._preview_loop()

    # ---------------- UI ----------------

    def _build_ui(self):
        r = self.root
        r.title("Label Inspection — Golden vs Sample")
        r.configure(bg=BG)

        # Sized from the ACTUAL screen, not a fixed guess: a 1280x800
        # window was too short once the header/button rows became two rows
        # each (to fix SETTINGS being squeezed invisible — see the header
        # comment below) — the two-row button area alone pushed total
        # content height to ~870-900px against an 800px-tall window, so the
        # bottom row (SETTINGS/QUIT) was clipped below the visible window
        # even though every button now fits horizontally. Target a roomier
        # 1440x980, but never request more than the real screen has (minus
        # a margin for window-manager decorations/taskbars) — if the actual
        # screen is smaller, this shrinks to fit it instead of guessing
        # wrong in the other direction.
        screen_w, screen_h = r.winfo_screenwidth(), r.winfo_screenheight()
        window_w = max(1000, min(1440, screen_w - 40))
        window_h = max(700, min(980, screen_h - 60))
        pos_x = max(0, (screen_w - window_w) // 2)
        pos_y = max(0, (screen_h - window_h) // 2)
        r.geometry(f"{window_w}x{window_h}+{pos_x}+{pos_y}")
        r.minsize(1000, 700)
        r.protocol("WM_DELETE_WINDOW", self.close)

        # Two stacked rows, not one — title+subtitle+both mode buttons on a
        # single row requested ~1276-1520px against this window's fixed
        # 1280px width (measured while chasing why SETTINGS was invisible:
        # squeezed to ~1px and pushed past the right edge). A titles-only
        # row and a subtitle+mode-buttons row each have huge margin on
        # their own, so this doesn't depend on getting font/width numbers
        # exactly right for one specific device's font metrics.
        header = tk.Frame(r, bg=BG)
        header.pack(fill=tk.X, padx=18, pady=(14, 6))

        title_row = tk.Frame(header, bg=BG)
        title_row.pack(fill=tk.X)
        tk.Label(title_row, text="Label Inspection System", font=("DejaVu Sans", 22, "bold"),
                 fg=FG, bg=BG).pack(side=tk.LEFT)

        subtitle_row = tk.Frame(header, bg=BG)
        subtitle_row.pack(fill=tk.X, pady=(4, 0))
        self.subtitle_label = tk.Label(subtitle_row, text=MODE_SUBTITLE[self.mode],
                                       font=("DejaVu Sans", 11), fg=MUTED, bg=BG)
        self.subtitle_label.pack(side=tk.LEFT)

        # -- mode selector: which pipeline the capture buttons drive --
        mode_box = tk.Frame(subtitle_row, bg=BG)
        mode_box.pack(side=tk.RIGHT)
        self.mode_buttons = {}
        for key, text in (("detect", "DETECT FAULTS"), ("classify", "CLASSIFY FAULTS")):
            button = tk.Button(mode_box, text=text, font=("DejaVu Sans", 11, "bold"),
                               width=15, height=1, fg="white", relief=tk.FLAT,
                               activeforeground="white",
                               command=lambda k=key: self.on_set_mode(k))
            button.pack(side=tk.LEFT, padx=(8, 0))
            self.mode_buttons[key] = button

        body = tk.Frame(r, bg=BG)
        body.pack(fill=tk.BOTH, expand=True, padx=18, pady=6)

        # -- left: live preview / result --
        left = tk.Frame(body, bg=PANEL, highlightthickness=1, highlightbackground="#33383f")
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.view_title = tk.Label(left, text="LIVE CAMERA", font=("DejaVu Sans", 12, "bold"),
                                   fg=MUTED, bg=PANEL, anchor="w")
        self.view_title.pack(fill=tk.X, padx=12, pady=(10, 6))

        holder = tk.Frame(left, bg="black", width=PREVIEW_WIDTH, height=PREVIEW_HEIGHT)
        holder.pack(padx=12, pady=(0, 12))
        holder.pack_propagate(False)
        self.preview_label = tk.Label(holder, bg="black")
        self.preview_label.pack(fill=tk.BOTH, expand=True)

        # -- right: golden thumbnail + result detail --
        right = tk.Frame(body, bg=BG, width=340)
        right.pack(side=tk.LEFT, fill=tk.BOTH, padx=(14, 0))
        right.pack_propagate(False)

        # gbox (golden) and cbox (classifier) occupy the same slot above the
        # RESULT panel; _apply_mode_ui packs whichever the current mode needs.
        gbox = tk.Frame(right, bg=PANEL, highlightthickness=1, highlightbackground="#33383f")
        self.gbox = gbox
        tk.Label(gbox, text="GOLDEN REFERENCE", font=("DejaVu Sans", 12, "bold"),
                 fg=MUTED, bg=PANEL, anchor="w").pack(fill=tk.X, padx=12, pady=(10, 6))
        # Fixed-size holder (pack_propagate(False)), same pattern as the live
        # preview above — NOT width=/height= directly on the Label. Tk labels
        # interpret width/height in TEXT CHARACTER units while showing text,
        # but silently reinterpret the *same* numbers as PIXELS once an
        # image is configured on them — so a label sized "width=36,
        # height=9" for its placeholder text would render any golden
        # thumbnail into a near-invisible 36x9 PIXEL box. That was why the
        # golden reference never visibly appeared after capture.
        thumb_holder = tk.Frame(gbox, bg="black", width=THUMB_WIDTH, height=THUMB_HEIGHT)
        thumb_holder.pack(padx=12, pady=(0, 8))
        thumb_holder.pack_propagate(False)
        self.thumb_label = tk.Label(thumb_holder, text="no golden captured", bg="black", fg=MUTED)
        self.thumb_label.pack(fill=tk.BOTH, expand=True)
        self.golden_info = tk.Label(gbox, text="—", font=("DejaVu Sans", 9), fg=MUTED,
                                    bg=PANEL, justify=tk.LEFT, anchor="w", wraplength=300)
        self.golden_info.pack(fill=tk.X, padx=12, pady=(0, 10))

        cbox = tk.Frame(right, bg=PANEL, highlightthickness=1, highlightbackground="#33383f")
        self.cbox = cbox
        tk.Label(cbox, text="FAULT CLASSIFIER", font=("DejaVu Sans", 12, "bold"),
                 fg=MUTED, bg=PANEL, anchor="w").pack(fill=tk.X, padx=12, pady=(10, 6))
        classify_thumb_holder = tk.Frame(cbox, bg="black", width=THUMB_WIDTH, height=THUMB_HEIGHT)
        classify_thumb_holder.pack(padx=12, pady=(0, 8))
        classify_thumb_holder.pack_propagate(False)
        self.classify_thumb_label = tk.Label(classify_thumb_holder, text="no label classified yet",
                                             bg="black", fg=MUTED)
        self.classify_thumb_label.pack(fill=tk.BOTH, expand=True)
        self.classifier_info = tk.Label(cbox, text="model not loaded yet",
                                        font=("DejaVu Sans", 9), fg=MUTED, bg=PANEL,
                                        justify=tk.LEFT, anchor="w", wraplength=300)
        self.classifier_info.pack(fill=tk.X, padx=12, pady=(0, 10))

        rbox = tk.Frame(right, bg=PANEL, highlightthickness=1, highlightbackground="#33383f")
        self.rbox = rbox
        rbox.pack(fill=tk.BOTH, expand=True, pady=(12, 0))
        tk.Label(rbox, text="RESULT", font=("DejaVu Sans", 12, "bold"),
                 fg=MUTED, bg=PANEL, anchor="w").pack(fill=tk.X, padx=12, pady=(10, 6))
        self.verdict_label = tk.Label(rbox, text="—", font=("DejaVu Sans", 18, "bold"),
                                      fg=FG, bg=PANEL, anchor="w")
        self.verdict_label.pack(fill=tk.X, padx=12)
        self.result_text = tk.Label(rbox, text="", font=("DejaVu Sans Mono", 9), fg=MUTED,
                                    bg=PANEL, justify=tk.LEFT, anchor="nw", wraplength=300)
        self.result_text.pack(fill=tk.BOTH, expand=True, padx=12, pady=(8, 12))

        # -- status + progress + buttons --
        self.status_label = tk.Label(r, text="Camera ready", font=("DejaVu Sans", 13),
                                     fg=FG, bg=BG)
        self.status_label.pack(pady=(10, 4))

        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Inspection.Horizontal.TProgressbar", troughcolor=PANEL,
                        background=BLUE, bordercolor=BG, lightcolor=BLUE, darkcolor=BLUE)
        self.progress_var = tk.DoubleVar(value=0.0)
        self.progress_bar = ttk.Progressbar(
            r, orient=tk.HORIZONTAL, mode="determinate", length=460, maximum=100.0,
            variable=self.progress_var, style="Inspection.Horizontal.TProgressbar",
        )
        self.progress_bar.pack(pady=(0, 4))

        buttons = tk.Frame(r, bg=BG)
        buttons.pack(pady=(0, 16))

        def mk(text, color, active, cmd):
            return tk.Button(buttons, text=text, font=("DejaVu Sans", 14, "bold"),
                             width=17, height=2, bg=color, fg="white",
                             activebackground=active, activeforeground="white",
                             relief=tk.FLAT, command=cmd)

        self.golden_button = mk("CAPTURE GOLDEN", GOLD, "#8f6a09", self.on_capture_golden)
        self.sample_button = mk("CAPTURE SAMPLE", GREEN, "#008844", self.on_capture_sample)
        self.classify_button = mk("CLASSIFY", GREEN, "#008844", self.on_classify)
        self.continue_button = mk("CONTINUE", BLUE, "#005fa3", self.on_continue)
        self.debug_button = mk("DEBUG PLOTS", "#6a3fb8", "#502f8c", self.on_view_debug)
        # Deliberately NOT in the header next to the mode buttons: the
        # header row (title + subtitle + both mode buttons) already
        # requests ~1520px against a fixed 1280px-wide window, so anything
        # added there gets squeezed to ~1px and pushed off past the right
        # edge of the visible window — that's why SETTINGS was invisible.
        # This row has real headroom (measured), so it lives here instead.
        self.settings_button = mk("SETTINGS", "#6a3fb8", "#502f8c", self.on_open_settings)
        self.quit_button = mk("QUIT", GREY, "#3c4147", self.close)

        self.continue_button.config(state=tk.DISABLED)
        self.sample_button.config(state=tk.DISABLED)
        self.debug_button.config(state=tk.DISABLED)
        self.classify_button.config(state=tk.DISABLED)

        self._apply_mode_ui()

    # ---------------- mode ----------------

    def _apply_mode_ui(self):
        """Show the panel + buttons that belong to the current mode.

        The live preview, the RESULT panel and the detector are shared; only
        the reference panel (golden thumbnail vs classifier card) and the
        button row swap, so the two pipelines never contend for a widget.
        """
        detect_mode = self.mode == "detect"

        for key, button in self.mode_buttons.items():
            selected = key == self.mode
            button.config(bg=BLUE if selected else GREY,
                          activebackground="#005fa3" if selected else "#3c4147")
        self.subtitle_label.config(text=MODE_SUBTITLE[self.mode])

        self.gbox.pack_forget()
        self.cbox.pack_forget()
        (self.gbox if detect_mode else self.cbox).pack(fill=tk.X, before=self.rbox)

        for button in (self.golden_button, self.sample_button, self.classify_button,
                       self.continue_button, self.debug_button, self.settings_button,
                       self.quit_button):
            button.grid_remove()
        # Two grid rows, not one: 6 buttons at this width/font on one row
        # requested ~1590px against a fixed 1280px window (measured) — the
        # same off-screen problem SETTINGS had in the header, just moved
        # here. Splitting the primary actions from SETTINGS/QUIT keeps each
        # row comfortably under the window width regardless of exactly how
        # wide any one button's text makes it.
        primary_row = ([self.golden_button, self.sample_button, self.continue_button,
                        self.debug_button] if detect_mode else
                       [self.classify_button, self.continue_button])
        for column, button in enumerate(primary_row):
            button.grid(row=0, column=column, padx=8, pady=(0, 10))
        for column, button in enumerate([self.settings_button, self.quit_button]):
            button.grid(row=1, column=column, padx=8)

    def on_set_mode(self, mode):
        if self.busy or mode == self.mode:
            return
        self.mode = mode
        self.result_mode = False
        self.view_title.config(text="LIVE CAMERA")
        self.verdict_label.config(text="—", fg=FG)
        self.result_text.config(text="")
        self._apply_mode_ui()

        if mode == "classify" and not self.classifier_ready:
            self._start_classifier_load()
        elif mode == "classify":
            self._set_busy(False, "Classifier ready — press CLASSIFY")
        elif self.golden_img is None:
            self._set_busy(False, "Camera ready — capture a golden reference first")
        else:
            self._set_busy(False, "Camera ready — same golden still loaded")

    # ---------------- preview ----------------

    def _show_image(self, widget, img_bgr, width, height=None):
        if height is None:
            h, w = img_bgr.shape[:2]
            height = max(1, int(width * h / w))
        disp = cv2.resize(img_bgr, (width, height), interpolation=cv2.INTER_AREA)
        disp = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
        photo = ImageTk.PhotoImage(Image.fromarray(disp))
        widget.configure(image=photo, text="")
        return photo

    def _show_image_fit(self, widget, img_bgr, max_width, max_height):
        """Like _show_image, but scales to fit WITHIN a max_width x
        max_height box (preserving aspect ratio) instead of forcing an exact
        width — needed for the golden thumbnail, which can be landscape or
        portrait depending on how the label was captured/rotated, and for
        the live preview, whose 4:3 full-sensor frame would otherwise be
        squashed into the 16:9 preview box."""
        h, w = img_bgr.shape[:2]
        scale = min(max_width / w, max_height / h)
        return self._show_image(widget, img_bgr, max(1, int(w * scale)), max(1, int(h * scale)))

    def _preview_loop(self):
        if not self.running:
            return
        # While a result is on screen the loop keeps rescheduling itself without
        # drawing — never start a second loop, it compounds and freezes the Pi.
        if self.result_mode:
            self.root.after(120, self._preview_loop)
            return
        try:
            frame = self.camera.read_bgr()
            if frame is not None:
                self.latest_frame = frame
                self.preview_photo = self._show_image_fit(
                    self.preview_label, frame, PREVIEW_WIDTH, PREVIEW_HEIGHT
                )
        except Exception as exc:
            print("Camera preview error:", exc)
        self.root.after(30, self._preview_loop)

    # ---------------- state helpers ----------------

    def _set_busy(self, busy, status=None):
        self.busy = busy
        state = tk.DISABLED if busy else tk.NORMAL
        self.golden_button.config(state=state)
        self.sample_button.config(
            state=tk.DISABLED if (busy or self.golden_img is None) else tk.NORMAL
        )
        self.continue_button.config(
            state=tk.NORMAL if (not busy and self.result_mode) else tk.DISABLED
        )
        self.debug_button.config(
            state=tk.NORMAL if (not busy and self.debug_jobs) else tk.DISABLED
        )
        self.classify_button.config(
            state=tk.DISABLED if (busy or not self.classifier_ready) else tk.NORMAL
        )
        for button in self.mode_buttons.values():
            button.config(state=state)
        if status is not None:
            self.status_label.config(text=status)
        if not busy:
            self.progress_var.set(0.0)
        self.root.update_idletasks()

    def _init_pairnet(self):
        """Choose the ConvNeXt backend: remote GPU first when one is configured,
        the local CPU backend otherwise.

        Both expose the same surface, so nothing downstream cares which it got.
        The choice is still printed and surfaced in SETTINGS, because "convnext
        is on" and "convnext is on and actually fast" are very different
        operational states and the gap between them is tens of seconds a label.
        """
        self.pairnet = None
        self.pairnet_is_remote = False
        self.pairnet_note = ""

        if PAIRNET_REMOTE_URL and PairNetRemote is None:
            self.pairnet_note = ("remote requested but pairnet_remote.py is missing "
                                 "or python3-requests is not installed")
            print(f"[pairnet] {self.pairnet_note}")
        elif PAIRNET_REMOTE_URL and PairNetRemote is not None:
            try:
                rn = PairNetRemote(PAIRNET_REMOTE_URL, threshold=PAIRNET_THRESHOLD,
                                   wire=PAIRNET_WIRE)
                if rn.available:
                    self.pairnet = rn
                    self.pairnet_is_remote = True
                    on_gpu = bool(getattr(rn, "gpu", False))
                    self.pairnet_note = (f"remote {PAIRNET_REMOTE_URL} "
                                         f"({'GPU' if on_gpu else 'server is on CPU!'}, "
                                         f"{PAIRNET_WIRE} wire)")
                    print(f"[pairnet] remote backend ready at {PAIRNET_REMOTE_URL} "
                          f"({rn.which}, S={rn.S} K={rn.K}, providers={rn.providers})")
                    if not on_gpu:
                        # Worth shouting about: the offload "works" but buys nothing,
                        # which otherwise just looks like the GPU not helping.
                        print("[pairnet] WARNING: the remote server reports no CUDA "
                              "provider — check onnxruntime-gpu on that machine")
                else:
                    self.pairnet_note = f"remote unreachable — {rn.reason}"
                    print(f"[pairnet] {self.pairnet_note}; trying the local backend")
            except Exception as e:               # noqa: BLE001
                self.pairnet_note = f"remote init failed — {e}"
                print(f"[pairnet] {self.pairnet_note}")

        if self.pairnet is None and PairNetComparator is not None:
            try:
                pn = PairNetComparator(str(BASE_DIR), threshold=PAIRNET_THRESHOLD,
                                       prefer_int8=PAIRNET_INT8, num_threads=4)
                if pn.available:
                    self.pairnet = pn
                    if not self.pairnet_note:
                        self.pairnet_note = "local CPU (this Pi)"
                    else:
                        self.pairnet_note += " — using local CPU instead (slow)"
                    print(f"[pairnet] ConvNeXt backend ready ({pn.which}, S={pn.S} K={pn.K})")
                else:
                    print(f"[pairnet] ConvNeXt models not found ({pn.reason}); "
                          f"'convnext' compare mode will fall back to SSIM")
            except Exception as e:               # noqa: BLE001
                print(f"[pairnet] backend init failed: {e}")

        if COMPARE_MODE == "convnext" and self.pairnet is None:
            print("[pairnet] LABEL_COMPARE_MODE=convnext requested but backend "
                  "unavailable — running on SSIM")

    def _set_progress(self, pct, status=None):
        """Thread-safe: schedules the progress bar / status text update on
        the Tk main thread. Call from a background worker with a 0-100
        value; the last call before a result is shown should be 100."""
        def _apply():
            self.progress_var.set(max(0.0, min(100.0, pct)))
            if status is not None:
                self.status_label.config(text=status)
        self.root.after(0, _apply)

    def _restore_previous_golden(self):
        """Reuse a golden left in golden/ by a previous run."""
        existing = sorted(p for p in GOLDEN_DIR.iterdir()
                          if p.is_file() and p.suffix.lower() in EXTENSIONS)
        if not existing:
            return
        try:
            golden = load(existing[0])
        except Exception:
            return
        self.golden_img = golden
        self.pairnet_golden = None        # golden changed -> drop cached encoding
        self.golden_path = existing[0]
        self.inspector, self.target_size = build_inspector(golden)
        self.thumb_photo = self._show_image_fit(self.thumb_label, golden, THUMB_WIDTH, THUMB_HEIGHT)
        self.golden_info.config(
            text=(f"{existing[0].name}\n"
                  f"size: {golden.shape[1]} x {golden.shape[0]} px\n"
                  f"thresholds: pipeline defaults\n"
                  f"(recapture the golden to calibrate them)")
        )
        self.sample_button.config(state=tk.NORMAL)
        self.status_label.config(text="Previous golden restored — ready for samples")

    # ---------------- GOLDEN ----------------

    def on_capture_golden(self):
        if self.busy:
            return
        if self.latest_frame is None:
            messagebox.showerror("Camera Error", "Camera frame is not available.")
            return
        frame = self.latest_frame.copy()
        self.result_mode = False
        self.view_title.config(text="LIVE CAMERA")
        self.verdict_label.config(text="—", fg=FG)
        self.result_text.config(text="")
        self._set_busy(True, "Capturing golden — running detector...")
        threading.Thread(target=self._golden_worker, args=(frame,), daemon=True).start()

    def _golden_worker(self, frame):
        try:
            self._set_progress(5, "Running detector on golden frame…")
            detections = detect(frame)
            if not detections:
                raise RuntimeError("No label detected in the golden frame. "
                                   "Reposition the label and try again.")

            preferred = [d for d in detections if d["class_name"] == PREFER_CLASS]
            best = max(preferred or detections, key=lambda d: d["confidence"])

            crop = crop_of(frame, best["box"])
            if crop.size == 0 or min(crop.shape[:2]) < MIN_CROP_DIM:
                raise RuntimeError("Detected label crop is too small to use as a golden.")

            self._set_progress(15, "Saving golden crop…")
            # wipe golden/ and keep exactly ONE cropped image
            clear_dir(GOLDEN_DIR)
            golden_path = GOLDEN_DIR / GOLDEN_CROP_NAME
            cv2.imwrite(str(golden_path), crop)

            golden_img = load(golden_path)          # same 700px normalization
            inspector, target_size = build_inspector(golden_img)

            self.root.after(0, lambda: self._golden_captured_ui(
                golden_img, golden_path, inspector, target_size, best))
            self._set_progress(20, "Calibrating thresholds from synthetic probes…")

            def progress(i, n):
                # 20-95%: leaves room for the "saving crop" step before and
                # the final calibrated-UI update after.
                self._set_progress(
                    20 + 75 * i / max(1, n),
                    f"Calibrating thresholds from synthetic probes… {i}/{n}",
                )

            info = calibrate_thresholds(inspector, golden_img, golden_path,
                                        "golden_live", progress=progress)
            self._set_progress(100, "Golden ready — capture a sample to inspect")
            self.root.after(0, lambda: self._golden_calibrated_ui(info))

        except Exception as exc:
            message = str(exc)
            self.root.after(0, lambda: self._fail(message))

    def _golden_captured_ui(self, golden_img, golden_path, inspector, target_size, det):
        self.golden_img = golden_img
        self.pairnet_golden = None        # golden changed -> drop cached encoding
        self.golden_path = golden_path
        self.inspector = inspector
        self.target_size = target_size
        self.thumb_photo = self._show_image_fit(self.thumb_label, golden_img, THUMB_WIDTH, THUMB_HEIGHT)
        self.golden_info.config(
            text=(f"{golden_path.name}   ({det['class_name']} {det['confidence']:.2f})\n"
                  f"size: {golden_img.shape[1]} x {golden_img.shape[0]} px\n"
                  f"gate1 target: {target_size[0]:.0f} x {target_size[1]:.0f}")
        )

    def _golden_calibrated_ui(self, info):
        self.threshold_info = info
        self.golden_info.config(
            text=(self.golden_info.cget("text") +
                  f"\nseverity_frac {info['global_severity']:.4f} -> {info['adaptive_severity']:.4f}"
                  f"\ndiff_severity {info['global_diff']:.4f} -> {info['adaptive_diff']:.4f}"
                  f"\nprobes used: {info['n_usable']}/{info['n_probes']}")
        )
        self._set_busy(False, "Golden ready — capture a sample to inspect")

    # ---------------- SAMPLE ----------------

    def on_capture_sample(self):
        if self.busy:
            return
        if self.golden_img is None or self.inspector is None:
            messagebox.showwarning("No Golden", "Capture a golden reference first.")
            return
        if self.latest_frame is None:
            messagebox.showerror("Camera Error", "Camera frame is not available.")
            return
        frame = self.latest_frame.copy()
        self.result_mode = False
        self.verdict_label.config(text="—", fg=FG)
        self.result_text.config(text="")
        # Free the previous frame's parked arrays before allocating this
        # frame's, rather than holding both at once.
        self._release_debug_jobs()
        self._set_busy(True, "Capturing sample — running detector...")
        threading.Thread(target=self._sample_worker, args=(frame,), daemon=True).start()

    def _sample_worker(self, frame):
        try:
            started = time.time()
            PROF.reset()
            self._pairnet_degraded = ""   # a previous run's outage must not mute this one
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]

            self._set_progress(5, "Saving sample frame…")
            # wipe sample/ and store the captured frame
            with PROF.stage("save_sample_frame"):
                clear_dir(SAMPLE_DIR)
                sample_path = SAMPLE_DIR / SAMPLE_FRAME_NAME
                cv2.imwrite(str(sample_path), frame)

            self._set_progress(10, "Running detector on sample frame…")
            with PROF.stage("detect"):
                detections = detect(frame)
            if not detections:
                raise RuntimeError("No label detected in the sample frame.")

            self._set_progress(15, f"Comparing {len(detections)} detection(s) against golden…")

            annotated = frame.copy()
            lines, any_reject, n_accept = [], False, 0
            debug_jobs = []
            # 15-95%: the detector took the first 15%; the rest is split
            # evenly across each detection's Gate1+Gate2 compare. The debug
            # plot is no longer part of this — it is deferred to the DEBUG
            # PLOTS window, which is what took this loop from ~5s to ~1.1s
            # per detection.
            n_dets = len(detections)

            for idx, det in enumerate(detections, start=1):
                self._set_progress(
                    15 + 80 * (idx - 1) / n_dets,
                    f"Comparing detection {idx}/{n_dets} — aligning + checking print…",
                )
                with PROF.stage("crop"):
                    crop = crop_of(frame, det["box"])
                if crop.size == 0 or min(crop.shape[:2]) < MIN_CROP_DIM:
                    draw_verdict_box(annotated, det["box"], False, f"#{idx} REJECTED")
                    lines.append(f"#{idx} REJECTED — crop too small")
                    any_reject = True
                    continue

                candidate = normalize(crop)
                use_pairnet = (COMPARE_MODE == "convnext" and self.pairnet is not None
                               and not self._pairnet_degraded)
                if use_pairnet:
                    try:
                        # encode the golden once, then reuse for every detection/candidate
                        if self.pairnet_golden is None:
                            with PROF.stage("convnext_encode_golden"):
                                self.pairnet_golden = self.pairnet.encode_golden(self.golden_img)
                        with PROF.stage("convnext_score_pair"):
                            prob = self.pairnet.score_pair(self.pairnet_golden, candidate)
                    except PairNetRemoteError as e:
                        # The GPU box went away mid-run (app21). Finish the
                        # inspection on SSIM rather than stalling the line — but
                        # latch the failure so every remaining detection takes the
                        # same path and the result says so. A quietly weaker
                        # verdict is worse than a slow one.
                        self._pairnet_degraded = str(e)
                        self.pairnet_golden = None
                        print(f"[pairnet] remote failed mid-inspection, "
                              f"falling back to SSIM: {e}")
                        self._set_progress(
                            15 + 80 * (idx - 1) / n_dets,
                            "PairNet server unreachable — finishing on SSIM…")
                        use_pairnet = False
                if use_pairnet:
                    report = convnext_report(prob, PAIRNET_THRESHOLD)
                    matched_golden = self.golden_img
                else:
                    report, matched_golden = best_match_report(
                        self.inspector, [self.golden_img], candidate)
                accepted = report.verdict == "PASS"
                n_accept += int(accepted)
                any_reject = any_reject or not accepted

                tag = "ACCEPTED" if accepted else "REJECTED"
                draw_verdict_box(annotated, det["box"], accepted,
                                 f"#{idx} {tag} ({det['confidence']:.2f})")

                # Same multi-panel diagnostic report demov3.py saves for every
                # evaluated case (golden, Gate1 box/mask, aligned candidate,
                # SSIM heatmap, hot spots, full Gate2 parameter dump) — one
                # PNG per detected label, so the debug viewer can show exactly
                # why this detection passed/failed.
                case_prefix = f"{stage_label(report).replace(' ', '')}_{tag}_det{idx:02d}"
                debug_path = DEBUG_DIR / f"debug_{timestamp}_{case_prefix}.png"
                # Parked, not drawn — see the DebugJob block above. The
                # figure is rendered only if this detection is actually
                # opened in the DEBUG PLOTS window.
                debug_jobs.append(DebugJob(
                    set_name=f"Sample {timestamp} — detection #{idx}",
                    golden_bgr=matched_golden if matched_golden is not None else self.golden_img,
                    candidate_bgr=candidate,
                    report=trim_report_for_debug(report),
                    out_path=debug_path,
                    golden_label=self.golden_path.name if self.golden_path else None,
                    candidate_label=f"detection #{idx} ({det['confidence']:.2f}) — {tag}",
                ))

                g2 = report.gate2
                detail = [f"#{idx} {tag}  [{report.verdict}]"]
                if g2 is not None:
                    if g2.ssim_score is not None:
                        detail.append(f"    ssim {g2.ssim_score:.3f}")
                    if g2.severity_frac is not None:
                        detail.append(
                            f"    sev  {g2.severity_frac:.4f} / "
                            f"{self.inspector.gate2.severity_frac_reject_threshold:.4f}")
                    if g2.diff_severity_frac is not None:
                        detail.append(
                            f"    diff {g2.diff_severity_frac:.4f} / "
                            f"{self.inspector.gate2.diff_severity_frac_reject_threshold:.4f}")
                    if g2.peak_intensity is not None and self.inspector.gate2.intensity_check_enabled:
                        detail.append(
                            f"    intensity {g2.peak_intensity:.4f} / "
                            f"{self.inspector.gate2.intensity_reject_threshold:.4f}")
                    detail.append(f"    hotspots {len(g2.hotspots)}")
                    for reason in (g2.reasons or [])[:3]:
                        detail.append(f"    - {reason}")
                else:
                    for reason in (report.gate1.reasons or [])[:3]:
                        detail.append(f"    - {reason}")
                lines.append("\n".join(detail))
                print("\n".join(detail))

            with PROF.stage("save_result_image"):
                result_path = RESULTS_DIR / f"result_{timestamp}.jpg"
                cv2.imwrite(str(result_path), annotated)

            elapsed = time.time() - started
            # Printed to the console every run: the per-stage breakdown is
            # the only way to tell whether a slow inspection was the
            # detector, the alignment, the comparison or just the debug
            # plot — they live on wildly different time scales.
            profile_text = PROF.report(elapsed)
            print(f"\n===== TIMING  sample {timestamp}  "
                  f"({len(detections)} detection(s), {elapsed:.2f}s) =====")
            print(profile_text)
            print("=" * 76 + "\n")

            (RESULTS_DIR / f"result_{timestamp}.txt").write_text(
                "\n\n".join(
                    [f"timestamp: {timestamp}",
                     f"golden: {self.golden_path}",
                     f"sample: {sample_path}",
                     f"detections: {len(detections)} | accepted: {n_accept}",
                     f"elapsed: {elapsed:.2f}s",
                     f"debug plots (rendered on demand, press DEBUG PLOTS): "
                     f"{[str(j.out_path) for j in debug_jobs]}"] + lines
                    + ["TIMING BREAKDOWN\n" + profile_text]
                ),
                encoding="utf-8",
            )

            if self._pairnet_degraded:
                # Front of the summary, not a footnote: whoever reads this verdict
                # has to know it did not come from the model they selected.
                lines.insert(0, "!! ConvNeXt PairNet UNAVAILABLE — these verdicts "
                                "came from the SSIM pipeline, not the trained model.\n"
                                f"   {self._pairnet_degraded}")

            overall_ok = (not any_reject) and n_accept > 0
            summary = "\n\n".join(lines) + (
                f"\n\ndetections: {len(detections)}  accepted: {n_accept}"
                f"\ntime: {elapsed:.2f}s\nsaved: {result_path.name}"
                f"\ndebug plots: {len(debug_jobs)} (press DEBUG PLOTS to render)"
                + "\n\n" + "\n".join(PROF.hotspots(elapsed, top=5))
            )
            self._set_progress(100, "Inspection complete" if not self._pairnet_degraded
                               else "Inspection complete — ON SSIM (PairNet server down)")
            self.root.after(0, lambda: self._show_result(annotated, overall_ok, summary, debug_jobs))

        except Exception as exc:
            message = str(exc)
            self.root.after(0, lambda: self._fail(message))

    def _show_result(self, annotated, overall_ok, summary, debug_jobs=None):
        self.result_mode = True
        self.view_title.config(text="INSPECTION RESULT")
        self.preview_photo = self._show_image_fit(
            self.preview_label, annotated, PREVIEW_WIDTH, PREVIEW_HEIGHT
        )
        self.verdict_label.config(
            text="ACCEPTED" if overall_ok else "REJECTED",
            fg=("#31c66b" if overall_ok else "#ff6b6b"),
        )
        self.result_text.config(text=summary)
        self.debug_jobs = debug_jobs or []
        self.debug_index = 0
        self._set_busy(False, "Inspection complete — press CONTINUE for the next sample")
        # The debug window used to open itself here, which forced every
        # plot to have been rendered during the capture. It is now opened
        # only on demand, by the DEBUG PLOTS button.

    # ---------------- CLASSIFY ----------------

    def _start_classifier_load(self):
        """Load the ONNX ResNet50 classifier off the Tk thread.

        Initializing the ONNX Runtime session is done off the Tk thread so
        the first CLASSIFY press does not freeze the GUI.
        """
        self._set_busy(True, "Loading ONNX ResNet50 classifier…")
        self._set_progress(10)
        threading.Thread(target=self._classifier_load_worker, daemon=True).start()

    def _classifier_load_worker(self):
        try:
            info = self.classifier.load(status=lambda message: self._set_progress(50, message))
            self.classifier_ready = True
            self._set_progress(100, "Classifier ready — press CLASSIFY")
            self.root.after(0, lambda: self._classifier_loaded_ui(info))
        except Exception as exc:
            self.classifier_ready = False
            message = f"Could not load the fault classifier.\n\n{exc}"
            self.root.after(0, lambda: self._fail(message))

    def _classifier_loaded_ui(self, info):
        detail = [
            str(info["source"]),
            f"input: {info['input_size'][1]} x {info['input_size'][0]} px (w x h), grayscale",
            f"classes ({len(info['classes'])}): " + ", ".join(info["classes"]),
        ]
        if info.get("epoch") is not None:
            detail.append(f"checkpoint epoch: {info['epoch']}")
        if info.get("best_acc") is not None:
            detail.append(f"val accuracy at save: {float(info['best_acc']):.2f}%")
        self.classifier_info.config(text="\n".join(detail))
        self._set_busy(False, "Classifier ready — press CLASSIFY")

    def on_classify(self):
        if self.busy:
            return
        if not self.classifier_ready:
            self._start_classifier_load()
            return
        if self.latest_frame is None:
            messagebox.showerror("Camera Error", "Camera frame is not available.")
            return
        frame = self.latest_frame.copy()
        self.result_mode = False
        self.verdict_label.config(text="—", fg=FG)
        self.result_text.config(text="")
        self._set_busy(True, "Classifying — running detector...")
        threading.Thread(target=self._classify_worker, args=(frame,), daemon=True).start()

    def _classify_worker(self, frame):
        """Detector -> ResNet50, on every label found in the frame.

        Deliberately runs on the SAME detector crops the golden/sample pipeline
        uses, so both modes see identical inputs; the golden reference, Gate 1,
        Gate 2 and the adaptive thresholds play no part here.
        """
        try:
            started = time.time()
            PROF.reset()
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]

            self._set_progress(5, "Saving frame…")
            with PROF.stage("save_frame"):
                frame_path = CLASSIFY_DIR / f"classify_{timestamp}_frame.jpg"
                cv2.imwrite(str(frame_path), frame)

            self._set_progress(10, "Running detector on frame…")
            with PROF.stage("detect"):
                detections = detect(frame)
            if not detections:
                raise RuntimeError(
                    "No label detected in the frame. The classifier runs on detected "
                    "label crops, so reposition the label and try again."
                )

            annotated = frame.copy()
            lines, n_faulty, n_classified = [], 0, 0
            first_crop = None
            n_dets = len(detections)

            for idx, det in enumerate(detections, start=1):
                self._set_progress(
                    10 + 85 * (idx - 1) / n_dets,
                    f"Classifying detection {idx}/{n_dets}…",
                )
                crop = crop_of(frame, det["box"])
                if crop.size == 0 or min(crop.shape[:2]) < MIN_CROP_DIM:
                    draw_verdict_box(annotated, det["box"], False, f"#{idx} TOO SMALL")
                    lines.append(f"#{idx} SKIPPED — crop too small to classify")
                    continue

                ranked = self.classifier.classify(crop, top_k=3)
                name, probability = ranked[0]
                is_ok = name == CLASSIFIER_OK_CLASS
                n_classified += 1
                n_faulty += int(not is_ok)
                if first_crop is None:
                    first_crop = crop

                crop_path = CLASSIFY_DIR / f"classify_{timestamp}_det{idx:02d}_{slugify(name)}.jpg"
                cv2.imwrite(str(crop_path), crop)

                draw_verdict_box(annotated, det["box"], is_ok, f"#{idx} {name} {probability:.2f}")

                detail = [f"#{idx} {name}  ({probability * 100:.1f}%)" +
                          ("   [low confidence]" if probability < CLASSIFIER_LOW_CONF else "")]
                detail.extend(f"    {other:<16}{other_p * 100:5.1f}%" for other, other_p in ranked[1:])
                detail.append(f"    detector {det['class_name']} {det['confidence']:.2f}")
                lines.append("\n".join(detail))
                print("\n".join(detail))

            with PROF.stage("save_result_image"):
                result_path = CLASSIFY_DIR / f"classify_{timestamp}.jpg"
                cv2.imwrite(str(result_path), annotated)

            elapsed = time.time() - started
            profile_text = PROF.report(elapsed)
            print(f"\n===== TIMING  classify {timestamp}  "
                  f"({n_dets} detection(s), {elapsed:.2f}s) =====")
            print(profile_text)
            print("=" * 76 + "\n")

            (CLASSIFY_DIR / f"classify_{timestamp}.txt").write_text(
                "\n\n".join(
                    [f"timestamp: {timestamp}",
                     f"frame: {frame_path}",
                     f"classifier: {self.classifier.info.get('source')}",
                     f"detections: {n_dets} | classified: {n_classified} | faulty: {n_faulty}",
                     f"elapsed: {elapsed:.2f}s"] + lines
                    + ["TIMING BREAKDOWN\n" + profile_text]
                ),
                encoding="utf-8",
            )

            overall_ok = n_classified > 0 and n_faulty == 0
            summary = "\n\n".join(lines) + (
                f"\n\ndetections: {n_dets}  classified: {n_classified}  faulty: {n_faulty}"
                f"\ntime: {elapsed:.2f}s\nsaved: {result_path.name}"
                + "\n\n" + "\n".join(PROF.hotspots(elapsed, top=5))
            )
            self._set_progress(100, "Classification complete")
            self.root.after(0, lambda: self._show_classification(
                annotated, overall_ok, summary, first_crop))

        except Exception as exc:
            message = str(exc)
            self.root.after(0, lambda: self._fail(message))

    def _show_classification(self, annotated, overall_ok, summary, crop=None):
        self.result_mode = True
        self.view_title.config(text="CLASSIFICATION RESULT")
        self.preview_photo = self._show_image_fit(
            self.preview_label, annotated, PREVIEW_WIDTH, PREVIEW_HEIGHT
        )
        self.verdict_label.config(
            text="NO FAULT" if overall_ok else "FAULT",
            fg=("#31c66b" if overall_ok else "#ff6b6b"),
        )
        self.result_text.config(text=summary)
        if crop is not None:
            self.classify_thumb_photo = self._show_image_fit(
                self.classify_thumb_label, crop, THUMB_WIDTH, THUMB_HEIGHT
            )
        self._set_busy(False, "Classification complete — press CONTINUE for the next label")

    # ---------------- DEBUG PLOTS viewer ----------------

    def on_view_debug(self):
        if not self.debug_jobs:
            messagebox.showinfo("No Debug Plots", "Capture a sample first to generate debug plots.")
            return
        if self.debug_win is None or not self.debug_win.winfo_exists():
            self._build_debug_window()
        self.debug_win.deiconify()
        self.debug_win.lift()
        self._render_debug_image()

    def _build_debug_window(self):
        win = tk.Toplevel(self.root)
        win.title("Debug Plots — Gate 1 / Gate 2 diagnostics")
        win.configure(bg=BG)
        win.protocol("WM_DELETE_WINDOW", win.withdraw)

        self.debug_counter_label = tk.Label(win, text="", font=("DejaVu Sans", 11, "bold"),
                                            fg=FG, bg=BG)
        self.debug_counter_label.pack(pady=(10, 4))

        holder = tk.Frame(win, bg="black")
        holder.pack(padx=12, pady=6)
        self.debug_image_label = tk.Label(holder, bg="black")
        self.debug_image_label.pack()

        nav = tk.Frame(win, bg=BG)
        nav.pack(pady=(4, 14))

        def mk(text, cmd):
            return tk.Button(nav, text=text, font=("DejaVu Sans", 12, "bold"),
                             width=10, height=1, bg=BLUE, fg="white",
                             activebackground="#005fa3", activeforeground="white",
                             relief=tk.FLAT, command=cmd)

        # Held so a render in flight can grey them out — PREV/NEXT during a
        # draw would queue a second 3.8s figure behind the first.
        self.debug_nav_buttons = []
        for col, (text, cmd) in enumerate((("< PREV", self._debug_prev),
                                           ("NEXT >", self._debug_next),
                                           ("SAVE", self._debug_save))):
            btn = mk(text, cmd)
            btn.grid(row=0, column=col, padx=6)
            self.debug_nav_buttons.append(btn)
        mk("CLOSE", win.withdraw).grid(row=0, column=3, padx=6)

        self.debug_win = win

    def _render_debug_image(self):
        """Show the current detection's plot, drawing it first if needed.

        The draw is ~3.8s, so it runs on a worker thread — doing it inline
        would freeze the whole GUI (including the camera preview) for the
        duration, which is exactly the stall this change set out to remove
        from the capture path.
        """
        if not self.debug_jobs or self.debug_rendering:
            return
        self.debug_index = max(0, min(self.debug_index, len(self.debug_jobs) - 1))
        job = self.debug_jobs[self.debug_index]
        if job.rendered and job.out_path.exists():
            self._display_debug_png(job)
            return

        self.debug_rendering = True
        self._set_debug_nav_state(tk.DISABLED)
        self.debug_counter_label.config(
            text=f"Detection {self.debug_index + 1} / {len(self.debug_jobs)}"
                 f"   —   rendering diagnostic plot…"
        )

        index = self.debug_index

        def worker():
            error = None
            try:
                job.render()
            except Exception as exc:                  # noqa: BLE001
                error = str(exc)
            self.root.after(0, lambda: self._debug_render_done(index, error))

        threading.Thread(target=worker, daemon=True).start()

    def _debug_render_done(self, index, error):
        self.debug_rendering = False
        self._set_debug_nav_state(tk.NORMAL)
        if self.debug_win is None or not self.debug_win.winfo_exists():
            return
        if error:
            self.debug_counter_label.config(text=f"Could not render debug plot: {error}")
            return
        # CONTINUE may have dropped the jobs while the draw was running.
        if not self.debug_jobs or index >= len(self.debug_jobs):
            return
        # The operator may have moved on while the draw was running.
        if index != self.debug_index:
            self._render_debug_image()
            return
        self._display_debug_png(self.debug_jobs[index])

    def _release_debug_jobs(self):
        """Drop the parked crops/masks/maps once the result is dismissed.

        Each job holds roughly 1.2MB of arrays, so a dense frame parks
        ~10-20MB. Nothing needs it after CONTINUE: any plot the operator
        actually opened is already a PNG on disk under results/debug_plots.
        """
        if not self.debug_jobs:
            return
        self.debug_jobs = []
        self.debug_index = 0
        self.debug_photo = None
        if self.debug_win is not None and self.debug_win.winfo_exists():
            self.debug_win.withdraw()
            self.debug_image_label.configure(image="")
            self.debug_counter_label.config(text="")

    def _set_debug_nav_state(self, state):
        for btn in getattr(self, "debug_nav_buttons", []):
            try:
                btn.config(state=state)
            except Exception:
                pass

    def _display_debug_png(self, job):
        try:
            img = Image.open(job.out_path)
        except Exception as exc:
            self.debug_counter_label.config(text=f"Could not load debug plot: {exc}")
            return
        max_w, max_h = 1300, 820
        scale = min(max_w / img.width, max_h / img.height, 1.0)
        if scale < 1.0:
            img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
        self.debug_photo = ImageTk.PhotoImage(img)
        self.debug_image_label.configure(image=self.debug_photo)
        self.debug_counter_label.config(
            text=f"Detection {self.debug_index + 1} / {len(self.debug_jobs)}"
                 f"   —   {job.out_path.name}"
        )

    def _debug_prev(self):
        if not self.debug_jobs or self.debug_rendering:
            return
        self.debug_index = (self.debug_index - 1) % len(self.debug_jobs)
        self._render_debug_image()

    def _debug_next(self):
        if not self.debug_jobs or self.debug_rendering:
            return
        self.debug_index = (self.debug_index + 1) % len(self.debug_jobs)
        self._render_debug_image()

    def _debug_save(self):
        if not self.debug_jobs or self.debug_rendering:
            return
        job = self.debug_jobs[self.debug_index]
        if not (job.rendered and job.out_path.exists()):
            messagebox.showinfo("Not rendered yet",
                                "This plot is still being drawn — try again in a moment.",
                                parent=self.debug_win)
            return
        src = job.out_path
        dest = filedialog.asksaveasfilename(
            parent=self.debug_win,
            title="Save debug plot",
            initialfile=src.name,
            defaultextension=".png",
            filetypes=[("PNG image", "*.png"), ("All files", "*.*")],
        )
        if not dest:
            return
        try:
            shutil.copy(src, dest)
        except Exception as exc:
            messagebox.showerror("Save Failed", str(exc), parent=self.debug_win)
            return
        messagebox.showinfo("Saved", f"Debug plot saved to:\n{dest}", parent=self.debug_win)

    # ---------------- SETTINGS ----------------

    def on_open_settings(self):
        if self.settings_win is not None and self.settings_win.winfo_exists():
            self.settings_win.deiconify()
            self.settings_win.lift()
            return
        self._build_settings_window()

    def _build_settings_window(self):
        win = tk.Toplevel(self.root)
        win.title("Settings")
        win.configure(bg=BG)
        win.geometry("920x720")
        win.protocol("WM_DELETE_WINDOW", win.withdraw)
        self.settings_win = win

        style = ttk.Style(win)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Settings.TNotebook", background=BG, borderwidth=0)
        style.configure("Settings.TNotebook.Tab", background=PANEL, foreground=FG,
                        padding=(14, 8))
        style.map("Settings.TNotebook.Tab", background=[("selected", BLUE)])

        notebook = ttk.Notebook(win, style="Settings.TNotebook")
        notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        thresholds_tab = tk.Frame(notebook, bg=BG)
        cropper_tab = tk.Frame(notebook, bg=BG)
        compare_tab = tk.Frame(notebook, bg=BG)
        preview_tab = tk.Frame(notebook, bg=BG)
        notebook.add(thresholds_tab, text="Thresholds")
        notebook.add(cropper_tab, text="Cropper")
        notebook.add(compare_tab, text="Compare")
        notebook.add(preview_tab, text="Image Preview")

        self._build_thresholds_tab(thresholds_tab)
        self._build_cropper_tab(cropper_tab)
        self._build_compare_tab(compare_tab)
        self._build_preview_tab(preview_tab)

    # -- Thresholds tab --------------------------------------------------

    def _build_thresholds_tab(self, parent):
        bottom = tk.Frame(parent, bg=BG)
        bottom.pack(side=tk.BOTTOM, fill=tk.X, pady=8)
        # Say up front where these values came from: once settings persist,
        # a threshold showing a non-default number is no longer evidence
        # that somebody changed it in THIS session.
        rep = SETTINGS_LOAD_REPORT
        if rep.get("loaded"):
            origin = (f"Restored {rep['loaded']} saved value(s) from {SETTINGS_FILE.name}. "
                      f"Apply writes them back.")
        elif rep.get("existed"):
            origin = f"{SETTINGS_FILE.name} had nothing usable — showing built-in defaults."
        else:
            origin = f"Built-in defaults — Apply saves to {SETTINGS_FILE.name}."
        self.settings_status_label = tk.Label(bottom, text=origin, font=("DejaVu Sans", 9),
                                              fg=MUTED, bg=BG)
        self.settings_status_label.pack(side=tk.LEFT, padx=12)

        def mk(text, cmd, color=BLUE, active="#005fa3"):
            return tk.Button(bottom, text=text, font=("DejaVu Sans", 11, "bold"),
                             bg=color, fg="white", activebackground=active,
                             activeforeground="white", relief=tk.FLAT, command=cmd)

        mk("Apply", self._apply_threshold_settings).pack(side=tk.RIGHT, padx=6)
        mk("Reset to Defaults", self._reset_threshold_settings,
           color=GREY, active="#3c4147").pack(side=tk.RIGHT, padx=6)

        canvas = tk.Canvas(parent, bg=BG, highlightthickness=0)
        scrollbar = ttk.Scrollbar(parent, orient=tk.VERTICAL, command=canvas.yview)
        inner = tk.Frame(canvas, bg=BG)
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas_window = canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.bind("<Configure>", lambda e: canvas.itemconfig(canvas_window, width=e.width))
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        def _wheel(event):
            delta = event.delta if event.delta else (-120 if event.num == 4 else 120)
            canvas.yview_scroll(int(-1 * delta / 120), "units")
        canvas.bind("<MouseWheel>", _wheel)
        canvas.bind("<Button-4>", _wheel)
        canvas.bind("<Button-5>", _wheel)

        self.settings_vars = {}
        current_group = None
        for spec in SETTING_SPECS:
            if spec.group != current_group:
                current_group = spec.group
                tk.Label(inner, text=current_group, font=("DejaVu Sans", 13, "bold"),
                         fg=GOLD, bg=BG, anchor="w").pack(fill=tk.X, padx=6, pady=(16, 4))

            row = tk.Frame(inner, bg=PANEL, highlightthickness=1, highlightbackground="#33383f")
            row.pack(fill=tk.X, padx=6, pady=3)

            text_col = tk.Frame(row, bg=PANEL)
            text_col.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=10, pady=6)
            tk.Label(text_col, text=spec.label, font=("DejaVu Sans", 11, "bold"),
                     fg=FG, bg=PANEL, anchor="w").pack(fill=tk.X)
            tk.Label(text_col, text=spec.description, font=("DejaVu Sans", 9),
                     fg=MUTED, bg=PANEL, anchor="w", justify=tk.LEFT,
                     wraplength=560).pack(fill=tk.X)

            current_value = globals().get(spec.key, spec.default)
            if spec.kind == "bool":
                # A plain Checkbutton's tick mark is drawn by the OS/Tk
                # theme, and on this machine's theme it renders too faint
                # against a dark background to notice at a glance ("the
                # tick marks are not even noticeable"). An explicit
                # ENABLED/DISABLED text toggle can't be missed regardless
                # of theme. The trace keeps it in sync even when the var is
                # set programmatically (Reset to Defaults, Apply).
                var = tk.BooleanVar(value=bool(current_value))
                widget = tk.Button(row, font=("DejaVu Sans", 10, "bold"), width=9,
                                   relief=tk.FLAT, highlightthickness=0)

                def _refresh_toggle(v=var, b=widget):
                    if v.get():
                        b.config(text="ENABLED", bg=GREEN, fg="white", activebackground=GREEN,
                                 activeforeground="white")
                    else:
                        b.config(text="DISABLED", bg=GREY, fg="white", activebackground=GREY,
                                 activeforeground="white")

                widget.config(command=lambda v=var: v.set(not v.get()))
                var.trace_add("write", lambda *_a, f=_refresh_toggle: f())
                _refresh_toggle()
            else:
                var = tk.StringVar(value=str(current_value))
                widget = tk.Entry(row, textvariable=var, width=10, bg=BG, fg=FG,
                                  insertbackground=FG, relief=tk.FLAT,
                                  justify=tk.RIGHT)
            widget.pack(side=tk.RIGHT, padx=14)
            self.settings_vars[spec.key] = (var, spec)

    def _parse_setting(self, spec, raw):
        if spec.kind == "bool":
            return bool(raw)
        if spec.kind == "int":
            return int(round(float(raw)))
        return float(raw)

    def _apply_threshold_settings(self):
        parsed = {}
        for key, (var, spec) in self.settings_vars.items():
            try:
                parsed[key] = self._parse_setting(spec, var.get())
            except (TypeError, ValueError):
                messagebox.showerror(
                    "Invalid value",
                    f"'{spec.label}' needs a {spec.kind} value; got {var.get()!r}.",
                    parent=self.settings_win,
                )
                return
        for key, value in parsed.items():
            globals()[key] = value

        # PRE_SSIM_BLUR_KERNEL has a second control (the slider on the
        # Image Preview tab) — keep it in sync if that tab's already built.
        if "PRE_SSIM_BLUR_KERNEL" in parsed and self.preview_blur_var is not None:
            self.preview_blur_var.set(parsed["PRE_SSIM_BLUR_KERNEL"])

        rebuilt = ""
        if self.golden_img is not None:
            # Rebuild (not recalibrate — ADAPTIVE_FLOOR_FRACTION=1.0 by
            # default makes calibration a no-op over a manually-set
            # threshold anyway; see calibrate_thresholds's own docstring)
            # so the new settings apply to the NEXT CAPTURE SAMPLE without
            # waiting through 16 synthetic-probe comparisons again.
            # build_inspector() re-reads every global via current_gate1/2_
            # kwargs(), so it already picks up everything just applied.
            self.inspector, self.target_size = build_inspector(self.golden_img)
            rebuilt = " — inspector rebuilt from the current golden"
        saved = save_settings("thresholds tab")
        self.settings_status_label.config(
            text=f"Applied.{rebuilt}"
                 + (" Saved — these values will be used again next launch."
                    if saved else f" WARNING: could not write {SETTINGS_FILE.name}."))

    def _reset_threshold_settings(self):
        for key, (var, spec) in self.settings_vars.items():
            default = SETTING_DEFAULTS[key]
            if spec.kind == "bool":
                var.set(bool(default))
            else:
                var.set(str(default))
        self.settings_status_label.config(text="Reset in the form — press Apply to use these values.")

    # -- Cropper tab -------------------------------------------------------

    def _build_cropper_tab(self, parent):
        tk.Label(parent, text="Which detector finds/crops labels in each frame",
                 font=("DejaVu Sans", 13, "bold"), fg=GOLD, bg=BG, anchor="w"
                 ).pack(fill=tk.X, padx=16, pady=(20, 10))

        self.cropper_var = tk.StringVar(value=CROPPER_MODE)

        options = [
            ("onnx", "ONNX (best.onnx — trained YOLO model)",
             "The trained detector used by every app7-11 file: fast, and knows the "
             "difference between 'label' and 'not_label', but only as good as its training data."),
            ("classical", "Classical (detect_labels.py — cv2-only, no training)",
             "A programmatic, recall-first detector: finds each label as a rotated "
             "rectangle from colour/texture/edge cues alone. No GPU or training data "
             "needed; can be less precise on cluttered backgrounds."),
        ]
        for value, title, desc in options:
            row = tk.Frame(parent, bg=PANEL, highlightthickness=1, highlightbackground="#33383f")
            row.pack(fill=tk.X, padx=16, pady=6)
            tk.Radiobutton(
                row, text=title, variable=self.cropper_var, value=value,
                font=("DejaVu Sans", 11, "bold"), fg=FG, bg=PANEL,
                selectcolor=BG, activebackground=PANEL, activeforeground=FG,
                highlightthickness=0, anchor="w",
            ).pack(fill=tk.X, padx=10, pady=(8, 0))
            tk.Label(row, text=desc, font=("DejaVu Sans", 9), fg=MUTED, bg=PANEL,
                     anchor="w", justify=tk.LEFT, wraplength=780).pack(
                fill=tk.X, padx=32, pady=(0, 8))

        self.cropper_status_label = tk.Label(parent, text="", font=("DejaVu Sans", 9),
                                             fg=MUTED, bg=BG)
        self.cropper_status_label.pack(pady=(6, 0))

        tk.Button(parent, text="Apply", font=("DejaVu Sans", 11, "bold"),
                 bg=BLUE, fg="white", activebackground="#005fa3", activeforeground="white",
                 relief=tk.FLAT, command=self._apply_cropper_setting
                 ).pack(pady=14)

    def _apply_cropper_setting(self):
        global CROPPER_MODE
        CROPPER_MODE = self.cropper_var.get()
        saved = save_settings("cropper tab")
        self.cropper_status_label.config(
            text=f"Applied — the next CAPTURE GOLDEN / CAPTURE SAMPLE / CLASSIFY will use "
                 f"the {CROPPER_MODE} cropper."
                 + (" Saved for next launch." if saved
                    else f" WARNING: could not write {SETTINGS_FILE.name}.")
        )

    # -- Compare tab (SSIM vs ConvNeXt PairNet) ----------------------------

    def _build_compare_tab(self, parent):
        tk.Label(parent, text="How each detected label is judged against the golden",
                 font=("DejaVu Sans", 13, "bold"), fg=GOLD, bg=BG, anchor="w"
                 ).pack(fill=tk.X, padx=16, pady=(20, 10))

        pn_ok = self.pairnet is not None
        self.compare_var = tk.StringVar(value=COMPARE_MODE)

        options = [
            ("ssim", "SSIM + ORB (classic two-gate pipeline)",
             "The original detector: registers the candidate onto the golden with ORB, then "
             "compares with SSIM + hot-spot analysis. Fast, no extra model files."),
            ("convnext", "ConvNeXt PairNet (trained golden-vs-candidate)"
             + ("" if pn_ok else "  —  MODELS NOT FOUND"),
             "The trained cross-attention model, run via ONNX. Reads fine print/text changes "
             "the SSIM path can miss. Needs pairnet_encoder.onnx + pairnet_head.onnx + "
             "pairnet_meta.json next to this app. A backbone pass on each candidate (the "
             "golden is encoded once and cached) — tens of seconds on the Pi's own CPU, "
             "milliseconds if you point it at a GPU box below."
             + ("" if pn_ok else "  Currently unavailable — export and copy the models first.")),
        ]
        for value, title, desc in options:
            row = tk.Frame(parent, bg=PANEL, highlightthickness=1, highlightbackground="#33383f")
            row.pack(fill=tk.X, padx=16, pady=6)
            tk.Radiobutton(
                row, text=title, variable=self.compare_var, value=value,
                font=("DejaVu Sans", 11, "bold"), fg=FG, bg=PANEL,
                selectcolor=BG, activebackground=PANEL, activeforeground=FG,
                highlightthickness=0, anchor="w",
                state=(tk.NORMAL if (value == "ssim" or pn_ok) else tk.DISABLED),
            ).pack(fill=tk.X, padx=10, pady=(8, 0))
            tk.Label(row, text=desc, font=("DejaVu Sans", 9), fg=MUTED, bg=PANEL,
                     anchor="w", justify=tk.LEFT, wraplength=780).pack(
                fill=tk.X, padx=32, pady=(0, 8))

        thr_row = tk.Frame(parent, bg=BG)
        thr_row.pack(fill=tk.X, padx=16, pady=(10, 4))
        tk.Label(thr_row, text="ConvNeXt fault threshold  P(faulty) ≥",
                 font=("DejaVu Sans", 10), fg=FG, bg=BG).pack(side=tk.LEFT)
        self.compare_thr_var = tk.StringVar(value=f"{PAIRNET_THRESHOLD:.2f}")
        tk.Entry(thr_row, textvariable=self.compare_thr_var, width=6,
                 font=("DejaVu Sans", 10)).pack(side=tk.LEFT, padx=8)
        tk.Label(thr_row, text="→ REJECT (0.5 = calibrated default; lower = stricter)",
                 font=("DejaVu Sans", 9), fg=MUTED, bg=BG).pack(side=tk.LEFT)

        # -- app21: where the ConvNeXt backbone runs ----------------------
        rem = tk.Frame(parent, bg=PANEL, highlightthickness=1, highlightbackground="#33383f")
        rem.pack(fill=tk.X, padx=16, pady=(12, 4))
        tk.Label(rem, text="ConvNeXt backbone location",
                 font=("DejaVu Sans", 11, "bold"), fg=FG, bg=PANEL, anchor="w"
                 ).pack(fill=tk.X, padx=10, pady=(8, 0))
        tk.Label(rem, text="Leave EMPTY to run the backbone on this Pi. To offload it, enter the "
                           "address of a machine running pairnet_server.py, e.g. "
                           "http://192.168.0.50:8765 — only the candidate crop crosses the "
                           "network; the golden is encoded once and cached on that server.",
                 font=("DejaVu Sans", 9), fg=MUTED, bg=PANEL, anchor="w",
                 justify=tk.LEFT, wraplength=780).pack(fill=tk.X, padx=32, pady=(2, 6))
        url_row = tk.Frame(rem, bg=PANEL)
        url_row.pack(fill=tk.X, padx=32, pady=(0, 10))
        tk.Label(url_row, text="Server URL", font=("DejaVu Sans", 10),
                 fg=FG, bg=PANEL).pack(side=tk.LEFT)
        self.compare_url_var = tk.StringVar(value=PAIRNET_REMOTE_URL)
        tk.Entry(url_row, textvariable=self.compare_url_var, width=34,
                 font=("DejaVu Sans", 10)).pack(side=tk.LEFT, padx=8)
        self.compare_backend_label = tk.Label(
            rem, text=f"Currently: {self.pairnet_note or 'no ConvNeXt backend'}",
            font=("DejaVu Sans", 9, "bold"),
            fg=(GOLD if self.pairnet_is_remote else MUTED), bg=PANEL,
            anchor="w", justify=tk.LEFT, wraplength=780)
        self.compare_backend_label.pack(fill=tk.X, padx=32, pady=(0, 10))

        self.compare_status_label = tk.Label(parent, text="", font=("DejaVu Sans", 9),
                                             fg=MUTED, bg=BG, wraplength=800,
                                             justify=tk.LEFT)
        self.compare_status_label.pack(pady=(6, 0))

        tk.Button(parent, text="Apply", font=("DejaVu Sans", 11, "bold"),
                 bg=BLUE, fg="white", activebackground="#005fa3", activeforeground="white",
                 relief=tk.FLAT, command=self._apply_compare_setting
                 ).pack(pady=14)

    def _apply_compare_setting(self):
        global COMPARE_MODE, PAIRNET_THRESHOLD, PAIRNET_REMOTE_URL
        want = self.compare_var.get()

        # Re-bind the backend BEFORE the availability check below: typing in a
        # server URL is precisely how an operator makes convnext available, so
        # testing self.pairnet against the old binding would reject the very
        # change being applied.
        new_url = self.compare_url_var.get().strip()
        if new_url != PAIRNET_REMOTE_URL:
            PAIRNET_REMOTE_URL = new_url
            self._init_pairnet()
            self.pairnet_golden = None
            self._pairnet_degraded = ""
            self.compare_backend_label.config(
                text=f"Currently: {self.pairnet_note or 'no ConvNeXt backend'}",
                fg=(GOLD if self.pairnet_is_remote else MUTED))
        elif self._pairnet_degraded:
            # Same URL, but a previous run latched a failure. Apply is the
            # operator saying "try again" — re-probe instead of staying dead.
            self._init_pairnet()
            self.pairnet_golden = None
            self._pairnet_degraded = ""
            self.compare_backend_label.config(
                text=f"Currently: {self.pairnet_note or 'no ConvNeXt backend'}",
                fg=(GOLD if self.pairnet_is_remote else MUTED))

        if want == "convnext" and self.pairnet is None:
            self.compare_status_label.config(
                text="No ConvNeXt backend — staying on SSIM. Either copy "
                     "pairnet_encoder.onnx / pairnet_head.onnx / pairnet_meta.json next to "
                     "the app, or point the server URL above at a machine running "
                     f"pairnet_server.py. ({self.pairnet_note})")
            self.compare_var.set("ssim")
            want = "ssim"
        COMPARE_MODE = want
        try:
            PAIRNET_THRESHOLD = max(0.0, min(1.0, float(self.compare_thr_var.get())))
        except ValueError:
            pass
        self.compare_thr_var.set(f"{PAIRNET_THRESHOLD:.2f}")
        self.pairnet_golden = None        # re-encode golden under the (possibly) new backend
        saved = save_settings("compare tab")
        self.compare_status_label.config(
            text=f"Applied — the next CAPTURE SAMPLE will judge labels with "
                 f"{'ConvNeXt PairNet' if COMPARE_MODE == 'convnext' else 'SSIM'}"
                 + (f" at P(faulty)≥{PAIRNET_THRESHOLD:.2f} on {self.pairnet_note}."
                    if COMPARE_MODE == 'convnext' else ".")
                 + (" Saved for next launch." if saved
                    else f" WARNING: could not write {SETTINGS_FILE.name}."))

    # -- Image Preview tab (blur / contrast / negative) --------------------

    def _build_preview_tab(self, parent):
        top = tk.Frame(parent, bg=BG)
        top.pack(fill=tk.X, padx=16, pady=(14, 6))
        tk.Label(top, text="Preview source: the captured golden if there is one, "
                           "otherwise the live camera frame.",
                 font=("DejaVu Sans", 9), fg=MUTED, bg=BG, anchor="w").pack(side=tk.LEFT)
        tk.Button(top, text="Refresh source", font=("DejaVu Sans", 10, "bold"),
                 bg=GREY, fg="white", activebackground="#3c4147", activeforeground="white",
                 relief=tk.FLAT, command=self._refresh_preview_source
                 ).pack(side=tk.RIGHT)

        images_row = tk.Frame(parent, bg=BG)
        images_row.pack(fill=tk.X, padx=16, pady=6)

        def _labeled_holder(parent_frame, title):
            box = tk.Frame(parent_frame, bg=BG)
            tk.Label(box, text=title, font=("DejaVu Sans", 10, "bold"), fg=MUTED, bg=BG
                     ).pack()
            holder = tk.Frame(box, bg="black", width=340, height=340)
            holder.pack(pady=(4, 0))
            holder.pack_propagate(False)
            image_label = tk.Label(holder, bg="black", text="no image yet", fg=MUTED)
            image_label.pack(fill=tk.BOTH, expand=True)
            return box, image_label

        before_box, self.preview_before_label = _labeled_holder(images_row, "BEFORE")
        before_box.pack(side=tk.LEFT, expand=True)
        after_box, self.preview_after_label = _labeled_holder(images_row, "AFTER")
        after_box.pack(side=tk.LEFT, expand=True)

        controls = tk.Frame(parent, bg=BG)
        controls.pack(fill=tk.X, padx=16, pady=(10, 6))

        def _slider(label_text, var, frm, to, resolution, initial):
            row = tk.Frame(controls, bg=BG)
            row.pack(fill=tk.X, pady=4)
            tk.Label(row, text=label_text, font=("DejaVu Sans", 10), fg=FG, bg=BG,
                     width=22, anchor="w").pack(side=tk.LEFT)
            scale = tk.Scale(row, variable=var, from_=frm, to=to, resolution=resolution,
                             orient=tk.HORIZONTAL, bg=BG, fg=FG, troughcolor=PANEL,
                             highlightthickness=0, showvalue=True, length=420,
                             command=lambda _v: self._update_preview())
            scale.set(initial)
            scale.pack(side=tk.LEFT, padx=10)
            return scale

        self.preview_blur_var = tk.IntVar(value=PRE_SSIM_BLUR_KERNEL)
        self.preview_contrast_var = tk.DoubleVar(value=1.0)
        self.preview_brightness_var = tk.DoubleVar(value=0.0)
        self.preview_negative_var = tk.BooleanVar(value=False)

        _slider("Blur (px, odd)", self.preview_blur_var, 1, 31, 2, PRE_SSIM_BLUR_KERNEL)
        _slider("Contrast (alpha)", self.preview_contrast_var, 0.3, 3.0, 0.05, 1.0)
        _slider("Brightness (beta)", self.preview_brightness_var, -100, 100, 5, 0)

        neg_row = tk.Frame(controls, bg=BG)
        neg_row.pack(fill=tk.X, pady=4)
        tk.Label(neg_row, text="Negative (invert colors)", font=("DejaVu Sans", 10), fg=FG, bg=BG,
                width=22, anchor="w").pack(side=tk.LEFT)
        # A text toggle, not a Checkbutton: on this machine's Tk theme a
        # checkbox's tick mark renders too faint to notice against the dark
        # background ("the tick marks are not even noticeable"), same issue
        # as the Thresholds tab's enable/disable boxes.
        self.preview_negative_toggle = tk.Button(neg_row, font=("DejaVu Sans", 10, "bold"), width=9,
                                                 relief=tk.FLAT, highlightthickness=0)

        def _refresh_negative_toggle():
            if self.preview_negative_var.get():
                self.preview_negative_toggle.config(text="ON", bg=GREEN, fg="white",
                                                     activebackground=GREEN, activeforeground="white")
            else:
                self.preview_negative_toggle.config(text="OFF", bg=GREY, fg="white",
                                                     activebackground=GREY, activeforeground="white")

        def _toggle_negative():
            self.preview_negative_var.set(not self.preview_negative_var.get())
            _refresh_negative_toggle()
            self._update_preview()

        self.preview_negative_toggle.config(command=_toggle_negative)
        _refresh_negative_toggle()
        self.preview_negative_toggle.pack(side=tk.LEFT, padx=10)

        # -- Pipeline-applied status: this is the direct answer to "I can't
        # tell whether blur/contrast/etc are actually applied" — always
        # visible (not just right after clicking Apply), and it recomputes
        # every time a slider moves, so it never goes stale.
        status_row = tk.Frame(parent, bg=PANEL, highlightthickness=1, highlightbackground="#33383f")
        status_row.pack(fill=tk.X, padx=16, pady=(14, 4))
        self.preview_pipeline_status = tk.Label(status_row, text="", font=("DejaVu Sans", 11, "bold"),
                                                bg=PANEL, anchor="w", justify=tk.LEFT, wraplength=780)
        self.preview_pipeline_status.pack(fill=tk.X, padx=10, pady=8)

        bottom = tk.Frame(parent, bg=BG)
        bottom.pack(fill=tk.X, padx=16, pady=(4, 14))
        tk.Label(bottom, text="Contrast/brightness/negative here are for VISUAL COMPARISON only "
                              "— they are NEVER fed into the pipeline, no matter what you press. "
                              "Only blur affects the real Gate 2 comparison, and only once you "
                              "press \"Apply blur to pipeline\" below.",
                 font=("DejaVu Sans", 9), fg=MUTED, bg=BG, wraplength=780, justify=tk.LEFT,
                 anchor="w").pack(fill=tk.X)
        tk.Button(bottom, text="Apply blur to pipeline", font=("DejaVu Sans", 11, "bold"),
                 bg=BLUE, fg="white", activebackground="#005fa3", activeforeground="white",
                 relief=tk.FLAT, command=self._apply_preview_blur
                 ).pack(pady=(10, 0))

        self._refresh_preview_source()
        self._refresh_pipeline_status()

    def _refresh_pipeline_status(self):
        slider_k = int(self.preview_blur_var.get())
        if slider_k % 2 == 0:
            slider_k += 1
        if slider_k == PRE_SSIM_BLUR_KERNEL:
            self.preview_pipeline_status.config(
                text=f"✓ APPLIED — the pipeline is using this blur value ({PRE_SSIM_BLUR_KERNEL}px) right now.",
                fg=GREEN,
            )
        else:
            self.preview_pipeline_status.config(
                text=(f"⚠ NOT APPLIED YET — the pipeline is still using {PRE_SSIM_BLUR_KERNEL}px. "
                      f"This slider shows {slider_k}px, which is preview-only until you press "
                      f"\"Apply blur to pipeline\" below."),
                fg=GOLD,
            )

    def _refresh_preview_source(self):
        source = self.golden_img if self.golden_img is not None else self.latest_frame
        self.preview_source_bgr = None if source is None else source.copy()
        self._update_preview()

    def _update_preview(self, *_ignored):
        if self.preview_source_bgr is None:
            return
        src = self.preview_source_bgr
        img = src.copy()

        k = int(self.preview_blur_var.get())
        if k % 2 == 0:
            k += 1
        if k > 1:
            img = cv2.GaussianBlur(img, (k, k), 0)

        alpha = float(self.preview_contrast_var.get())
        beta = float(self.preview_brightness_var.get())
        img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

        if self.preview_negative_var.get():
            img = 255 - img

        self.preview_before_photo = self._show_image_fit(self.preview_before_label, src, 320, 320)
        self.preview_after_photo = self._show_image_fit(self.preview_after_label, img, 320, 320)
        self._refresh_pipeline_status()

    def _apply_preview_blur(self):
        global PRE_SSIM_BLUR_KERNEL
        k = int(self.preview_blur_var.get())
        if k % 2 == 0:
            k += 1
        PRE_SSIM_BLUR_KERNEL = k
        # keep the Thresholds tab's own entry in sync if it's already built
        if "PRE_SSIM_BLUR_KERNEL" in self.settings_vars:
            self.settings_vars["PRE_SSIM_BLUR_KERNEL"][0].set(str(k))
        if self.golden_img is not None:
            self.inspector, self.target_size = build_inspector(self.golden_img)
        save_settings("image preview tab")
        # _refresh_pipeline_status() now reads the just-updated
        # PRE_SSIM_BLUR_KERNEL global, so the status banner flips from
        # "NOT APPLIED YET" (gold) to "APPLIED" (green) immediately.
        self._refresh_pipeline_status()

    # ---------------- CONTINUE / errors / exit ----------------

    def on_continue(self):
        self.result_mode = False
        self.view_title.config(text="LIVE CAMERA")
        self.verdict_label.config(text="—", fg=FG)
        self.result_text.config(text="")
        self._release_debug_jobs()
        self._set_busy(False,
                       "Camera ready — same golden still loaded" if self.mode == "detect"
                       else "Camera ready — press CLASSIFY for the next label")

    def _fail(self, message):
        self.result_mode = False
        self.view_title.config(text="LIVE CAMERA")
        self._set_busy(False, "Failed")
        self.verdict_label.config(text="ERROR", fg="#ff6b6b")
        self.result_text.config(text=message)
        messagebox.showerror("Error", message)

    def close(self):
        self.running = False
        self.camera.stop()
        try:
            self.root.destroy()
        except Exception:
            pass
        print("Application closed.")


def main():
    root = tk.Tk()
    InspectionApp(root)
    print("\nStarting GUI...")
    root.mainloop()


if __name__ == "__main__":
    main()

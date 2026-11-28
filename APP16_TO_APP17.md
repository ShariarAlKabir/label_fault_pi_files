# What was wrong in app16, and what app17 does about it

Plain-language notes comparing `k_fold_app16/app16_onnx.py` (4,996 lines) with
`k_fold_app17/app17_onnx.py` (6,280 lines).

app17 is app16 plus fixes — nothing was removed. Every fix has its own on/off
switch in the SETTINGS window, so any single one can be turned off live without
touching code.

**Quick background:** the pipeline has two gates. Gate 1 checks the label's
shape and size. Gate 2 lines the candidate label up against a "golden" (known
good) label and compares them pixel by pixel with SSIM, producing an *anomaly
map* — a picture of where the two disagree. Hot spots on that map become the
reported defects.

---

## The core problem with app16

Gate 2's anomaly map was mostly lighting up on **artefacts of the comparison
itself**, not on real defects. These numbers come from app16's own debug plots
(25 pairs that actually reached Gate 2):

- **64–68%** of all anomaly energy sat on the *edges* of the golden's own
  print, not on defect areas.
- **12.8%** (up to 36%) sat in the outer 16px border — an area where there was
  no candidate image data at all.
- On one pair, a **clean** label peaked at 1.91 while a label with a **real
  loose thread** peaked at only 1.61. The clean one looked worse.

So the map was measuring alignment quality, and the verdict followed it.

---

## Problem 1 — Print edges counted as defects

**What happened:** if the alignment is off by even half a pixel, a 1–2px text
stroke lines up against blank paper. SSIM sees a total mismatch. Solid icons and
fine text therefore lit up brighter than actual faults.

**app17 fix — hot-spot shift test** (`HOTSPOT_SHIFT_TEST_ENABLED`)

For each hot spot, app17 slides the golden patch around by up to 6px and checks
whether it then matches. If some small shift makes it match, the same content is
there — just slightly moved. That is registration slop, so the hot spot is
dropped from the severity scores.

This is the "allow a margin of error in **position**, but not in **content**"
rule. A wrong character, a missing stitch or a stain has no offset that makes it
match, so those survive untouched.

`HOTSPOT_SHIFT_TOLERANCE_PX = 6.0` is that positional margin, in pixels.

**Safety catch added:** on a very blurry capture, everything correlates with
everything, so the test starts dismissing every hot spot. On one frame it
explained away all 18 hot spots and drove every severity score to exactly 0.000.
`HOTSPOT_SHIFT_MIN_SHARPNESS = 0.25` switches the test off below that sharpness
rather than trusting it.

---

## Problem 2 — The warp border was being compared

**What happened:** when the candidate is warped onto the golden's frame, every
pixel outside the candidate's real field of view is filled with a blank value.
app16 tried to avoid these by shrinking the *golden's* mask inward a fixed
amount — but the golden's outline says nothing about where the *candidate's*
data actually stops. Result: a median 12.8% of the anomaly energy was
"candidate has no data here".

**app17 fix — warp-validity mask** (`WARP_VALIDITY_ENABLED`)

Push an all-white image through the exact same warp. Whatever comes out white is
where real candidate data landed. Shrink that slightly and intersect it with the
comparison area. Now "no data here" is excluded by construction instead of being
guessed at.

---

## Problem 3 — One QR code owned the whole alignment

**What happened:** ORB returns the strongest N corners anywhere in the image. On
a label with one very high-texture element, that is not a spatial sample of the
label. Measured on the QR/purple-block golden: **2,586 of 2,809 keypoints
(92.1%) landed on the QR code**, 69 on the purple block, 0 on the blank ribbon.
RANSAC then fitted the transform almost entirely to the QR code and left the far
end of the label unconstrained — exactly where the false hot spots appeared.

**app17 fix — grid-bucketed ORB** (`ORB_BUCKET_ENABLED`, grid 6×6)

Detect keypoints per grid cell and cap each cell's share, so low-texture regions
still contribute points and the fit is constrained across the whole label.

---

## Problem 4 — One global transform can't fix a varying error

**What happened:** the alignment error was ~1px at one end of a label and
several px at the other (slight tilt, different camera distance, ribbon not
lying flat). A single homography cannot represent that. Measured: the spread of
the residual across one label was **2.5× larger on rejected pairs than on
accepted ones** (median 1.82px vs 0.73px; p90 10.03px vs 2.06px).

**app17 fix — local piecewise refinement** (`LOCAL_REFINE_ENABLED`)

After the global fit, estimate a small translation per grid tile using phase
correlation. Keep only tiles whose correlation response is strong enough and
whose shift is within 12px, fill the rest from neighbours, smooth into a
continuous displacement field, and remap through it.

**Why this is not the ECC pass app13 tried and reverted:** ECC fitted *one*
global affine correction, which by construction cannot fix an error that varies
across the label — and it made clean captures worse. A capped, response-gated,
per-tile field can.

**Why it doesn't erase real defects:** a real missing stitch has no matching
content to slide onto, so its correlation response stays low and its tile is
discarded instead of trusted. The shift cap is the second guard.

---

## Problem 5 — Focus differences read as defects

**What happened:** three consecutive captures of **one unchanged label** scored
severity 0.060 / 0.023 / 0.072 — a PASS in the middle, with nothing about the
label changing. The only measurement that tracked the verdict was sharpness
(Laplacian variance 101.8 / 109.3 / 100.4). An **8% swing in high-frequency
content flipped the verdict.**

**app17 fix — blur matching** (`BLUR_MATCH_ENABLED`)

Whichever image has more high-frequency energy inside the compared area gets
softened until the two match. SSIM is then left with only the difference in
*content*, not the difference in *focus*.

**app17 fix — sharpness gate** (`SHARPNESS_GATE_ENABLED`, min ratio 0.55)

Blur matching removes a soft capture's unfair penalty, but a capture that is
soft *enough* has genuinely lost the detail needed to inspect it. The honest
answer there is "re-capture", not "defect". This reports that as its own
condition. It is **reported only and never rejects on its own**, so turning it
on cannot by itself change a verdict.

---

## Problem 6 — Confident defect reports on things that weren't labels

**What happened:** Gate 2 produced "evidence" for a detection that was a bare
patch of the background mat. Gate 1's mask was entirely black and there were
3 ORB matches against a floor of 145 — yet it still reported
`severity_frac=0.615` and `peak_intensity=1.699` as defect evidence. Those
numbers were findings about the alignment, not about any label.

**app17 fix — untrusted-registration handling**
(`UNTRUSTED_REGISTRATION_BLOCKS_METRICS`)

When registration is known to be untrustworthy, the pair is still rejected (it
cannot be verified), but it is rejected **for that reason alone**, and the
meaningless severity/diff/peak numbers are not offered as independent evidence.

---

## Problem 7 — Lighting correction amplifying sensor noise

**What happened:** `_normalize_illumination` divides the frame by a blurred copy
of itself. On a near-uniform region (bare background, an unprinted margin) the
divisor *is* the signal, so the division amplifies pure sensor noise up to full
contrast. The anomaly map became a solid field of noise — this is what produced
the 0.615 severity on that background-mat detection.

**app17 fix — illumination noise guard** (`ILLUM_NOISE_GUARD_ENABLED`)

Fade the correction out wherever the local standard deviation of the background
estimate drops below `ILLUM_MIN_LOCAL_CONTRAST = 6.0` grey levels. Those areas
are left as plain, uncorrected, unamplified pixels.

---

## Problem 8 — A mis-cut label was invisible

**What happened:** this is a structural blind spot, not a tuning issue. Gate 2's
comparison area is `golden_shape AND candidate_shape`. Every region where the
two silhouettes **disagree** is therefore excluded from the comparison by
definition — so a label cut to the wrong shape is invisible to a mask defined as
the intersection of the two shapes.

Observed: a label cut short **passed**, with severity, diff-severity and
max-hotspot-area all exactly 0.000. The only signal at all was
`missing_content_area_frac` at 0.156 against a 0.2 threshold.

`missing_content` cannot be leaned on for this either — it counts only pixels
the warp left pure black, and a short label usually brings in dark *background*
rather than the border fill, so most of the mis-cut area never reaches it.

**app17 fix 1 — silhouette-difference check** (`SILHOUETTE_CHECK_ENABLED`,
threshold 0.11)

Compare the two silhouettes directly (symmetric difference as a fraction of the
golden's area), ignoring a 6px tolerance band along the boundary so ordinary
edge slop doesn't accumulate into a false positive.

Measured over 19 captures: **0.006–0.072 across 16 good labels, 0.166 / 0.173 /
0.175 across 3 captures of the mis-cut one.**

This gets its own axis and its own threshold on purpose: a shape defect has
nothing to do with texture, so it must not have to clear a bar tuned for
texture.

**app17 fix 2 — Gate 1 aspect-ratio check** (`ASPECT_CHECK_ENABLED`, **off by
default**)

`size_tolerance_pct` has to stay loose (0.35) because absolute pixel size moves
with camera distance — the same label photographed a hand closer is legitimately
20% bigger. **Aspect ratio does not move with distance**, so it can carry a
tight tolerance that absolute size never could.

Measured over 19 captures: the candidate-to-golden aspect ratio ran
**0.918–1.018 over 16 good labels, and 0.809 / 0.821 / 0.822 over the 3 mis-cut
captures** — a clean gap.

The two mis-cut checks are complementary: aspect ratio misses a crooked cut that
happens to preserve the proportions; the silhouette check covers that case.

Supporting change: `measure_golden_aspect()` runs Gate 1 over the golden itself
to get the golden's true *label* aspect, because `estimate_target_size()`
returns the golden **crop's image** dimensions, which include whatever
background margin the detector's bounding box happened to leave.

---

## Problem 9 — Peak intensity was one single pixel

**What happened:** `peak_intensity` was the anomaly map's single brightest
pixel, making it the statistic most sensitive to every artefact above. It read
1.91 on a clean label and 1.61 on one with a real loose thread.

**app17 fix — intensity percentile** (`INTENSITY_PERCENTILE`)

Take a high percentile of the map instead of the maximum. This keeps the "a
localised peak, unweighted by area" meaning while discarding single-pixel
outliers.

**Default is 100.0 = exactly app16's behaviour**, so this changes nothing until
it is turned down. 99.5 is a sensible first thing to try — but re-check the
reject threshold if you do, because 1.5 was tuned against the max.

---

## Defaults corrected

app16's shipped module defaults did not match the values the runs were actually
using — they had been changed live in SETTINGS and never written back. app17
ships the values in use:

| Setting | app16 default | app17 default |
|---|---|---|
| `SEVERITY_FRAC_REJECT_THRESHOLD` | 0.5 | **0.05** |
| `INTENSITY_CHECK_ENABLED` | False | **True** |
| `INTENSITY_REJECT_THRESHOLD` | 0.85 | **1.5** |

Note the previous description of the intensity check — "off by default
(unvalidated against real captures)" — is gone, because it is now the validated,
tuned combination.

---

## Small fixes

- **Debug dict created earlier.** app17 captures debug arrays from the very
  first stage (warp-validity mask, locally-refined alignment), which happen
  *before* the point where app16 created `self._debug`. It is now created at the
  top, so those arrays aren't lost.
- **ORB memo key split.** Bucketed detection caches under `"orb_b"` instead of
  `"orb"`, so bucketed and plain results can't be served for each other when the
  switch is toggled live.
- **New debug layers** for the plot viewer: `warp_valid`, `silhouette_diff`,
  `blur_matched_golden`, `blur_matched_aligned`.

---

## Summary table

| # | Problem in app16 | app17 fix | Switch | Default |
|---|---|---|---|---|
| 1 | Print edges dominated the map (64–68% of energy) | Per-hot-spot shift test | `HOTSPOT_SHIFT_TEST_ENABLED` | On |
| 2 | Warp border compared as real data (12.8% of energy) | Warp-validity mask | `WARP_VALIDITY_ENABLED` | On |
| 3 | One QR code held 92.1% of keypoints | Grid-bucketed ORB | `ORB_BUCKET_ENABLED` | On |
| 4 | Alignment error varied 2.5× across a label | Piecewise translation refinement | `LOCAL_REFINE_ENABLED` | On |
| 5 | 8% focus swing flipped the verdict | Blur matching + sharpness gate | `BLUR_MATCH_ENABLED`, `SHARPNESS_GATE_ENABLED` | On |
| 6 | Defect "evidence" from a bare mat patch | Untrusted registration blocks metrics | `UNTRUSTED_REGISTRATION_BLOCKS_METRICS` | On |
| 7 | Lighting fix amplified noise to full contrast | Illumination noise guard | `ILLUM_NOISE_GUARD_ENABLED` | On |
| 8 | Mis-cut label scored 0.000 and passed | Silhouette difference + aspect ratio | `SILHOUETTE_CHECK_ENABLED` / `ASPECT_CHECK_ENABLED` | On / **Off** |
| 9 | Peak = one pixel; clean 1.91 vs defect 1.61 | Percentile instead of max | `INTENSITY_PERCENTILE` | 100.0 (= app16) |

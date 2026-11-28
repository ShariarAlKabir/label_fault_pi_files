# app16 on the Raspberry Pi — setup & weight guide

This bundle adds a new label-comparison method to the inspector app: instead of the SSIM/ORB
pipeline, it can judge a candidate label against the golden with a trained **ConvNeXt PairNet**
model, run through ONNX (no PyTorch on the Pi). SSIM is still the default; ConvNeXt is opt-in.

---

## 1. What's in this folder

| file | what it is |
|---|---|
| `app16_onnx.py` | the app (app15 + the ConvNeXt option; everything else identical) |
| `pairnet_onnx.py` | the ConvNeXt backend (onnxruntime + numpy/PIL) |
| `pairnet_encoder.onnx` | the model's backbone — **the default weight** (~136 MB) |
| `pairnet_head.onnx` | the model's comparison head (~8 MB) |
| `pairnet_meta.json` | fixes preprocessing (image size, windows, normalisation) + records which fold |
| `run_convnext.sh` | starts the app in ConvNeXt mode (Linux/Pi) |
| `run_convnext.bat` | same, for testing on a Windows PC |
| `MANUAL.md` | this file |

The default ConvNeXt weight here is **fold 3** (`pairnet_meta.json` → `"ckpt": "pairnet_fold3.zip"`).
See section 5 for why, and section 6 for its known limits.

---

## 2. Files you MUST add (NOT in this bundle)

These are unchanged from your existing app15 setup, so **copy them from your current app15
folder on the Pi into this folder** (next to `app16_onnx.py`):

| file | needed? | why it isn't here |
|---|---|---|
| **`best.onnx`** | **REQUIRED — the app will not start without it** | the YOLO label cropper, unchanged from app15. It loads at startup in every mode, even ConvNeXt. |
| **`detect_labels.py`** | **REQUIRED** | the classical cv2 cropper module, imported at startup, unchanged from app15. |
| `best_model.onnx` | optional | the ResNet50 fault classifier. Only used in **CLASSIFY** mode. Not needed for the ConvNeXt (or SSIM) DETECT flow. Copy it only if you use CLASSIFY mode. |

If `best.onnx` or `detect_labels.py` is missing, the app stops immediately with a clear error.
If the three `pairnet_*` files are missing, the app still runs on SSIM and the ConvNeXt option
just shows "MODELS NOT FOUND".

---

## 3. Python dependencies

Your app15 Pi already has all of these except possibly the first two — install if needed:

```
pip3 install onnxruntime pillow numpy
# already present for app15: opencv-python  scikit-image  matplotlib
# camera (system package, already present): python3-picamera2
```

The ConvNeXt backend needs **only** `onnxruntime`, `pillow`, `numpy` — no torch, no timm.

---

## 4. How to run

**ConvNeXt as default (recommended for this bundle):**
```
chmod +x run_convnext.sh    # first time only
./run_convnext.sh
```

**Plain (SSIM default, choose ConvNeXt later in the UI):**
```
python3 app16_onnx.py
```

Either way you can switch live in the app: **Settings → Compare tab → SSIM / ConvNeXt PairNet → Apply**.
There is a threshold box there too.

Then use it exactly like app15: **CAPTURE GOLDEN**, then **CAPTURE SAMPLE**. Each detected label
gets a **PASS / REJECT** verdict; in ConvNeXt mode the result text shows `P(faulty)=…`.

---

## 5. When to use which weight / mode

There are three independent choices. Two are about *models*:

### a) Comparison method (the main choice) — Settings → Compare
| mode | weight used | when to use |
|---|---|---|
| **SSIM** (default) | none (classical) | fastest; well-tuned; use when the label position/lighting is consistent. This is your existing app15 behaviour. |
| **ConvNeXt PairNet** | `pairnet_encoder.onnx` + `pairnet_head.onnx` | the trained model. More robust to pose/lighting differences and reads fine text/stain changes. Slower (~3–8 s per label on a Pi 4). Turn on with `run_convnext.sh` or the Compare tab. |

### b) Cropper — `LABEL_CROPPER_MODE` (env) or Settings
| mode | weight used | when |
|---|---|---|
| **onnx** (default) | `best.onnx` | normal use — the trained YOLO cropper. |
| **classical** | none | fallback cv2 cropper if the YOLO one misses labels. Note: `best.onnx` must still be present (it loads at startup regardless). |

### c) App mode — `LABEL_APP_MODE` or the mode button
| mode | weight used | when |
|---|---|---|
| **detect** (default) | cropper + comparison method above | normal golden-vs-sample inspection. |
| **classify** | `best_model.onnx` (ResNet50) | single-image fault classification. Needs `best_model.onnx`; unrelated to ConvNeXt. |

**The ConvNeXt weight itself:** one model ships — **fold 3**, the best of the 5 cross-validation
folds (held-out AUROC 0.993). You do not normally change it. The model was trained on all 7 label
types, so a single fold already covers them; there is no runtime reason to switch folds. To swap in
a different fold you must re-export on a PC with PyTorch (`export_pairnet_onnx.py --ckpt
pairnet_foldN.zip --out .`) and replace the three `pairnet_*` files — this is not done on the Pi.

---

## 6. Known limits of the ConvNeXt weight (read this)

Measured on the training data, this model:

- **works well on label designs it has seen** (the 7 sample types) — overall candidate AUROC ~0.96;
- **genuinely compares against the golden** (verified: swapping in a wrong golden flips the verdict);
- **but recall is uneven on a few types** — subtle text/stain changes and one sample type are missed
  more often than others. It is **not yet fully reliable on brand-new label designs it was never
  trained on.**

Practical consequences and knobs:

- **To catch more faulty (higher recall) at the cost of more false rejects**, lower the threshold:
  ```
  LABEL_PAIRNET_THRESHOLD=0.30 ./run_convnext.sh
  ```
  or edit the value in `run_convnext.sh` / the Compare tab. Default is `0.50`.
- **For a critical line, keep SSIM as a cross-check** — run a label through both and reject if either
  flags it.
- **A label design the model has never seen** may score unreliably. If you introduce a new design,
  it should be added to the training set and the model retrained (a PC/Kaggle job, not on the Pi).

Do **not** enable INT8 (`LABEL_PAIRNET_INT8=1`) unless you benchmark it first — it was slower than
fp32 in testing on x86 and the INT8 files aren't shipped here anyway.

---

## 7. Troubleshooting

| symptom | cause / fix |
|---|---|
| `ONNX model not found ... best.onnx` at startup | copy `best.onnx` from your app15 folder into here (section 2). |
| `ModuleNotFoundError: detect_labels` | copy `detect_labels.py` from your app15 folder into here. |
| Compare tab shows "MODELS NOT FOUND" | a `pairnet_*` file is missing or in the wrong folder — all three must sit next to `app16_onnx.py`. |
| ConvNeXt is very slow | expected on a Pi 4 (~3–8 s/label). The golden is encoded once and cached, so only the candidate is processed each time. Use SSIM if you need speed. |
| `ModuleNotFoundError: onnxruntime` | `pip3 install onnxruntime pillow numpy`. |
| Everything runs but stays on SSIM | you didn't start in ConvNeXt mode — use `run_convnext.sh`, or Settings → Compare → ConvNeXt PairNet → Apply. |

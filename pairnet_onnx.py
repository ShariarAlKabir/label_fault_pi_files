"""ConvNeXt PairNet comparison backend (ONNX) for the label inspector app.

Drop-in golden-vs-candidate scorer, used as an alternative to the SSIM/ORB pipeline.
Pure onnxruntime + numpy + PIL -- no torch on the Pi.

Design for the Raspberry Pi 4
  PairNet is Siamese: the backbone runs on the golden and the candidate separately, and
  only the cross-attention head mixes them.  So the model ships as two graphs
  (export_pairnet_onnx.py):

      pairnet_encoder.onnx   image windows -> tokens, pooled     (the expensive backbone)
      pairnet_head.onnx      golden + candidate tokens -> logit  (cheap)

  The golden is captured once and reused for every inspection, so we encode it ONCE and
  cache the tokens (encode_golden()).  Each inspection then runs the encoder on the
  candidate only -- one backbone pass, not two.

Production notes
  - ONE model, not the 5-fold ensemble.  The folds split candidates (not samples), so any
    single fold has already seen every sample type and generalises across them; averaging
    5 models would triple/quintuple the Pi cost for a fraction of a point.  Pick the fold
    with the best held-out AUROC at export time (fold2 in our run).
  - The sample id is irrelevant at inference: the model only ever sees (golden, candidate),
    exactly as in production where the sample is unknown but a golden reference exists.

Preprocessing is reproduced VERBATIM from train_pairnet_kaggle.to_windows (eval path):
short side -> S, K evenly-spaced square windows along the long axis, RGB, ImageNet-norm.
Any drift here silently corrupts scores, so it is kept byte-for-byte faithful (PIL BILINEAR).
"""

import glob
import json
import os

import numpy as np
from PIL import Image


class PairNetComparator:
    def __init__(self, model_dir=".", threshold=0.5, prefer_int8=False, num_threads=4):
        import onnxruntime as ort
        self.threshold = float(threshold)
        self.available = False
        self.reason = ""

        meta_hits = sorted(glob.glob(os.path.join(model_dir, "**", "pairnet_meta.json"),
                                     recursive=True))
        if not meta_hits:
            self.reason = f"pairnet_meta.json not found under {model_dir}"
            return
        self.meta = json.load(open(meta_hits[0]))
        base = os.path.dirname(meta_hits[0])

        enc_key = "encoder_int8" if (prefer_int8 and "encoder_int8" in self.meta) else "encoder"
        head_key = "head_int8" if (prefer_int8 and "head_int8" in self.meta) else "head"
        enc_path = os.path.join(base, self.meta[enc_key])
        head_path = os.path.join(base, self.meta[head_key])
        if not (os.path.exists(enc_path) and os.path.exists(head_path)):
            self.reason = f"missing {enc_path} or {head_path}"
            return

        self.S = int(self.meta["short_side"])
        self.K = int(self.meta["windows"])
        self.mean = np.asarray(self.meta["imagenet_mean"], np.float32).reshape(3, 1, 1)
        self.std = np.asarray(self.meta["imagenet_std"], np.float32).reshape(3, 1, 1)

        so = ort.SessionOptions()
        so.intra_op_num_threads = int(num_threads)         # Pi 4 has 4 cores
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.enc = ort.InferenceSession(enc_path, so, providers=["CPUExecutionProvider"])
        self.head = ort.InferenceSession(head_path, so, providers=["CPUExecutionProvider"])
        self.enc_in = self.enc.get_inputs()[0].name
        self.which = "int8" if enc_key.endswith("int8") else "fp32"
        self.available = True

    # ----------------------------------------------------------------- preprocess

    def _windows(self, bgr):
        """BGR uint8 crop -> [1, K, 3, S, S] float32, matching to_windows(train=False)."""
        S, K = self.S, self.K
        img = Image.fromarray(bgr[:, :, ::-1])             # BGR -> RGB
        w, h = img.size
        sc = S / min(w, h)
        nw, nh = max(S, round(w * sc)), max(S, round(h * sc))
        img = img.resize((nw, nh), Image.BILINEAR)

        long_n, vertical = (nh, True) if nh >= nw else (nw, False)
        span = max(0, long_n - S)
        if K == 1:
            offs = [span // 2]
        elif span == 0:
            offs = [0] * K
        else:
            offs = [round(i * span / (K - 1)) for i in range(K)]   # evenly spaced (eval)

        out = np.empty((K, S, S, 3), np.uint8)
        for i, o in enumerate(offs):
            box = (0, o, S, o + S) if vertical else (o, 0, o + S, S)
            out[i] = np.asarray(img.crop(box), np.uint8)

        t = out.transpose(0, 3, 1, 2).astype(np.float32) / 255.0
        t = (t - self.mean) / self.std
        return t[None]                                     # [1, K, 3, S, S]

    # ------------------------------------------------------------------- encode/score

    def encode(self, bgr):
        """Run the backbone. Returns (tokens, pooled) -- cache this for the golden."""
        tokens, pooled = self.enc.run(None, {self.enc_in: self._windows(bgr)})
        return tokens, pooled

    def encode_golden(self, golden_bgr):
        return self.encode(golden_bgr)                     # alias, for readable call sites

    def score_pair(self, golden_cache, cand_bgr):
        """probability the candidate is FAULTY, given a cached golden encoding."""
        gt, gp = golden_cache
        ct, cp = self.encode(cand_bgr)
        logit = self.head.run(None, {"golden_tokens": gt, "golden_pooled": gp,
                                     "cand_tokens": ct, "cand_pooled": cp})[0]
        logit = float(np.asarray(logit).ravel()[0])
        return 1.0 / (1.0 + np.exp(-logit))

    def score(self, golden_bgr, cand_bgr):
        return self.score_pair(self.encode(golden_bgr), cand_bgr)

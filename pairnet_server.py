#!/usr/bin/env python3
"""PairNet GPU inference server — runs on the RTX 5090 box, NOT on the Pi.

The Pi 4 runs convnext_small at 320px over 3 windows on four ARM cores: ~50
GFLOPs of backbone per candidate, measured at 7.1 s per label (plus 5.8 s once
per golden). The whole point of this file is to move `PairNetComparator.encode()`
onto a GPU across the LAN and leave everything else (YOLO cropping, SSIM, the
ResNet50 classifier, the entire UI) on the Pi.

WHY IT IMPORTS pairnet_onnx RATHER THAN REIMPLEMENTING
  pairnet_onnx.PairNetComparator._windows() reproduces the training-time
  preprocessing byte-for-byte (PIL BILINEAR, evenly-spaced windows, ImageNet
  norm) and its docstring warns that any drift there silently corrupts scores.
  A second copy of that logic on the server would be exactly such a drift
  waiting to happen, so the server instantiates the very same class.
  That class hardcodes CPUExecutionProvider, and pairnet_onnx.py is NOT edited
  (the Pi imports the same file), so _force_providers() below redirects the
  provider list for the duration of the constructor only.

PROTOCOL  (all arrays are .npy frames: np.save -> bytes, dtype+shape included)
  GET  /health              -> {ok, which, S, K, providers, goldens}
  GET  /golden/<handle>     -> 200 {cached:true} | 404     cheap existence probe
  PUT  /golden/<handle>     -> 200 {handle}      body = golden BGR uint8
  POST /score?handle=<h>    -> 200 {prob}        body = candidate BGR uint8
Bodies are a raw .npy frame OR a lossless PNG; the server sniffs which.
                            -> 409 {error:"unknown_golden"}  caller must re-PUT

`handle` is the sha256 of the golden's raw bytes, so it is stable across Pi
restarts and re-uploading a golden the server already holds costs one GET.

RUN
    python3 pairnet_server.py --host 0.0.0.0 --port 8765
Needs: onnxruntime-gpu, numpy, pillow, flask  (+ pairnet_encoder.onnx,
pairnet_head.onnx, pairnet_meta.json in --model-dir).
"""

import argparse
import collections
import contextlib
import hashlib
import io
import sys
import threading
import time

import numpy as np
import onnxruntime as ort
from PIL import Image
from flask import Flask, jsonify, request

from pairnet_onnx import PairNetComparator


@contextlib.contextmanager
def _force_providers(wanted):
    """Run PairNetComparator.__init__ with OUR execution providers.

    PairNetComparator passes providers=["CPUExecutionProvider"] literally, and
    we deliberately leave pairnet_onnx.py byte-identical to the copy the Pi
    runs — that shared file is the guarantee that server-side preprocessing
    matches the Pi's exactly. Swapping the factory for the length of the
    constructor gets the GPU in without touching it, and without loading the
    136 MB encoder twice. pairnet_onnx does `import onnxruntime as ort` inside
    __init__, so it picks this up by module attribute lookup at call time.
    """
    real = ort.InferenceSession

    def patched(path, sess_options=None, providers=None, **kw):
        return real(path, sess_options=sess_options, providers=list(wanted), **kw)

    ort.InferenceSession = patched
    try:
        yield
    finally:
        ort.InferenceSession = real

app = Flask(__name__)

PN = None                       # PairNetComparator, set in main()
PROVIDERS = []                  # execution providers ORT actually granted
GOLDENS = collections.OrderedDict()   # handle -> (tokens, pooled)
MAX_GOLDENS = 8                 # ~1.3 MB each; a line never juggles more than a few
GPU_LOCK = threading.Lock()     # one inference at a time: the Pi is a single client
                                # anyway, and serialising keeps VRAM predictable


_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _unpack(raw):
    """Request body -> contiguous BGR uint8 HxWx3, or raise ValueError.

    Accepts either a raw .npy frame or a PNG, chosen by the Pi according to its
    link: PNG halves the bytes on Wi-Fi at ~40 ms of Pi CPU, raw wins on wired.
    Sniffing the magic rather than trusting a header keeps the two transports
    from ever being a protocol version to negotiate. PNG is LOSSLESS — were it
    JPEG, it would perturb the exact pixel differences PairNet is judging.
    """
    if not raw:
        raise ValueError("empty body")
    if raw.startswith(_PNG_MAGIC):
        # cv2.imencode() on the Pi took a BGR array and wrote a correct RGB PNG,
        # so PIL hands back RGB and the channels MUST be reversed to recover the
        # BGR the comparator expects. Getting this wrong does not fail loudly --
        # it just quietly scores swapped colour channels, which is exactly the
        # preprocessing drift pairnet_onnx's docstring warns about. Covered by
        # the asymmetric B=10/G=120/R=240 probe in the transport test.
        # (PIL rather than cv2: pairnet_onnx already needs PIL, so the server
        # does not also have to carry OpenCV.)
        arr = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), np.uint8)[:, :, ::-1]
    else:
        arr = np.load(io.BytesIO(raw), allow_pickle=False)
    if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected uint8 HxWx3, got {arr.dtype} {arr.shape}")
    return np.ascontiguousarray(arr)


@app.get("/health")
def health():
    return jsonify(ok=True, which=PN.which, S=PN.S, K=PN.K,
                   providers=PROVIDERS, goldens=len(GOLDENS))


@app.get("/golden/<handle>")
def golden_probe(handle):
    if handle in GOLDENS:
        GOLDENS.move_to_end(handle)
        return jsonify(cached=True)
    return jsonify(cached=False), 404


@app.put("/golden/<handle>")
def golden_put(handle):
    raw = request.get_data()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != handle:
        # Not security, just a guard against a client bug poisoning the cache
        # and silently scoring every candidate against the wrong reference.
        return jsonify(error="handle_mismatch", expected=actual), 400
    try:
        golden = _unpack(raw)
    except ValueError as e:
        return jsonify(error=str(e)), 400

    t0 = time.perf_counter()
    with GPU_LOCK:
        GOLDENS[handle] = PN.encode_golden(golden)
        GOLDENS.move_to_end(handle)
        while len(GOLDENS) > MAX_GOLDENS:
            GOLDENS.popitem(last=False)
    ms = (time.perf_counter() - t0) * 1e3
    print(f"[golden] {handle[:12]} {golden.shape} encoded in {ms:.1f} ms "
          f"({len(GOLDENS)} cached)", flush=True)
    return jsonify(handle=handle, encode_ms=round(ms, 1))


@app.post("/score")
def score():
    handle = request.args.get("handle", "")
    cache = GOLDENS.get(handle)
    if cache is None:
        # The server restarted, or the LRU evicted it. Tell the client plainly
        # so it re-uploads instead of guessing why the score looks wrong.
        return jsonify(error="unknown_golden"), 409
    try:
        cand = _unpack(request.get_data())
    except ValueError as e:
        return jsonify(error=str(e)), 400

    t0 = time.perf_counter()
    with GPU_LOCK:
        GOLDENS.move_to_end(handle)
        prob = PN.score_pair(cache, cand)
    ms = (time.perf_counter() - t0) * 1e3
    print(f"[score]  {handle[:12]} {cand.shape} -> P(faulty)={prob:.4f} "
          f"in {ms:.1f} ms", flush=True)
    return jsonify(prob=float(prob), score_ms=round(ms, 1))


def main():
    global PN, PROVIDERS
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--model-dir", default=".")
    ap.add_argument("--int8", action="store_true",
                    help="use the int8 graphs if pairnet_meta.json lists them "
                         "(pointless on a 5090 — fp32 is already fast)")
    ap.add_argument("--cpu", action="store_true",
                    help="force CPUExecutionProvider, for testing the wire "
                         "protocol on a machine with no GPU")
    args = ap.parse_args()

    providers = (["CPUExecutionProvider"] if args.cpu else
                 ["CUDAExecutionProvider", "CPUExecutionProvider"])
    with _force_providers(providers):
        PN = PairNetComparator(args.model_dir, prefer_int8=args.int8, num_threads=8)
    if not PN.available:
        sys.exit(f"[pairnet-server] cannot start: {PN.reason}")
    PROVIDERS = PN.enc.get_providers()      # what ORT actually granted us

    print(f"[pairnet-server] {PN.which}  S={PN.S} K={PN.K}  providers={PROVIDERS}",
          flush=True)
    if not args.cpu and "CUDAExecutionProvider" not in PROVIDERS:
        # Loud, because silently serving CPU inference from the "GPU server"
        # would look like the offload simply did not help.
        print("[pairnet-server] *** WARNING: CUDA provider NOT active — ORT fell "
              "back to CPU. Check onnxruntime-gpu / CUDA / cuDNN. ***", flush=True)

    # Warm up so the Pi's first real inspection does not pay for cuDNN autotune.
    warm = np.zeros((PN.S * 2, PN.S, 3), np.uint8)
    t0 = time.perf_counter()
    PN.score(warm, warm)
    print(f"[pairnet-server] warmup {(time.perf_counter() - t0) * 1e3:.0f} ms", flush=True)
    t0 = time.perf_counter()
    PN.score(warm, warm)
    print(f"[pairnet-server] steady-state pair {(time.perf_counter() - t0) * 1e3:.1f} ms",
          flush=True)
    print(f"[pairnet-server] listening on {args.host}:{args.port}", flush=True)

    try:
        from waitress import serve        # production WSGI, if installed
        serve(app, host=args.host, port=args.port, threads=4)
    except ImportError:
        app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()

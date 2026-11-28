"""Pi-side client for pairnet_server.py — a drop-in replacement for
PairNetComparator that runs the ConvNeXt backbone on a GPU box over the LAN.

app20_onnx.py only ever touches a comparator through six things:
    .available  .reason  .which  .S  .K      encode_golden(bgr)   score_pair(cache, bgr)
so PairNetRemote presents exactly those and the inspection loop needs no change.

WHAT GOES OVER THE WIRE
  The golden is encoded ONCE, server-side, and stays there behind a handle
  (sha256 of its bytes). Only the candidate crop travels per inspection, and
  only as raw lossless uint8 — never JPEG, which would perturb the very pixel
  differences the model is being asked to judge. Crops are capped at the app's
  MAX_DIM=700, so ~1 MB worst case: a few ms on a wired LAN, against the 7.1 s
  (measured, Pi 4 / fp32 / 4 threads) that the same candidate costs locally.

FAILURE BEHAVIOUR
  Any network or server fault raises PairNetRemoteError. app20_onnx.py catches
  it, says so in the UI, and completes the inspection on the local SSIM
  pipeline — so a dead GPU box degrades the verdict quality visibly rather than
  stalling the line or silently swapping backends.
"""

import hashlib
import io

import numpy as np

try:
    import requests
except ImportError as _e:         # pragma: no cover - requests ships with Pi OS
    requests = None
    _REQUESTS_ERR = str(_e)


class PairNetRemoteError(RuntimeError):
    """Remote scoring failed; the caller should fall back, not retry forever."""


def _encode(arr, wire):
    """BGR uint8 -> bytes for the wire. Both forms are LOSSLESS, so the server
    scores exactly the array that went in; they differ only in bytes vs CPU.

    Measured here, 700x322 label crop, Pi 4 on 2.4 GHz Wi-Fi (~5 MB/s):
        raw   676 KB,  1 ms encode  -> ~156 ms total
        png   308 KB, 41 ms encode  -> ~122 ms total   <- and half the airtime
    So "png" is the default on Wi-Fi; on wired gigabit "raw" is clearly better
    (~8 ms vs ~44 ms), because there the 41 ms of PNG encoding dominates.
    """
    arr = np.ascontiguousarray(arr)
    if wire == "png":
        import cv2
        # Compression level 1: levels 3+ cost more Pi CPU than the saved bytes
        # are worth at this link speed (62 ms for a further 15 KB).
        ok, buf = cv2.imencode(".png", arr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if ok:
            return buf.tobytes()
        # fall through to raw rather than fail the inspection over a codec
    b = io.BytesIO()
    np.save(b, arr, allow_pickle=False)
    return b.getvalue()


class _Golden:
    """Opaque handle app20 stores in self.pairnet_golden. Carries the payload
    too, so score_pair() can transparently re-upload if the server restarted."""
    __slots__ = ("handle", "payload")

    def __init__(self, handle, payload):
        self.handle = handle
        self.payload = payload


class PairNetRemote:
    def __init__(self, url, threshold=0.5, wire="png", connect_timeout=3.0,
                 score_timeout=30.0, golden_timeout=120.0):
        self.threshold = float(threshold)
        self.wire = wire if wire in ("png", "raw") else "png"
        self.url = (url or "").rstrip("/")
        self.available = False
        self.reason = ""
        self.which = "remote"
        self.S = self.K = 0
        self.providers = []
        self._score_to = (connect_timeout, score_timeout)
        self._golden_to = (connect_timeout, golden_timeout)

        if requests is None:
            self.reason = f"python3-requests not installed ({_REQUESTS_ERR})"
            return
        if not self.url:
            self.reason = "no remote URL configured"
            return
        if "://" not in self.url:
            self.url = "http://" + self.url

        # One Session for every call: keep-alive removes a TCP handshake from
        # each candidate, which is most of the per-label network cost.
        self._s = requests.Session()
        try:
            r = self._s.get(self.url + "/health", timeout=(connect_timeout, 10.0))
            r.raise_for_status()
            info = r.json()
        except Exception as e:
            self.reason = f"no PairNet server at {self.url} ({type(e).__name__}: {e})"
            return

        self.which = f"remote/{info.get('which', '?')}"
        self.S = int(info.get("S", 0))
        self.K = int(info.get("K", 0))
        self.providers = info.get("providers", [])
        self.gpu = any("CUDA" in p or "Tensorrt" in p for p in self.providers)
        self.available = True

    # ------------------------------------------------------------------ helpers

    def _put_golden(self, g):
        try:
            r = self._s.put(f"{self.url}/golden/{g.handle}", data=g.payload,
                            headers={"Content-Type": "application/octet-stream"},
                            timeout=self._golden_to)
            r.raise_for_status()
        except Exception as e:
            raise PairNetRemoteError(
                f"golden upload to {self.url} failed ({type(e).__name__}: {e})") from e

    # ------------------------------------------------------- comparator surface

    def encode_golden(self, golden_bgr):
        """Encode the golden once, server-side. Returns the handle app20 caches."""
        payload = _encode(golden_bgr, self.wire)
        g = _Golden(hashlib.sha256(payload).hexdigest(), payload)
        try:
            # Cheap probe first: app20 drops its golden cache on every SETTINGS >
            # Apply, and re-sending a megabyte the server already holds is waste.
            r = self._s.get(f"{self.url}/golden/{g.handle}", timeout=self._score_to)
        except Exception as e:
            raise PairNetRemoteError(
                f"PairNet server {self.url} unreachable "
                f"({type(e).__name__}: {e})") from e
        if r.status_code != 200:
            self._put_golden(g)
        return g

    encode = encode_golden

    def score_pair(self, golden_cache, cand_bgr):
        """P(candidate is FAULTY) given a golden handle from encode_golden()."""
        g = golden_cache
        payload = _encode(cand_bgr, self.wire)
        for attempt in (1, 2):
            try:
                r = self._s.post(f"{self.url}/score", params={"handle": g.handle},
                                 data=payload,
                                 headers={"Content-Type": "application/octet-stream"},
                                 timeout=self._score_to)
            except requests.ConnectionError as e:
                if attempt == 1:
                    continue        # one cheap retry: a dropped keep-alive socket
                raise PairNetRemoteError(
                    f"PairNet server {self.url} unreachable "
                    f"({type(e).__name__}: {e})") from e
            except Exception as e:
                raise PairNetRemoteError(
                    f"PairNet scoring failed ({type(e).__name__}: {e})") from e

            if r.status_code == 409 and attempt == 1:
                self._put_golden(g)   # server restarted and forgot the golden
                continue
            if r.status_code != 200:
                raise PairNetRemoteError(
                    f"PairNet server returned HTTP {r.status_code}: {r.text[:200]}")
            try:
                return float(r.json()["prob"])
            except Exception as e:
                raise PairNetRemoteError(f"malformed server reply: {e}") from e

        raise PairNetRemoteError("PairNet server did not return a score")

    def score(self, golden_bgr, cand_bgr):
        return self.score_pair(self.encode_golden(golden_bgr), cand_bgr)

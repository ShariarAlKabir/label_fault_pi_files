#!/usr/bin/env bash
# Start app21 on the Raspberry Pi with the ConvNeXt PairNet comparator running
# on a GPU box across the LAN.  Run:  ./run_convnext_remote.sh
#
# Point PAIRNET_SERVER at the machine running pairnet_server.py. If that box is
# off or unreachable, the app still starts: it falls back to the Pi's own CPU
# backend, says so on the console and in SETTINGS > Compare, and you can fix the
# address in the UI without restarting.
cd "$(dirname "$0")" || exit 1

PAIRNET_SERVER="${PAIRNET_SERVER:-http://192.168.0.10:8888}"   # the 5090 (direct, same subnet; 8888 is already open in its firewall)

export LABEL_COMPARE_MODE=convnext            # judge with the trained model, not SSIM
export LABEL_PAIRNET_THRESHOLD=0.50           # P(faulty) >= this -> REJECT
export LABEL_PAIRNET_REMOTE_URL="$PAIRNET_SERVER"

echo "PairNet backbone -> $PAIRNET_SERVER"
if command -v curl >/dev/null && ! curl -fsS --max-time 3 "$PAIRNET_SERVER/health"; then
    echo
    echo "  !! no answer from $PAIRNET_SERVER — the app will start on the Pi's"
    echo "     own CPU backend (about 7 s per label instead of milliseconds)."
fi
echo

# The app's virtualenv: this is the one with picamera2, skimage, PIL and
# onnxruntime. Plain `python3` does NOT have them.
exec /home/buetfabric/label_test/venv/bin/python app21_onnx.py "$@"

#!/usr/bin/env bash
# Start app16 on the Raspberry Pi with the ConvNeXt PairNet comparator as the default.
# Double-click or run:  ./run_convnext.sh
cd "$(dirname "$0")" || exit 1

export LABEL_COMPARE_MODE=convnext     # use the trained model instead of SSIM
export LABEL_PAIRNET_THRESHOLD=0.50    # P(faulty) >= this -> REJECT. Lower = catch more, reject more.
# export LABEL_CROPPER_MODE=onnx       # default; needs best.onnx. Use "classical" only if you have no best.onnx.
# export LABEL_APP_MODE=detect         # default

python3 app16_onnx.py "$@"

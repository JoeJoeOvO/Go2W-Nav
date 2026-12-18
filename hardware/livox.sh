#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/connection.bash"
export OPENBLAS_NUM_THREADS=1
"$py" -IB -c 'import numpy, tkinter; from PIL import Image, ImageTk'
if [[ -z ${DISPLAY:-} ]]; then echo '请在电脑图形桌面新开的终端里运行。'; exit 1; fi
orin_ssh "timeout 28s python3 -IBu - $host $lidar" < orin_receive.py | "$py" -IB cloud_view.py "$lidar"

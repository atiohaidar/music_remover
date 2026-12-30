"""
Puts the phone extension together from mobile_extension/ and the engine files it shares with
chrome_extension/ (run setup_extension.py first, it fetches the libraries and models).

Usage: python tools/build_mobile.py <output dir>
Pack it with: chromium --pack-extension=<output dir> [--pack-extension-key=<key.pem>]
"""

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHARED = [
    "dsp.js", "worker.js", "processor.worklet.js", "video-delay.js",
    "lib/ort.all.min.js", "lib/ort-wasm-simd-threaded.jsep.mjs", "lib/ort-wasm-simd-threaded.jsep.wasm",
    "models/spleeter_vocal_mask.onnx", "models/dpdfnet2_live.onnx", "models/gtcrn_simple.onnx",
]

out = Path(sys.argv[1])
if out.exists():
    sys.exit(f"{out} already exists")
shutil.copytree(ROOT / "mobile_extension", out)
for name in SHARED:
    (out / name).parent.mkdir(exist_ok=True)
    shutil.copy2(ROOT / "chrome_extension" / name, out / name)
print(f"{out}: {sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) / 1e6:.0f} MB")

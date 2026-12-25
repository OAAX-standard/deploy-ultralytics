"""PROTOTYPE. Run a converted yolov8n on a DX-M1: python check.py libRuntimeLibrary.so yolov8n.deepx.dxnn

Prints the runtime's outputs, whether ONNX Runtime is loaded, and the IoU with every reference detection.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
from oaax import Runtime  # noqa: E402

from deploy_ultralytics.postprocess import decode  # noqa: E402
from deploy_ultralytics.preprocess import letterbox, to_input_tensor  # noqa: E402
from deploy_ultralytics.target import load_target  # noqa: E402

EXPECTED = (1, 84, 8400)


def iou(a, b):
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    both = max(width, 0) * max(height, 0)
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


library, model = sys.argv[1:3]
manifest = json.loads(Path(model).with_suffix(".manifest.json").read_text())
image = cv2.imread(str(ROOT / "fixtures/test-image.jpg"))
padded, mapping = letterbox(image, manifest["input_resolution"])
tensor = to_input_tensor(padded, load_target("deepx"))
print(f"input: {tensor.dtype} {tensor.shape}")

with Runtime(library) as runtime:
    print(f"runtime: {runtime.name} {runtime.version}")
    runtime.init({})
    model_id = runtime.load_model(model)
    outputs = [(t.name, t.data.copy()) for t in runtime.run(model_id, {manifest["input_name"]: tensor})]
    onnxruntime = sorted({line.split()[-1] for line in open("/proc/self/maps") if "libonnxruntime" in line})

print(f"ONNX Runtime loaded: {', '.join(onnxruntime) or 'NO'}")
for name, data in outputs:
    print(f"output: {name} {data.dtype} {data.shape}")
if len(outputs) != 1 or outputs[0][1].shape != EXPECTED:
    sys.exit(f"RESULT: OUTPUT DIFFERS, detect needs one {EXPECTED} output")

detections = decode(outputs[0][1], mapping, image.shape)
reference = json.loads((ROOT / "fixtures/test-image.yolov8n.json").read_text())["detections"]
lowest = 1.0
for expected in reference:
    same = [d for d in detections if d["class"] == expected["class"]]
    best = max(same, key=lambda d: iou(expected["box"], d["box"]), default=None)
    overlap = iou(expected["box"], best["box"]) if best else 0.0
    lowest = min(lowest, overlap)
    print(
        f"class {expected['class']}: IoU {overlap:.3f}, score {best['score'] if best else '-'} (reference {expected['score']})"
    )
print(f"RESULT: OUTPUT OK, lowest IoU {lowest:.3f}, {len(detections)} detections for {len(reference)} references")

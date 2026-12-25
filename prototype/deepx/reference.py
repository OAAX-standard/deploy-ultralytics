"""PROTOTYPE. What the exported FP32 model finds on other images, with ONNX Runtime on the CPU.

python reference.py MODEL.onnx IMAGES_DIR OUTPUT.json
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import onnxruntime  # noqa: E402

from deploy_ultralytics.postprocess import decode  # noqa: E402
from deploy_ultralytics.preprocess import letterbox, to_input_tensor  # noqa: E402
from deploy_ultralytics.target import load_target  # noqa: E402

model, images, output = map(Path, sys.argv[1:4])
manifest = json.loads(model.with_suffix(".manifest.json").read_text())
session = onnxruntime.InferenceSession(str(model), providers=["CPUExecutionProvider"])
target = load_target("cpu")
found = {}
for path in sorted(images.rglob("*.jpg")):
    image = cv2.imread(str(path))
    padded, mapping = letterbox(image, manifest["input_resolution"])
    result = session.run(None, {manifest["input_name"]: to_input_tensor(padded, target)})[0]
    found[path.name] = decode(result, mapping, image.shape)
output.write_text(json.dumps(found))
print(f"{len(found)} images, {sum(map(len, found.values()))} detections")

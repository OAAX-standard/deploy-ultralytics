"""PROTOTYPE. Run one converted variant on a DX-M1 and compare it with the FP32 model.

python compare.py libRuntimeLibrary.so VARIANT.dxnn MANIFEST.json REFERENCE.json IMAGES_DIR

Prints the IoU of every reference detection on the test image, then one SUMMARY line that also covers
the other images. There, only FP32 detections with a score of 0.4 or more count: weaker ones can fall
under the detection threshold of 0.25 and say little about the boxes.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from oaax import Runtime  # noqa: E402

from deploy_ultralytics.postprocess import decode  # noqa: E402
from deploy_ultralytics.preprocess import letterbox, to_input_tensor  # noqa: E402
from deploy_ultralytics.target import load_target  # noqa: E402

library, model, manifest_path, reference_path, images = sys.argv[1:6]
manifest = json.loads(Path(manifest_path).read_text())
target = load_target("deepx")
name = Path(model).stem


def iou(a, b):
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    both = max(width, 0) * max(height, 0)
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


def best(expected, detections):
    return max((iou(expected["box"], d["box"]) for d in detections if d["class"] == expected["class"]), default=0.0)


with Runtime(library) as runtime:
    runtime.init({})
    model_id = runtime.load_model(model)

    def detect(path):
        image = cv2.imread(str(path))
        padded, mapping = letterbox(image, manifest["input_resolution"])
        result = runtime.run(model_id, {manifest["input_name"]: to_input_tensor(padded, target)})
        return decode(result[0].data, mapping, image.shape)

    found = detect(ROOT / "fixtures/test-image.jpg")
    expected = json.loads((ROOT / "fixtures/test-image.yolov8n.json").read_text())["detections"]
    overlaps = [best(e, found) for e in expected]
    print(f"{name}: test image IoU " + " ".join(f"{o:.3f}" for o in overlaps) + f", {len(found)} detections")
    summary = f"SUMMARY {name:9} test image lowest {min(overlaps):.3f}"

    others = []
    reference = json.loads(Path(reference_path).read_text()) if Path(reference_path).is_file() else {}
    for path in sorted(Path(images).rglob("*.jpg")):
        strong = [e for e in reference.get(path.name, []) if e["score"] >= 0.4]
        if strong:
            found = detect(path)
            others += [best(e, found) for e in strong]

if others:
    o = np.array(others)
    summary += (
        f" | other images: {o.size} boxes, IoU>=0.9 {np.mean(o >= 0.9):.1%}, >=0.8 {np.mean(o >= 0.8):.1%}, "
        f"median {np.median(o):.3f}, 5th percentile {np.percentile(o, 5):.3f}, lost {np.sum(o < 0.5)}"
    )
print(summary)

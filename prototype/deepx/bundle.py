"""PROTOTYPE. Make the DEEPX bundle: python bundle.py MODEL.onnx CALIBRATION_DIR OUTPUT.zip"""

import json
import sys
import zipfile
from pathlib import Path
from string import Template

IMAGES = 100
SUFFIXES = {".jpg", ".jpeg", ".png"}

model, calibration, output = map(Path, sys.argv[1:4])
manifest = json.loads(model.with_suffix(".manifest.json").read_text())
height, width = manifest["input_resolution"]
template = Path(__file__).parents[2] / "src/deploy_ultralytics/targets/deepx/bundle/config.json.template"
config = Template(template.read_text()).substitute(input_name=manifest["input_name"], height=height, width=width)
json.loads(config)
print(config)

images = sorted(p for p in calibration.rglob("*") if p.is_file() and p.suffix.lower() in SUFFIXES)
print(f"{len(images)} images in the calibration archive; the bundle takes the first {IMAGES} by name")
assert len(images) >= IMAGES, "not enough calibration images"
with zipfile.ZipFile(output, "w") as bundle:
    bundle.write(model, model.name)
    bundle.writestr("config.json", config)
    for number, path in enumerate(images[:IMAGES]):
        bundle.write(path, f"calibration_images/{number:03d}{path.suffix}")
print(f"{output}: {output.stat().st_size / 1e6:.0f} MB")

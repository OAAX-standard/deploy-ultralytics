"""PROTOTYPE. Write the toolchain bundle of every calibration variant.

python variants.py MODEL.onnx CALIBRATION_DIR WORK_DIR -> WORK_DIR/<variant>/yolov8n.zip and config.json
"""

import copy
import json
import subprocess
import sys
import zipfile
from pathlib import Path

model, calibration, work = map(Path, sys.argv[1:4])
work.mkdir(parents=True, exist_ok=True)
base_zip = work / "base.zip"
subprocess.run([sys.executable, Path(__file__).with_name("bundle.py"), model, calibration, base_zip], check=True)
with zipfile.ZipFile(base_zip) as bundle:
    base = json.loads(bundle.read("config.json"))
    files = {name: bundle.read(name) for name in bundle.namelist() if name != "config.json"}
base_zip.unlink()


def with_scheme(name, samples):
    return {**base, "enhanced_scheme": {name: {"num_samples": samples}}}


# `detect` letterboxes with linear interpolation; DEEPX does not document the default of its loader.
linear = copy.deepcopy(base)
linear["default_loader"]["preprocessings"][0]["resize"]["interpolation"] = "LINEAR"

variants = {
    "baseline": base,
    "linear": linear,
    "minmax": {**base, "calibration_method": "minmax"},
    "iqr": {**base, "calibration_method": "iqr"},
    # The archive has 100 images; the DEEPX documentation shows 1024 samples, kept as a second try.
    "p3": with_scheme("DXQ-P3", 100),
    "p3-1024": with_scheme("DXQ-P3", 1024),
    "p4": with_scheme("DXQ-P4", 100),
    "p4-1024": with_scheme("DXQ-P4", 1024),
}
for name, config in variants.items():
    directory = work / name
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    with zipfile.ZipFile(directory / "yolov8n.zip", "w") as bundle:
        bundle.writestr("config.json", json.dumps(config))
        for file, data in files.items():
            bundle.writestr(file, data)
print("variants:", " ".join(variants))

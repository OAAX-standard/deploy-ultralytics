import json
import os
import subprocess
from pathlib import Path

import pytest
from helpers import AGREEMENT, CONVERTED_MODEL, STAND_IN_TARGET, TARGET, TARGET_NAME, run

from deploy_ultralytics import target
from deploy_ultralytics.detect import RUNTIME_ENV_VAR

# The folder of calibration images for a target that names them, as `fetch` prints it.
CALIBRATION_ENV_VAR = "DEPLOY_ULTRALYTICS_CALIBRATION"
# A model already converted for the target, for a computer without the toolchain; its manifest is beside it.
CONVERTED_MODEL_ENV_VAR = "DEPLOY_ULTRALYTICS_CONVERTED_MODEL"

# A toolchain stand-in: it "converts" its input by copying it to the output directory, so the
# converted model of a bundle target is the bundle the toolchain received.
STAND_IN_IMAGE = "deploy-ultralytics-test-toolchain:latest"
STAND_IN_DOCKERFILE = """\
FROM busybox:1.36
RUN mkdir -p /app/output
ENTRYPOINT ["cp"]
"""


@pytest.fixture(scope="session")
def source_models_dir(tmp_path_factory):
    """A working directory shared by all tests so Ultralytics downloads each model once."""
    return tmp_path_factory.mktemp("source-models")


@pytest.fixture(scope="session")
def runtime():
    path = os.environ.get(RUNTIME_ENV_VAR)
    if not path:
        pytest.skip(f"{RUNTIME_ENV_VAR} is not set: no runtime to run detect with")
    assert Path(path).is_file(), f"{RUNTIME_ENV_VAR}={path} is not a file"
    return Path(path)


@pytest.fixture(scope="session")
def exported_model(source_models_dir, tmp_path_factory):
    out = tmp_path_factory.mktemp("exported")
    result = run(source_models_dir, "export", "yolov8n", "--output", str(out))
    assert result.returncode == 0, result.stderr
    return out / "yolov8n.onnx"


@pytest.fixture(scope="session")
def toolchain_image():
    """The target's toolchain image, loaded by `deploy-ultralytics fetch <target>`."""
    image = TARGET.toolchain_image
    try:
        found = subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode == 0
    except FileNotFoundError:
        found = False
    if not found:
        pytest.skip(f"toolchain image {image} is not in Docker: run `deploy-ultralytics fetch {TARGET_NAME}`")
    return image


@pytest.fixture(scope="session")
def calibration_args():
    """The `convert` arguments for the calibration images, for a target that names them."""
    if TARGET.calibration is None:
        return []
    folder = os.environ.get(CALIBRATION_ENV_VAR)
    if not folder:
        pytest.skip(f"{CALIBRATION_ENV_VAR} is not set: no calibration images to convert with")
    assert Path(folder).is_dir(), f"{CALIBRATION_ENV_VAR}={folder} is not a folder"
    return ["--calibration", str(Path(folder).resolve())]


@pytest.fixture(scope="session")
def converted_model(request, tmp_path_factory):
    """The model converted for the target, the only model its runtime loads.

    A ready model is taken as it is. Otherwise the fixtures of the conversion are requested here,
    not as arguments, so that a ready model needs neither an export nor the toolchain.
    """
    ready = os.environ.get(CONVERTED_MODEL_ENV_VAR)
    if ready:
        assert Path(ready).is_file(), f"{CONVERTED_MODEL_ENV_VAR}={ready} is not a file"
        return Path(ready).resolve()
    exported_model = request.getfixturevalue("exported_model")
    request.getfixturevalue("toolchain_image")
    calibration_args = request.getfixturevalue("calibration_args")
    out = tmp_path_factory.mktemp("converted")
    args = ["--target", TARGET_NAME, "--output", str(out), *calibration_args]
    result = run(out, "convert", *args, str(exported_model))
    assert result.returncode == 0, result.stderr
    return out / CONVERTED_MODEL


@pytest.fixture(scope="session")
def stand_in_image():
    subprocess.run(["docker", "build", "--tag", STAND_IN_IMAGE, "-"], input=STAND_IN_DOCKERFILE.encode(), check=True)
    return STAND_IN_IMAGE


@pytest.fixture
def stand_in_bundle_dir(tmp_path, monkeypatch, stand_in_image):
    """The bundle directory of a temporary target whose toolchain is the stand-in; a test fills it."""
    targets_dir = tmp_path / "targets"
    bundle_dir = targets_dir / STAND_IN_TARGET / "bundle"
    bundle_dir.mkdir(parents=True)
    config = {
        "source": {"store_url": "https://example.invalid", "runtime": "unused", "toolchain": "unused"},
        "toolchain": {"image": stand_in_image, "input": "bundle", "converted_model_extension": "zip"},
    }
    (bundle_dir.parent / "target.json").write_text(json.dumps(config))
    monkeypatch.setattr(target, "TARGETS_DIR", targets_dir)
    return bundle_dir


def pytest_terminal_summary(terminalreporter):
    """Print how close the target's detections are to the reference detections; the test only compares to a threshold."""
    if not AGREEMENT:
        return
    terminalreporter.section(f"agreement with the reference detections: {TARGET_NAME}")
    for class_index, overlap, score_difference in AGREEMENT:
        score = "none" if score_difference is None else f"{score_difference:.3f}"
        terminalreporter.write_line(f"class {class_index}: IoU {overlap:.4f}, score difference {score}")
    terminalreporter.write_line(f"lowest IoU: {min(overlap for _, overlap, _ in AGREEMENT):.4f}")

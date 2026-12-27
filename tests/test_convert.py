import json
import subprocess
import zipfile

import pytest
from helpers import CONVERTED_MODEL, TARGET_NAME, run

from deploy_ultralytics import target
from deploy_ultralytics.cli import main

# A toolchain stand-in: it "converts" its input by copying it to the output directory, so the
# converted model of a bundle target is the bundle the toolchain received.
STAND_IN_IMAGE = "deploy-ultralytics-test-toolchain:latest"
STAND_IN_DOCKERFILE = """\
FROM busybox:1.36
RUN mkdir -p /app/output
ENTRYPOINT ["cp"]
"""
STAND_IN_TARGET = "stand-in"


def convert(tmp_path, model, out):
    return run(tmp_path, "convert", "--target", TARGET_NAME, "--output", str(out), str(model))


def write_manifest(model, resolution=640, without=None):
    """Write the model manifest next to `model`, without the key `without`."""
    manifest = {"input_name": "images", "input_resolution": [resolution, resolution], "class_names": ["person"]}
    manifest.pop(without, None)
    model.with_suffix(".manifest.json").write_text(json.dumps(manifest))


def convert_with_stand_in(tmp_path, resolution=640, without=None):
    """Run `convert` for the temporary target; returns its exit code and the path of the bundle it sent."""
    model = tmp_path / "model.onnx"
    model.write_bytes(b"the exported model")
    write_manifest(model, resolution, without)
    out = tmp_path / "converted"
    returncode = main(["convert", "--target", STAND_IN_TARGET, "--output", str(out), str(model)])
    return returncode, out / f"model.{STAND_IN_TARGET}.zip"


def test_convert_writes_the_converted_model_and_its_manifest(tmp_path, exported_model, toolchain_image):
    out = tmp_path / "converted"
    result = convert(tmp_path, exported_model, out)

    assert result.returncode == 0, result.stderr
    converted = out / CONVERTED_MODEL
    assert converted.stat().st_size > 0
    exported_manifest = exported_model.with_suffix(".manifest.json").read_text()
    assert (out / f"yolov8n.{TARGET_NAME}.manifest.json").read_text() == exported_manifest
    assert str(converted) in result.stdout


def test_convert_of_a_file_that_is_not_a_model_reports_the_toolchain_failure(tmp_path, toolchain_image):
    not_a_model = tmp_path / "broken.onnx"
    not_a_model.write_text("not an onnx file")
    not_a_model.with_suffix(".manifest.json").write_text("{}")

    result = convert(tmp_path, not_a_model, tmp_path / "converted")

    assert result.returncode != 0
    assert "toolchain" in result.stderr


def test_convert_of_a_model_without_its_manifest_says_to_export_it_first(tmp_path):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"")

    result = convert(tmp_path, model, tmp_path / "converted")

    assert result.returncode != 0
    assert "model.manifest.json" in result.stderr and "export" in result.stderr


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


@pytest.mark.parametrize("resolution", [640, 320])
def test_convert_fills_a_template_in_the_bundle_from_the_model_manifest(
    tmp_path, capsys, stand_in_bundle_dir, resolution
):
    (stand_in_bundle_dir / "config.json.template").write_text(
        '{"inputs": {"$input_name": [1, 3, $height, $width]}, "size": $height}'
    )
    static = b'{"kept": "$height"}\r\n'
    (stand_in_bundle_dir / "static.json").write_bytes(static)

    returncode, bundle_path = convert_with_stand_in(tmp_path, resolution)

    assert returncode == 0, capsys.readouterr().err
    with zipfile.ZipFile(bundle_path) as bundle:
        assert sorted(bundle.namelist()) == ["config.json", "model.onnx", "static.json"]
        assert json.loads(bundle.read("config.json")) == {
            "inputs": {"images": [1, 3, resolution, resolution]},
            "size": resolution,
        }
        assert bundle.read("static.json") == static
        assert bundle.read("model.onnx") == b"the exported model"


def test_convert_refuses_a_template_that_names_a_value_the_manifest_does_not_have(
    tmp_path, capsys, stand_in_bundle_dir
):
    (stand_in_bundle_dir / "config.json.template").write_text('{"mean": $mean}')

    returncode, bundle_path = convert_with_stand_in(tmp_path, 640)

    stderr = capsys.readouterr().err
    assert returncode != 0
    assert "config.json.template" in stderr and "$mean" in stderr
    assert not bundle_path.parent.exists()


@pytest.mark.parametrize("template", ['{"pattern": "^a$"}', '{"price": "$ 5"}'], ids=["at-the-end", "before-a-space"])
def test_convert_refuses_a_template_with_a_dollar_that_names_no_value(tmp_path, capsys, stand_in_bundle_dir, template):
    (stand_in_bundle_dir / "config.json.template").write_text(template)

    returncode, bundle_path = convert_with_stand_in(tmp_path)

    stderr = capsys.readouterr().err
    assert returncode != 0
    assert "config.json.template" in stderr and "'$$'" in stderr
    assert not bundle_path.parent.exists()


@pytest.mark.parametrize("key", ["input_name", "input_resolution"])
def test_convert_refuses_a_manifest_without_a_value_that_a_template_takes(tmp_path, capsys, stand_in_bundle_dir, key):
    (stand_in_bundle_dir / "config.json.template").write_text('{"size": $height}')

    returncode, bundle_path = convert_with_stand_in(tmp_path, without=key)

    stderr = capsys.readouterr().err
    assert returncode != 0
    assert f"model.manifest.json has no '{key}'" in stderr and "template" not in stderr
    assert not bundle_path.parent.exists()

import json
import zipfile

import pytest
from helpers import CONVERTED_MODEL, STAND_IN_TARGET, TARGET_NAME, run, update_stand_in_config

from deploy_ultralytics.cli import main


def convert(tmp_path, model, out, *args):
    return run(tmp_path, "convert", "--target", TARGET_NAME, "--output", str(out), str(model), *args)


def write_manifest(model, resolution=640, without=None):
    """Write the model manifest next to `model`, without the key `without`."""
    manifest = {"input_name": "images", "input_resolution": [resolution, resolution], "class_names": ["person"]}
    manifest.pop(without, None)
    model.with_suffix(".manifest.json").write_text(json.dumps(manifest))


def convert_with_stand_in(tmp_path, resolution=640, *args, without=None):
    """Run `convert` for the temporary target; returns its exit code and the path of the bundle it sent."""
    model = tmp_path / "model.onnx"
    model.write_bytes(b"the exported model")
    write_manifest(model, resolution, without)
    out = tmp_path / "converted"
    returncode = main(["convert", "--target", STAND_IN_TARGET, "--output", str(out), str(model), *args])
    return returncode, out / f"model.{STAND_IN_TARGET}.zip"


def need_calibration_images(bundle_dir, image_count):
    calibration = {"url": "https://example.invalid/images.tar.gz", "sha256": "unused", "image_count": image_count}
    update_stand_in_config(bundle_dir, calibration=calibration)


def image_folder(tmp_path, *names):
    """A folder of files, each with its own name as content."""
    folder = tmp_path / "images"
    folder.mkdir()
    for name in names:
        (folder / name).write_text(name)
    return folder


def test_convert_writes_the_converted_model_and_its_manifest(
    tmp_path, exported_model, toolchain_image, calibration_args
):
    out = tmp_path / "converted"
    result = convert(tmp_path, exported_model, out, *calibration_args)

    assert result.returncode == 0, result.stderr
    converted = out / CONVERTED_MODEL
    assert converted.stat().st_size > 0
    exported_manifest = exported_model.with_suffix(".manifest.json").read_text()
    assert (out / f"yolov8n.{TARGET_NAME}.manifest.json").read_text() == exported_manifest
    assert str(converted) in result.stdout


def test_convert_of_a_file_that_is_not_a_model_reports_the_toolchain_failure(
    tmp_path, toolchain_image, calibration_args
):
    not_a_model = tmp_path / "broken.onnx"
    not_a_model.write_text("not an onnx file")
    write_manifest(not_a_model)

    result = convert(tmp_path, not_a_model, tmp_path / "converted", *calibration_args)

    assert result.returncode != 0
    assert "the toolchain failed:" in result.stderr


def test_convert_of_a_model_without_its_manifest_says_to_export_it_first(tmp_path):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"")

    result = convert(tmp_path, model, tmp_path / "converted")

    assert result.returncode != 0
    assert "model.manifest.json" in result.stderr and "export" in result.stderr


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


def test_convert_puts_the_first_calibration_images_by_name_into_the_bundle(tmp_path, capsys, stand_in_bundle_dir):
    need_calibration_images(stand_in_bundle_dir, 3)
    folder = image_folder(tmp_path, "2.jpeg", "10.PNG", "1.jpg", "0.jpeg", "0-credits.csv", "0-LICENSE.txt")

    returncode, bundle_path = convert_with_stand_in(tmp_path, 640, "--calibration", str(folder))

    assert returncode == 0, capsys.readouterr().err
    with zipfile.ZipFile(bundle_path) as bundle:
        images = ["calibration_images/0.jpeg", "calibration_images/1.jpg", "calibration_images/10.PNG"]
        assert sorted(bundle.namelist()) == [*images, "model.onnx"]
        assert bundle.read("calibration_images/10.PNG") == b"10.PNG"


@pytest.mark.parametrize(
    "folder_argument, message",
    [
        (None, "pass --calibration"),
        ("no-such-folder", "no-such-folder is not a folder"),
        ("images", "holds 2 images"),
    ],
)
def test_convert_stops_without_enough_calibration_images(
    tmp_path, capsys, stand_in_bundle_dir, folder_argument, message
):
    need_calibration_images(stand_in_bundle_dir, 3)
    image_folder(tmp_path, "0.jpeg", "1.jpeg", "LICENSE.txt")
    args = ["--calibration", str(tmp_path / folder_argument)] if folder_argument else []

    returncode, bundle_path = convert_with_stand_in(tmp_path, 640, *args)

    stderr = capsys.readouterr().err
    assert returncode != 0
    assert message in stderr.replace(f"{tmp_path}/", "")
    assert not bundle_path.parent.exists()


def test_convert_fills_a_template_with_the_number_of_calibration_images(tmp_path, capsys, stand_in_bundle_dir):
    need_calibration_images(stand_in_bundle_dir, 3)
    (stand_in_bundle_dir / "config.json.template").write_text('{"calibration_num": $image_count}')
    folder = image_folder(tmp_path, "0.jpeg", "1.jpeg", "2.jpeg", "3.jpeg")

    returncode, bundle_path = convert_with_stand_in(tmp_path, 640, "--calibration", str(folder))

    assert returncode == 0, capsys.readouterr().err
    with zipfile.ZipFile(bundle_path) as bundle:
        assert json.loads(bundle.read("config.json")) == {"calibration_num": 3}


def test_convert_of_a_target_without_calibration_images_has_no_image_count_for_a_template(
    tmp_path, capsys, stand_in_bundle_dir
):
    (stand_in_bundle_dir / "config.json.template").write_text('{"calibration_num": $image_count}')

    returncode, bundle_path = convert_with_stand_in(tmp_path)

    stderr = capsys.readouterr().err
    assert returncode != 0
    assert "names $image_count" in stderr and "$input_name, $height, $width\n" in stderr
    assert not bundle_path.parent.exists()


def test_convert_refuses_calibration_images_for_a_target_that_does_not_use_them(tmp_path, capsys, stand_in_bundle_dir):
    folder = image_folder(tmp_path, "0.jpeg")

    returncode, bundle_path = convert_with_stand_in(tmp_path, 640, "--calibration", str(folder))

    stderr = capsys.readouterr().err
    assert returncode != 0
    assert "does not use calibration images" in stderr and "--calibration" in stderr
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

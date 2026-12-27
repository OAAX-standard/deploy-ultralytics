import io
import json
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path
from string import Template

from deploy_ultralytics.target import TargetConfig, is_image, load_target

CONTAINER_INPUT_DIR = "/app/input"
CONTAINER_OUTPUT_DIR = "/app/output"
BUNDLE_CALIBRATION_DIR = "calibration_images"


class ConvertError(Exception):
    pass


def convert_model(
    target_name: str, model_path: str | Path, output_dir: str | Path, calibration_dir: str | Path | None
) -> tuple[Path, Path]:
    """Run a target's toolchain on an exported model, or on a bundle of it if the target config asks for one.

    Writes `<model stem>.<target>.<extension>` and the model manifest as
    `<model stem>.<target>.manifest.json` into `output_dir` and returns their paths. The model
    and the toolchain's output are moved through `docker cp` rather than bind mounts, so the
    paths need not be visible to the Docker daemon.

    A target that names calibration images requires `calibration_dir`, and its bundle takes the
    first of the folder's images by name. Other targets refuse it.
    """
    target = load_target(target_name)
    model_path = Path(model_path)
    manifest_path = model_path.with_suffix(".manifest.json")
    if not manifest_path.is_file():
        raise ConvertError(f"no model manifest {manifest_path} next to the model: run export to write it")
    calibration_images = _calibration_images(target_name, target, calibration_dir)
    if _docker("image", "inspect", target.toolchain_image).returncode != 0:
        raise ConvertError(
            f"toolchain image {target.toolchain_image} is not in Docker: run `deploy-ultralytics fetch {target_name}`"
        )

    if target.toolchain_input == "bundle":
        input_name, input_data = (
            f"{model_path.stem}.zip",
            _bundle(model_path, manifest_path, target.bundle_dir, calibration_images),
        )
    else:
        input_name, input_data = model_path.name, model_path.read_bytes()
    produced = _run_toolchain(target.toolchain_image, input_name, input_data)
    candidates = [name for name in produced if name.endswith(f".{target.converted_model_extension}")]
    if len(candidates) != 1:
        raise ConvertError(
            f"the toolchain wrote {sorted(produced)}; expected exactly one .{target.converted_model_extension} file"
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{model_path.stem}.{target_name}"
    converted_path = output_dir / f"{stem}.{target.converted_model_extension}"
    converted_path.write_bytes(produced[candidates[0]])
    shutil.copyfile(manifest_path, output_dir / f"{stem}.manifest.json")
    return converted_path, output_dir / f"{stem}.manifest.json"


def _calibration_images(target_name: str, target: TargetConfig, folder: str | Path | None) -> list[Path]:
    """The images of `folder` that the conversion uses; empty for a target that uses none."""
    if target.calibration is None:
        if folder is not None:
            raise ConvertError(f"target {target_name} does not use calibration images: remove --calibration")
        return []
    count = target.calibration.image_count
    if folder is None:
        raise ConvertError(
            f"target {target_name} needs {count} calibration images: pass --calibration <folder>, "
            f"with the folder that `deploy-ultralytics fetch {target_name}` prints or with your own images"
        )
    folder = Path(folder)
    if not folder.is_dir():
        raise ConvertError(f"{folder} is not a folder: pass the folder of calibration images to --calibration")
    images = sorted(path for path in folder.iterdir() if is_image(path))
    if len(images) < count:
        raise ConvertError(
            f"{folder} holds {len(images)} images, but target {target_name} needs {count}: add images to it"
        )
    return images[:count]


def _run_toolchain(image: str, input_name: str, input_data: bytes) -> dict[str, bytes]:
    """Return the files the toolchain wrote to its output directory, by name."""
    created = _docker("create", image, f"{CONTAINER_INPUT_DIR}/{input_name}", CONTAINER_OUTPUT_DIR)
    if created.returncode != 0:
        raise ConvertError(f"cannot create a container from {image}: {_text(created.stderr)}")
    container = _text(created.stdout)
    try:
        _docker_checked(
            "cp",
            "-",
            f"{container}:/app",
            stdin=_input_tar(input_name, input_data),
            failure=f"cannot copy {input_name} in",
        )
        started = _docker("start", "--attach", container)
        if started.returncode != 0:
            raise ConvertError(f"the toolchain failed:\n{_text(started.stdout + started.stderr)}")
        archive = _docker_checked(
            "cp", f"{container}:{CONTAINER_OUTPUT_DIR}", "-", failure="cannot copy the output out"
        )
        return _tar_files(archive.stdout)
    finally:
        _docker("rm", "--force", container)


def _bundle(model_path: Path, manifest_path: Path, bundle_dir: Path, calibration_images: list[Path]) -> bytes:
    """A zip of the exported model under its own name, the files of the target's bundle directory and
    the calibration images in `calibration_images/`.

    A `<name>.template` file goes in as `<name>`, filled from the model manifest.
    """
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.write(model_path, model_path.name)
        for path in sorted(bundle_dir.iterdir()):
            if path.suffix == ".template":
                bundle.writestr(path.stem, _fill_template(path, manifest_path, len(calibration_images)))
            else:
                bundle.write(path, path.name)
        for image in calibration_images:
            bundle.write(image, f"{BUNDLE_CALIBRATION_DIR}/{image.name}")
    return buffer.getvalue()


def _fill_template(template_path: Path, manifest_path: Path, image_count: int) -> str:
    manifest = json.loads(manifest_path.read_text())
    try:
        input_name = manifest["input_name"]
        height, width = manifest["input_resolution"]
    except KeyError as error:
        raise ConvertError(
            f"model manifest {manifest_path} has no '{error.args[0]}': run export to write it"
        ) from error
    values = {"input_name": input_name, "height": height, "width": width}
    # A target without calibration images puts none in the bundle.
    if image_count:
        values["image_count"] = image_count
    try:
        return Template(template_path.read_text()).substitute(values)
    except KeyError as error:
        raise ConvertError(
            f"template {template_path} names ${error.args[0]}, which this target has no value for: "
            f"its templates can name {', '.join(f'${name}' for name in values)}"
        ) from error
    except ValueError as error:
        raise ConvertError(
            f"template {template_path} has a '$' that names no value: write a literal '$' as '$$'. {error}"
        ) from error


def _input_tar(name: str, data: bytes) -> bytes:
    """A tar of `input/<name>`; the directory is world-writable because the toolchain writes next to its input."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        directory = tarfile.TarInfo("input")
        directory.type = tarfile.DIRTYPE
        directory.mode = 0o777
        tar.addfile(directory)
        file = tarfile.TarInfo(f"input/{name}")
        file.size = len(data)
        file.mode = 0o644
        tar.addfile(file, io.BytesIO(data))
    return buffer.getvalue()


def _tar_files(data: bytes) -> dict[str, bytes]:
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        return {
            Path(member.name).name: tar.extractfile(member).read() for member in tar.getmembers() if member.isfile()
        }


def _docker(*args: str, stdin: bytes | None = None) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(["docker", *args], input=stdin, capture_output=True)


def _docker_checked(*args: str, stdin: bytes | None = None, failure: str) -> subprocess.CompletedProcess[bytes]:
    result = _docker(*args, stdin=stdin)
    if result.returncode != 0:
        raise ConvertError(f"{failure}: {_text(result.stderr)}")
    return result


def _text(output: bytes) -> str:
    return output.decode(errors="replace").strip()

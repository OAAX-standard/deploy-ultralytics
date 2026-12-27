import hashlib
import io
import json
import os
import platform
import subprocess
import tarfile
import threading
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from helpers import STAND_IN_TARGET, TARGET, TARGET_NAME, run, update_stand_in_config

from deploy_ultralytics.cli import main
from deploy_ultralytics.fetch import ARTIFACTS_ENV_VAR

RUNTIME_ARCHIVE = {
    "lib/libRuntimeLibrary.so": b"not really a shared library",
    "lib/libdependency.so": b"a library the runtime needs",
}

# The name a temporary target config gives the toolchain image, and the tags a vendor gave it.
CONFIGURED_IMAGE = "oaax-fetch-test-toolchain:0.0.0"
VERSION_TAG = "oaax-fetch-test-vendor:2.1.1"
LATEST_TAG = "oaax-fetch-test-vendor:latest"
OTHER_TAG = "oaax-fetch-test-other:latest"
# `docker` that loads an image and then cannot inspect it.
DOCKER_WITHOUT_INSPECT = """\
#!/bin/sh
if [ "$1" = load ]; then
    echo "Loaded image: vendor:latest"
else
    echo "the daemon went away" >&2
    exit 1
fi
"""


@pytest.fixture
def artifacts(tmp_path):
    """A local stand-in for the OAAX release artifact store, with the target's runtime only.

    The runtime archive keeps the runtime in a subdirectory, next to a library it depends on.
    """
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        pytest.skip("the local artifact layout in this test is for the Linux x86_64 runtime")
    store = tmp_path / "store"
    archive = store / TARGET.runtime_store_path
    archive.parent.mkdir(parents=True)
    _write_tar(archive, {f"./{name}": content for name, content in RUNTIME_ARCHIVE.items()})
    return store


def with_store(store):
    return {**os.environ, ARTIFACTS_ENV_VAR: str(store)}


CALIBRATION_ARCHIVE = {
    "calibration_dataset/0.jpeg": b"the first image",
    "calibration_dataset/1.jpeg": b"the second image",
    "calibration_dataset/LICENSE.txt": b"not an image",
}
CALIBRATION_PATH = "dataset/calibration_dataset.tar.gz"
VALID_CALIBRATION = {"url": "https://example.invalid/images.tar.gz", "sha256": "unused", "image_count": 2}


@pytest.fixture
def calibration_target(artifacts, stand_in_bundle_dir):
    """A temporary target that names calibration images, with its archives in the local store.

    Its config takes everything from the store directory; returns that directory and the config writer.
    """
    archive = artifacts / CALIBRATION_PATH
    archive.parent.mkdir()
    _write_tar(archive, CALIBRATION_ARCHIVE)
    image = json.loads((stand_in_bundle_dir.parent / "target.json").read_text())["toolchain"]["image"]
    with (artifacts / "toolchain.tar").open("wb") as out:
        subprocess.run(["docker", "save", image], stdout=out, check=True)

    archive_sha256 = hashlib.sha256(archive.read_bytes()).hexdigest()

    def configure(url, sha256=archive_sha256):
        update_stand_in_config(
            stand_in_bundle_dir,
            source={"store_url": str(artifacts), "runtime": TARGET.runtime_store_path, "toolchain": "toolchain.tar"},
            calibration={"url": url, "sha256": sha256, "image_count": 2},
        )

    return artifacts, configure


def fetch_stand_in(tmp_path, *args):
    return main(["fetch", STAND_IN_TARGET, "--output", str(tmp_path / "out"), *args])


@pytest.fixture
def stand_in_images(monkeypatch, artifacts, stand_in_bundle_dir):
    """Small images in place of a toolchain, and a temporary target that names its image `CONFIGURED_IMAGE`,
    so that fetch leaves the developer's toolchain image alone.

    Returns a function that puts a toolchain archive of the given images in the store, each image
    given as the list of its tags, removes them from Docker and returns their image IDs.
    """
    update_stand_in_config(
        stand_in_bundle_dir,
        source={
            "store_url": "https://example.invalid",
            "runtime": TARGET.runtime_store_path,
            "toolchain": TARGET.toolchain_store_path,
        },
        toolchain={"image": CONFIGURED_IMAGE, "input": "bundle", "converted_model_extension": "zip"},
    )
    monkeypatch.setenv(ARTIFACTS_ENV_VAR, str(artifacts))
    created = []

    def save(*images):
        ids, references = [], []
        for number, tags in enumerate(images):
            content = io.BytesIO()
            with tarfile.open(fileobj=content, mode="w") as tar:
                info = tarfile.TarInfo(f"image-{number}")
                tar.addfile(info, io.BytesIO())
            imported = subprocess.run(
                ["docker", "import", "-"], input=content.getvalue(), capture_output=True, check=True
            )
            image_id = imported.stdout.decode().strip()
            ids.append(image_id)
            created.append(image_id)
            for tag in tags:
                subprocess.run(["docker", "tag", image_id, tag], check=True)
                created.append(tag)
            references += tags or [image_id]
        archive = artifacts / TARGET.toolchain_store_path
        archive.parent.mkdir(parents=True)
        subprocess.run(["docker", "save", "--output", str(archive), *references], check=True)
        subprocess.run(["docker", "rmi", "--force", *ids], capture_output=True, check=True)
        return ids

    yield save
    for reference in [CONFIGURED_IMAGE, *reversed(created)]:
        subprocess.run(["docker", "rmi", reference], capture_output=True)


def test_fetch_places_the_runtime_and_tags_the_loaded_toolchain_image(tmp_path, artifacts, toolchain_image):
    # The archive carries the image under the vendor's own tag, not the name in the target config.
    vendor_tag = "oaax-fetch-test-vendor:latest"
    image_archive = artifacts / TARGET.toolchain_store_path
    image_archive.parent.mkdir(parents=True)
    subprocess.run(["docker", "tag", toolchain_image, vendor_tag], check=True)
    with image_archive.open("wb") as out:
        subprocess.run(["docker", "save", vendor_tag], stdout=out, check=True)
    # Untag the image so fetch has to load it, but keep its layers under a second tag so the
    # developer's image comes back whatever fetch does.
    backup = f"{toolchain_image}-fetch-test"
    subprocess.run(["docker", "tag", toolchain_image, backup], check=True)
    subprocess.run(["docker", "rmi", toolchain_image, vendor_tag], check=True, capture_output=True)
    try:
        result = run(tmp_path, "fetch", TARGET_NAME, "--output", str(tmp_path / "out"), env=with_store(artifacts))
        loaded = subprocess.run(["docker", "image", "inspect", toolchain_image], capture_output=True)
    finally:
        subprocess.run(["docker", "tag", backup, toolchain_image], check=True)
        subprocess.run(["docker", "rmi", backup], check=True, capture_output=True)
        subprocess.run(["docker", "rmi", vendor_tag], capture_output=True)

    assert result.returncode == 0, result.stderr
    placed = _assert_runtime_placed(tmp_path)
    assert str(placed / "lib" / "libRuntimeLibrary.so") in result.stdout
    assert loaded.returncode == 0


def test_fetch_runtime_only_needs_no_docker_and_no_toolchain_archive(tmp_path, artifacts):
    # A PATH with no `docker` in it; the store of this test holds the runtime archive only.
    env = {**with_store(artifacts), "PATH": str(tmp_path / "no-commands")}

    result = run(tmp_path, "fetch", TARGET_NAME, "--runtime-only", "--output", str(tmp_path / "out"), env=env)

    assert result.returncode == 0, result.stderr
    library = _assert_runtime_placed(tmp_path) / "lib" / "libRuntimeLibrary.so"
    assert f"runtime: {library}" in result.stdout
    assert f"DEPLOY_ULTRALYTICS_RUNTIME={library}" in result.stdout
    assert "toolchain" not in result.stdout


def test_fetch_places_the_calibration_images_and_prints_their_path(tmp_path, capsys, monkeypatch, calibration_target):
    store, configure = calibration_target
    monkeypatch.delenv(ARTIFACTS_ENV_VAR, raising=False)

    with _store_that_cuts_the_first_response_short(store) as url:
        configure(f"{url}/{CALIBRATION_PATH}")
        returncode = fetch_stand_in(tmp_path)

    output = capsys.readouterr()
    assert returncode == 0, output.err
    images = tmp_path / "out" / "calibration" / STAND_IN_TARGET / "calibration_dataset"
    assert f"calibration images: {images}\n" in output.out
    assert (images / "0.jpeg").read_bytes() == b"the first image"


def test_fetch_takes_the_calibration_archive_from_another_store_at_the_path_of_its_url(
    tmp_path, capsys, monkeypatch, calibration_target
):
    store, configure = calibration_target
    configure(f"https://example.invalid/{CALIBRATION_PATH}")
    monkeypatch.setenv(ARTIFACTS_ENV_VAR, str(store))

    returncode = fetch_stand_in(tmp_path)

    assert returncode == 0, capsys.readouterr().err
    assert (tmp_path / "out" / "calibration" / STAND_IN_TARGET / "calibration_dataset" / "1.jpeg").is_file()


def test_fetch_refuses_a_calibration_archive_with_another_sha256(tmp_path, capsys, monkeypatch, calibration_target):
    store, configure = calibration_target
    configure(f"https://example.invalid/{CALIBRATION_PATH}", sha256="0" * 64)
    monkeypatch.setenv(ARTIFACTS_ENV_VAR, str(store))

    returncode = fetch_stand_in(tmp_path)

    stderr = capsys.readouterr().err
    assert returncode != 0
    assert CALIBRATION_PATH in stderr and "sha256" in stderr and "0" * 64 in stderr
    assert not (tmp_path / "out" / "calibration").exists()


def test_fetch_replaces_the_calibration_images_of_an_earlier_fetch(tmp_path, capsys, monkeypatch, calibration_target):
    store, configure = calibration_target
    monkeypatch.setenv(ARTIFACTS_ENV_VAR, str(store))
    configure(f"https://example.invalid/{CALIBRATION_PATH}")
    assert fetch_stand_in(tmp_path) == 0, capsys.readouterr().err
    # The vendor publishes a new archive, and the target config names its sha256.
    archive = store / CALIBRATION_PATH
    _write_tar(archive, {"new_dataset/2.jpeg": b"a new image"})
    configure(f"https://example.invalid/{CALIBRATION_PATH}", sha256=hashlib.sha256(archive.read_bytes()).hexdigest())

    returncode = fetch_stand_in(tmp_path)

    assert returncode == 0, capsys.readouterr().err
    folder = tmp_path / "out" / "calibration" / STAND_IN_TARGET
    assert [path.relative_to(folder).as_posix() for path in sorted(folder.rglob("*.jpeg"))] == ["new_dataset/2.jpeg"]


def test_fetch_that_refuses_an_archive_leaves_no_images_of_an_earlier_fetch(
    tmp_path, capsys, monkeypatch, calibration_target
):
    store, configure = calibration_target
    monkeypatch.setenv(ARTIFACTS_ENV_VAR, str(store))
    configure(f"https://example.invalid/{CALIBRATION_PATH}")
    assert fetch_stand_in(tmp_path) == 0, capsys.readouterr().err
    configure(f"https://example.invalid/{CALIBRATION_PATH}", sha256="0" * 64)

    returncode = fetch_stand_in(tmp_path)

    assert returncode != 0
    assert not (tmp_path / "out" / "calibration" / STAND_IN_TARGET).exists()


@pytest.mark.parametrize(
    "calibration, message",
    [
        ({"url": "https://example.invalid/images.tar.gz"}, "calibration has no 'sha256'"),
        ({**VALID_CALIBRATION, "images": 2}, "calibration has the unknown key 'images'"),
        ({**VALID_CALIBRATION, "image_count": 0}, "calibration image_count is 0"),
        ({**VALID_CALIBRATION, "image_count": -1}, "calibration image_count is -1"),
        ({**VALID_CALIBRATION, "image_count": "2"}, "calibration image_count is '2'"),
    ],
    ids=["missing", "extra", "zero", "negative", "text"],
)
def test_fetch_refuses_a_target_config_with_a_wrong_calibration(
    tmp_path, capsys, stand_in_bundle_dir, calibration, message
):
    update_stand_in_config(stand_in_bundle_dir, calibration=calibration)

    returncode = fetch_stand_in(tmp_path)

    stderr = capsys.readouterr().err
    assert returncode != 0
    assert "target.json" in stderr and message in stderr


def test_fetch_refuses_calibration_images_for_a_toolchain_that_takes_no_bundle(tmp_path, capsys, stand_in_bundle_dir):
    toolchain = {"image": "unused", "input": "model", "converted_model_extension": "onnx"}
    update_stand_in_config(stand_in_bundle_dir, toolchain=toolchain, calibration=VALID_CALIBRATION)

    returncode = fetch_stand_in(tmp_path)

    stderr = capsys.readouterr().err
    assert returncode != 0
    assert "calibration images need toolchain input 'bundle'" in stderr


def test_fetch_runtime_only_downloads_no_calibration_images(tmp_path, capsys, monkeypatch, calibration_target):
    store, configure = calibration_target
    configure(f"https://example.invalid/{CALIBRATION_PATH}")
    (store / CALIBRATION_PATH).unlink()
    monkeypatch.setenv(ARTIFACTS_ENV_VAR, str(store))

    returncode = fetch_stand_in(tmp_path, "--runtime-only")

    output = capsys.readouterr()
    assert returncode == 0, output.err
    assert "calibration" not in output.out
    assert not (tmp_path / "out" / "calibration").exists()


@pytest.mark.parametrize("tags", [[], [VERSION_TAG], [VERSION_TAG, LATEST_TAG]], ids=["untagged", "one", "two"])
def test_fetch_names_the_one_image_of_an_archive_whatever_its_tags(tmp_path, stand_in_images, capsys, tags):
    [image_id] = stand_in_images(tags)

    returncode = fetch_stand_in(tmp_path)

    assert returncode == 0, capsys.readouterr().err
    named = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", CONFIGURED_IMAGE], capture_output=True, text=True
    )
    assert named.stdout.strip() == image_id


def test_fetch_refuses_an_archive_with_two_images(tmp_path, stand_in_images, capsys):
    stand_in_images([VERSION_TAG, LATEST_TAG], [OTHER_TAG])

    returncode = fetch_stand_in(tmp_path)

    assert returncode != 0
    assert "holds 2 images" in capsys.readouterr().err
    assert subprocess.run(["docker", "image", "inspect", CONFIGURED_IMAGE], capture_output=True).returncode != 0


def test_fetch_reports_a_docker_failure_after_the_load(tmp_path, artifacts):
    archive = artifacts / TARGET.toolchain_store_path
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"a toolchain archive")
    commands = tmp_path / "commands"
    commands.mkdir()
    (commands / "docker").write_text(DOCKER_WITHOUT_INSPECT)
    (commands / "docker").chmod(0o755)
    env = {**with_store(artifacts), "PATH": str(commands)}

    result = run(tmp_path, "fetch", TARGET_NAME, "--output", str(tmp_path / "out"), env=env)

    assert result.returncode == 1
    assert result.stderr.startswith("deploy-ultralytics fetch: ")
    assert "cannot inspect the image vendor:latest" in result.stderr and "the daemon went away" in result.stderr


def test_fetch_names_the_missing_artifact(tmp_path, artifacts):
    result = run(tmp_path, "fetch", TARGET_NAME, "--output", str(tmp_path / "out"), env=with_store(artifacts))

    assert result.returncode != 0
    assert TARGET.toolchain_store_path in result.stderr
    assert ARTIFACTS_ENV_VAR in result.stderr


def test_fetch_resumes_a_download_the_store_cuts_short(tmp_path, artifacts):
    with _store_that_cuts_the_first_response_short(artifacts) as url:
        result = run(tmp_path, "fetch", TARGET_NAME, "--output", str(tmp_path / "out"), env=with_store(url))

    # This store has no toolchain archive: fetch gets that far only if it got the whole runtime.
    assert TARGET.toolchain_store_path in result.stderr
    _assert_runtime_placed(tmp_path)


def test_fetch_refuses_a_resume_the_store_answers_from_the_start(tmp_path, artifacts):
    with _store_that_cuts_the_first_response_short(artifacts, honours_range=False) as url:
        result = run(tmp_path, "fetch", TARGET_NAME, "--output", str(tmp_path / "out"), env=with_store(url))

    assert result.returncode != 0
    assert "ignored the range request" in result.stderr


def test_fetch_of_an_unknown_target_lists_the_known_ones(tmp_path):
    result = run(tmp_path, "fetch", "no-such-target")

    assert result.returncode != 0
    assert "unknown target 'no-such-target'" in result.stderr
    assert "cpu" in result.stderr


class _CutShortHandler(SimpleHTTPRequestHandler):
    """Serves the store, but ends the first response for each file after half of its bytes. A store
    that does not honour ranges answers a range request with the whole file."""

    def do_GET(self):
        path = Path(self.translate_path(self.path))
        if not path.is_file():
            self.send_error(404)
            return
        data = path.read_bytes()
        start = 0
        if "Range" in self.headers and self.server.honours_range:
            start = int(self.headers["Range"].removeprefix("bytes=").rstrip("-"))
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(data) - start))
        self.end_headers()
        if path in self.server.cut:
            self.wfile.write(data[start:])
        else:
            self.server.cut.add(path)
            self.wfile.write(data[start : len(data) // 2])
        self.close_connection = True

    def log_message(self, *args):
        pass


@contextmanager
def _store_that_cuts_the_first_response_short(store, honours_range=True):
    handler = partial(_CutShortHandler, directory=str(store))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        server.cut = set()
        server.honours_range = honours_range
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


def _write_tar(path, files):
    with tarfile.open(path, "w:gz") as tar:
        for name, content in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))


def _assert_runtime_placed(tmp_path):
    """Every file of the runtime archive is under the target's runtime directory; returns that directory."""
    placed = tmp_path / "out" / "runtimes" / TARGET_NAME
    for name, content in RUNTIME_ARCHIVE.items():
        assert (placed / name).read_bytes() == content
    return placed

import hashlib
import os
import platform
import shutil
import subprocess
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import IO

from deploy_ultralytics.target import Calibration, is_image, load_target

ARTIFACTS_ENV_VAR = "DEPLOY_ULTRALYTICS_ARTIFACTS"
RUNTIME_FILE_NAME = "libRuntimeLibrary.so"

RUNTIME_ARCHITECTURE = "x86_64"

# How many times a download resumes after the store ends a response before its Content-Length.
RESUME_ATTEMPTS = 5


class FetchError(Exception):
    pass


def fetch_target(target_name: str, output_dir: str | Path, runtime_only: bool) -> tuple[Path, Path | None]:
    """Download a target's runtime, calibration images and toolchain image.

    The runtime and the toolchain image come from the OAAX release artifact store, the calibration
    images from the URL in the target config. The runtime is placed in
    `<output_dir>/runtimes/<target>/`, the calibration images in `<output_dir>/calibration/<target>/`,
    and the toolchain image is loaded into Docker. `runtime_only` stops after the runtime.
    `DEPLOY_ULTRALYTICS_ARTIFACTS` replaces the store, and the server of the calibration URL, with a
    local directory or a URL that holds the archives at the same paths. Returns the path of the
    runtime, and the folder of the calibration images if the target has them.
    """
    target = load_target(target_name)
    if (platform.system(), platform.machine()) != ("Linux", RUNTIME_ARCHITECTURE):
        raise FetchError("OAAX runtimes are only available for Linux on x86_64")
    store = os.environ.get(ARTIFACTS_ENV_VAR) or target.store_url
    library = _place_runtime(store, target.runtime_store_path, Path(output_dir) / "runtimes" / target_name)
    images = None
    if not runtime_only:
        # The small download goes first: a wrong calibration archive stops fetch before the toolchain.
        if target.calibration:
            images = _place_calibration(target.calibration, Path(output_dir) / "calibration" / target_name)
        _load_toolchain(store, target.toolchain_store_path, target.toolchain_image)
    return library, images


def _place_runtime(store: str, path: str, directory: Path) -> Path:
    """Extract the whole runtime archive, so the runtime finds the libraries shipped beside it."""
    with _download(store, path) as archive:
        directory.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive.name) as tar:
            tar.extractall(directory, filter="data")
    libraries = list(directory.rglob(RUNTIME_FILE_NAME))
    if len(libraries) != 1:
        raise FetchError(f"{path} does not hold exactly one {RUNTIME_FILE_NAME}")
    libraries[0].chmod(0o755)
    return libraries[0]


def _place_calibration(calibration: Calibration, directory: Path) -> Path:
    """Extract the calibration archive if it has the expected sha256; returns the folder of its images."""
    url = urllib.parse.urlsplit(calibration.url)
    store = os.environ.get(ARTIFACTS_ENV_VAR) or f"{url.scheme}://{url.netloc}"
    path = url.path.lstrip("/")
    # Images of an earlier archive must neither mix with these nor stay when this fetch fails.
    if directory.exists():
        shutil.rmtree(directory)
    with _download(store, path) as archive:
        sha256 = hashlib.sha256(archive.read()).hexdigest()
        if sha256 != calibration.sha256:
            raise FetchError(
                f"{path} from {store} has sha256 {sha256}, but the target config expects {calibration.sha256}: "
                "the archive is damaged or it changed"
            )
        directory.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive.name) as tar:
            tar.extractall(directory, filter="data")
    folders = {file.parent for file in directory.rglob("*") if is_image(file)}
    if len(folders) != 1:
        raise FetchError(f"{path} does not hold its images in exactly one folder")
    return folders.pop()


def _load_toolchain(store: str, path: str, image: str) -> None:
    """Load the toolchain image and tag it with the target config's name, whatever tag the vendor gave it."""
    with _download(store, path) as archive:
        loaded = subprocess.run(["docker", "load"], stdin=archive, capture_output=True, text=True)
    if loaded.returncode != 0:
        raise FetchError(f"docker load of {path} failed: {loaded.stderr.strip()}")
    # `docker load` prints "Loaded image: <name>", or "Loaded image ID: <id>" for an untagged image.
    names = [line.split(": ", 1)[1] for line in loaded.stdout.splitlines() if line.startswith("Loaded image")]
    # An image saved under several tags is printed once for each tag: count image IDs, not names.
    image_ids = {_image_id(name) for name in names}
    if len(image_ids) != 1:
        raise FetchError(f"{path} holds {len(image_ids)} images; expected the one toolchain image")
    tagged = subprocess.run(["docker", "tag", names[0], image], capture_output=True, text=True)
    if tagged.returncode != 0:
        raise FetchError(f"cannot tag the image from {path} as {image}: {tagged.stderr.strip()}")


def _image_id(name: str) -> str:
    inspected = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", name], capture_output=True, text=True
    )
    if inspected.returncode != 0:
        raise FetchError(f"cannot inspect the image {name}: {inspected.stderr.strip()}")
    return inspected.stdout.strip()


def _download(store: str, path: str) -> IO[bytes]:
    """Return a temporary file holding `path` under `store`, a local directory or an URL."""
    source = f"{store.rstrip('/')}/{path}"
    destination = tempfile.NamedTemporaryFile()
    try:
        if store.startswith(("http://", "https://")):
            _download_url(source, destination)
        else:
            with open(Path(store) / path, "rb") as local:
                shutil.copyfileobj(local, destination)
    except (urllib.error.URLError, OSError) as error:
        destination.close()
        raise FetchError(
            f"cannot get {source}: {error}; to use another store, "
            f"point {ARTIFACTS_ENV_VAR} at a local directory or URL holding {path}"
        ) from error
    destination.flush()
    destination.seek(0)
    return destination


def _download_url(url: str, destination: IO[bytes]) -> None:
    """Copy `url` into `destination`. The store can end a response early without an error, so a
    download shorter than its Content-Length resumes with a range request."""
    with urllib.request.urlopen(url) as response:
        size = response.length
        shutil.copyfileobj(response, destination)
    for _ in range(RESUME_ATTEMPTS):
        if size is None or destination.tell() >= size:
            return
        request = urllib.request.Request(url, headers={"Range": f"bytes={destination.tell()}-"})
        with urllib.request.urlopen(request) as response:
            if response.status != 206:
                raise OSError(f"the store ignored the range request and answered {response.status}")
            shutil.copyfileobj(response, destination)
    if destination.tell() < size:
        raise OSError(f"the store ended the download at {destination.tell()} of {size} bytes")

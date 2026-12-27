import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Literal, get_args

TARGETS_DIR = Path(__file__).parent / "targets"

# What the exported model itself takes as input, and the threshold for matching reference detections.
DEFAULT_ELEMENT_TYPE = "float32"
DEFAULT_LAYOUT = "NCHW"
DEFAULT_NORMALIZATION = {"mean": [0, 0, 0], "std": [255, 255, 255]}
DEFAULT_IOU_THRESHOLD = 0.9

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")

# What a toolchain takes: the bare exported model, or a bundle of it with the target's bundle files.
ToolchainInput = Literal["model", "bundle"]
TOOLCHAIN_INPUTS = get_args(ToolchainInput)


class TargetError(Exception):
    pass


@dataclass(frozen=True)
class Calibration:
    """The archive of calibration images that `fetch` downloads, and how many of the images a conversion uses."""

    url: str
    sha256: str
    image_count: int


@dataclass(frozen=True)
class TargetConfig:
    """What conversion changes about the model input, the comparison threshold, where the target's
    runtime and toolchain come from, and the calibration images its conversion needs, if any."""

    element_type: str
    layout: str
    mean: tuple[float, ...]
    std: tuple[float, ...]
    iou_threshold: float
    store_url: str
    runtime_store_path: str
    toolchain_store_path: str
    toolchain_image: str
    toolchain_input: ToolchainInput
    bundle_dir: Path
    converted_model_extension: str
    calibration: Calibration | None


def load_target(name: str) -> TargetConfig:
    path = TARGETS_DIR / name / "target.json"
    if not path.is_file():
        known = sorted(p.name for p in TARGETS_DIR.iterdir() if (p / "target.json").is_file())
        raise TargetError(f"unknown target '{name}'; known targets: {', '.join(known)}")
    raw = json.loads(path.read_text())
    normalization = raw.get("normalization", DEFAULT_NORMALIZATION)
    toolchain_input = raw["toolchain"]["input"]
    if toolchain_input not in TOOLCHAIN_INPUTS:
        raise TargetError(
            f"{path}: toolchain input is '{toolchain_input}'; expected {' or '.join(map(repr, TOOLCHAIN_INPUTS))}"
        )
    return TargetConfig(
        element_type=raw.get("element_type", DEFAULT_ELEMENT_TYPE),
        layout=raw.get("layout", DEFAULT_LAYOUT),
        mean=tuple(normalization["mean"]),
        std=tuple(normalization["std"]),
        iou_threshold=raw.get("iou_threshold", DEFAULT_IOU_THRESHOLD),
        store_url=raw["source"]["store_url"],
        runtime_store_path=raw["source"]["runtime"],
        toolchain_store_path=raw["source"]["toolchain"],
        toolchain_image=raw["toolchain"]["image"],
        toolchain_input=toolchain_input,
        bundle_dir=path.parent / "bundle",
        converted_model_extension=raw["toolchain"]["converted_model_extension"],
        calibration=_calibration(path, raw["calibration"], toolchain_input) if "calibration" in raw else None,
    )


def is_image(path: Path) -> bool:
    """Whether `path` is an image that can calibrate a conversion; a calibration archive holds other files too."""
    return path.suffix.lower() in IMAGE_SUFFIXES and path.is_file()


def _calibration(path: Path, raw: dict, toolchain_input: ToolchainInput) -> Calibration:
    """The calibration of the target config at `path`, if its keys, its values and its toolchain input are usable."""
    keys = [field.name for field in fields(Calibration)]
    for key in keys:
        if key not in raw:
            raise TargetError(f"{path}: calibration has no '{key}'")
    for key in raw:
        if key not in keys:
            raise TargetError(f"{path}: calibration has the unknown key '{key}'; expected {', '.join(keys)}")
    count = raw["image_count"]
    if type(count) is not int or count < 1:
        raise TargetError(f"{path}: calibration image_count is {count!r}; expected a whole number of 1 or more")
    # The images reach the toolchain in the bundle only.
    if toolchain_input != "bundle":
        raise TargetError(f"{path}: calibration images need toolchain input 'bundle', not '{toolchain_input}'")
    return Calibration(**raw)

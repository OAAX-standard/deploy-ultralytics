# deploy-ultralytics

Examples of running Ultralytics models on several AI accelerators through OAAX, showing that one
inference program serves every accelerator and only the conversion step differs.

## Language

**Target**:
An accelerator the model is deployed on, described by the data needed to convert and feed a model
for it (toolchain, input layout, calibration). One directory per target.
_Avoid_: Vendor, backend, device, accelerator (when meaning the directory or its config)

**Toolchain**:
The OAAX program that converts an ONNX model into the form a target's runtime loads. It takes
either the exported model alone or a bundle, as its target requires.
_Avoid_: Compiler, converter

**Bundle**:
A zip archive given to a toolchain in place of the bare exported model: the exported model plus
the target's toolchain config. Built anew for every conversion.
_Avoid_: Archive, package, model zip

**Toolchain config**:
The settings a toolchain reads from a bundle (e.g. Intel's choice to keep FP32 inputs). A target
gives each file of it either as it is, or as a template that is filled from the model manifest.
_Avoid_: Toolchain settings, conversion config, target config (which is the target's own data file)

**Calibration images**:
The images a toolchain reads to quantize a model for a target that needs this. A target config
names an archive of them, and a developer can use other images, such as from their own cameras.
_Avoid_: Calibration data, calibration set, dataset

**Runtime**:
The OAAX shared library that loads a converted model and runs inference on a target.
_Avoid_: Runtime library, backend

**Runtime build**:
One of several runtime archives that a vendor publishes for the same target and platform, built
against different versions of a system library (e.g. CUDA 13 or CUDA 11 for NVIDIA). A target uses
exactly one runtime build.
_Avoid_: Variant (that word names the closed set of options a target config chooses from), flavour

**Converted model**:
The toolchain's output for one model and one target (e.g. ONNX for CPU, a zip of OpenVINO IR for
Intel, `.dxnn` for DEEPX).
_Avoid_: Compiled model, artifact

**Source model**:
The Ultralytics checkpoint (e.g. `yolov8n.pt`) before export.
_Avoid_: Weights, checkpoint

**Exported model**:
The ONNX file produced from a source model, identical for every target.

**Model manifest**:
The description written next to an exported model: what the model itself fixes (input name,
resolution, class names). Independent of any target.
_Avoid_: Model config, model JSON

**Reference detections**:
The boxes and classes Ultralytics itself produces for a source model on the test image, stored as
a fixture. Every target's `detect` output is judged against them.
_Avoid_: Ground truth, golden output, baseline

**Walkthrough**:
The section of a target's README that lists the commands which take a model from Ultralytics to
boxes on an image, in order. If more than one computer takes part (e.g. a PC converts and a device
detects), it has one part for each computer. CI runs it as written, each part on its own, so it is
the proof that the documented commands work.
_Avoid_: Tutorial, quickstart, example commands

**Target config**:
The data file in a target's directory. It holds what conversion changes about the input (element
type, layout, normalization), the toolchain image reference, whether the toolchain takes the
exported model or a bundle, where the runtime and toolchain come from, the archive of
calibration images for a target that needs them, and the IoU threshold for matching reference
detections. The input description defaults to the exported model's own input
and the threshold to 0.9.
_Avoid_: Model config, preprocessing config

# deepx target

The OAAX DEEPX runtime and toolchain, release 2.1.1, for the DEEPX DX-M1 NPU. The converted model
is a `.dxnn` file. The toolchain quantizes the model, thus the conversion needs calibration images.
The target feeds the converted model uint8 pixels, NHWC, without normalization on the host: the
converted model does the scaling. Detections are judged against the reference detections at an IoU
of 0.8, not 0.9 as for the other targets (see [Accuracy](#accuracy)).

Two computers take part. A PC converts the model, and the computer with the DX-M1 (the device)
runs it. On each push to `main`, CI runs `detect` on a DX-M1. It runs the part of the Walkthrough
for the PC only when it has no stored model for the current inputs of the conversion and its tests.

`convert --target deepx` puts the exported model, the toolchain config and the calibration images
in a bundle and runs the toolchain image on it. The toolchain config is a template,
`bundle/config.json.template`, which `convert` fills from the model manifest. Thus another
detection model or resolution needs no change to a file.

## Requirements

The PC needs:

- Linux on x86_64 (WSL works).
- Docker.
- 16 GB of memory, the minimum of the toolchain vendor.
- About 20 GB of free disk space during `fetch`. The toolchain is a 7 GB download and a 7 GB Docker
  image, and `docker load` needs more space while it runs. The download stays in the temporary
  directory (`TMPDIR`, by default `/tmp`) until the image is loaded.

The PC does not need a DX-M1.

The device needs:

- A DX-M1 NPU.
- Linux on x86_64. The runtime build of this target is for Ubuntu 24.04.
- DX-RT 3.5.0.
- NPU driver 2.7.0 or later.
- Firmware 2.7.6 or later.
- ONNX Runtime, because DX-RT runs the last part of the model on the CPU.

`dxrt-cli --status` shows the versions of DX-RT, the driver and the firmware. The device does not
need Docker or the toolchain.

## Calibration images

`fetch deepx` downloads the calibration archive that `target.json` names, from the server of
DEEPX, and checks its sha256. The archive holds 100 photos from the
[COCO](https://cocodataset.org) 2017 validation set. COCO records each photo as licensed by its
Flickr author under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). The file
`CREDITS.csv` in the archive lists the authors. This repository does not contain the photos.

To calibrate with your own images, give their folder to `--calibration`. `convert` uses the first
100 images of the folder, by name.

## Walkthrough

### On the PC

Once per machine, fetch the runtime, the calibration images and the toolchain:

```sh
deploy-ultralytics fetch deepx
```

Then two commands take a model from Ultralytics to a converted model:

```sh
deploy-ultralytics export yolov8n.pt
deploy-ultralytics convert yolov8n.onnx --target deepx --calibration calibration/deepx/calibration_dataset
```

Copy these two files to the folder of this repository on the device:

- `yolov8n.deepx.dxnn`, the converted model.
- `yolov8n.deepx.manifest.json`, the model manifest. `detect` looks for it next to the model.

### On the device

Install this repository on the device, as [Install](../../../../README.md#install) says. Then, in
the folder of the repository, fetch the runtime and point `detect` at it:

```sh
deploy-ultralytics fetch deepx --runtime-only
export DEPLOY_ULTRALYTICS_RUNTIME=$PWD/runtimes/deepx/libRuntimeLibrary.so
```

Then one command takes the converted model to boxes on an image:

```sh
deploy-ultralytics detect --target deepx --model yolov8n.deepx.dxnn fixtures/test-image.jpg
```

`detect` prints `input check skipped` and runs without the check of the model input. The DEEPX
runtime does not report the model input, and a `.dxnn` file is not an ONNX file. Thus `detect`
cannot find a model that disagrees with the target config.

## Accuracy

The converted model is quantized, thus its boxes differ from the boxes of the float model. On a
DX-M1, `yolov8n` at 640 pixels finds all 5 reference detections of the test image. Their IoU values
are 0.974, 0.979, 0.972, 0.925 and 0.863. The lowest value belongs to the smallest object, about
39 by 28 pixels in the model input. There, a shift of one pixel already costs much of the IoU.

A comparison with the float model on 128 other photos (462 boxes) gave these results for four
calibration settings:

| Setting                       | Lowest IoU, test image | Boxes at 0.9 or more | Boxes at 0.8 or more |
| ----------------------------- | ---------------------- | -------------------- | -------------------- |
| `ema` (the target uses this)  | 0.863                  | 96.5%                | 99.4%                |
| `ema`, explicit linear resize | 0.863                  | 96.5%                | 99.4%                |
| `minmax`                      | 0.876                  | 94.6%                | 99.6%                |
| `iqr`                         | 0.853                  | 93.9%                | 99.4%                |

No setting reaches 0.9 on the test image. The threshold of 0.8 also leaves room for new versions of
the toolchain and of `ultralytics`.

# deepx target

The OAAX DEEPX runtime and toolchain, release 2.1.1, for the DEEPX DX-M1 NPU. The converted model
is a `.dxnn` file. The toolchain quantizes the model, thus the conversion needs calibration images.
The target feeds the converted model uint8 pixels, NHWC, without normalization on the host: the
converted model does the scaling. Detections are judged against the reference detections at an IoU
of 0.8.

Two computers take part. A PC converts the model, and the computer with the DX-M1 (the device)
runs it. CI runs the part of the Walkthrough for the PC when it has no stored model for the current
inputs of the conversion. `detect` on a DX-M1 is not verified in CI.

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

Copy these two files to one folder on the device:

- `yolov8n.deepx.dxnn`, the converted model.
- `yolov8n.deepx.manifest.json`, the model manifest. `detect` looks for it next to the model.

# nvidia-ort target

The OAAX NVIDIA runtime with ONNX Runtime and the CUDA execution provider, on an NVIDIA GPU. The
converted model is an ONNX file. The target feeds it the exported model's own input: float32,
NCHW, pixels divided by 255. Detections are judged against the reference detections at an IoU of
0.9.

`deploy-ultralytics fetch nvidia-ort` downloads the runtime and the toolchain image named in
`target.json`. NVIDIA publishes the runtime in one runtime build for each CUDA major version. This
target uses the CUDA 13 runtime build. The runtime archive holds ONNX Runtime and cuDNN next to
`libRuntimeLibrary.so`, and `fetch` extracts all of them. `convert --target nvidia-ort` runs the
toolchain image, which simplifies the exported ONNX model. Conversion does not need a GPU.

## Requirements

The runtime archive does not hold the CUDA 13 libraries. To run `detect`, the machine needs:

- An NVIDIA GPU and an NVIDIA driver that supports CUDA 13 (driver 580 or later).
- The CUDA 13 libraries that the runtime loads: the CUDA runtime, cuBLAS and cuFFT.

On Ubuntu, install the libraries from the CUDA repository of NVIDIA:

```sh
. /etc/os-release
wget "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu${VERSION_ID//./}/x86_64/cuda-keyring_1.1-1_all.deb"
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get install cuda-cudart-13-0 libcublas-13-0 libcufft-13-0
sudo ldconfig
```

## Walkthrough

Once per machine, fetch the runtime and the toolchain, and point `detect` at the runtime (`fetch`
prints the exact line):

```sh
deploy-ultralytics fetch nvidia-ort
export DEPLOY_ULTRALYTICS_RUNTIME=$PWD/runtimes/nvidia-ort/libRuntimeLibrary.so
```

Then three commands take a model from Ultralytics to boxes on an image:

```sh
deploy-ultralytics export yolov8n.pt
deploy-ultralytics convert yolov8n.onnx --target nvidia-ort
deploy-ultralytics detect --target nvidia-ort --model yolov8n.nvidia-ort.onnx fixtures/test-image.jpg
```

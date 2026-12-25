# PROTOTYPE: the DEEPX target

Throwaway code, not for `main`. It answers four questions before the DEEPX target
([#12](https://github.com/OAAX-standard/deploy-ultralytics/issues/12)) gets a spec:

1. Can a standard GitHub-hosted runner (16 GB of memory) convert `yolov8n` with the DEEPX toolchain 2.1.1?
2. How long does the conversion take?
3. Does the DEEPX runtime return the one `(1, 84, 8400)` output that `detect` decodes?
4. What is the lowest IoU against the reference detections after INT8 quantization?

- `.github/workflows/ci.yml` on this branch holds one job, started by hand. It answers 1 and 2.
- `bundle.py` makes the toolchain bundle: model, filled config template, 100 calibration images.
- `check.py` runs the converted model on a machine with a DX-M1. It answers 3 and 4.

The first runs answered 1 to 3: yes, in about three minutes and 2 GB of memory, and yes. On a DX-M1
the lowest IoU was 0.863, below the common threshold of 0.9. The last run therefore builds the model
with several calibration settings: `variants.py` writes the bundles, `build.sh` converts them one by
one, `reference.py` records what the FP32 model finds on 128 other images, and `compare.py` compares
a variant with it on the DX-M1.

#!/bin/bash
# PROTOTYPE. Convert calibration variants, one after another: build.sh LIMIT_SECONDS VARIANT...
# A variant that fails or runs longer than LIMIT is recorded in result/variants.txt and does not stop the rest.
limit=$1; shift
mkdir -p result/models result/logs
for variant in "$@"; do
  echo "::group::$variant"
  cat "work/$variant/config.json"
  started=$SECONDS
  timeout -k 10 "$limit" docker run --name "convert-$variant" -v "$PWD/work/$variant:/app/artifacts" \
    oaax-deepx-toolchain:2.1.1 /app/artifacts/yolov8n.zip /app/artifacts > "work/$variant/output.txt" 2>&1
  status=$?
  docker kill "convert-$variant" > /dev/null 2>&1
  tr '\r' '\n' < "work/$variant/output.txt" | grep -aE '\[(INFO|WARNING|ERROR)\]|rror' | grep -av '\] - *$' | tail -n 25
  out="work/$variant/yolov8n.dxnn"
  if [ $status -eq 0 ] && [ -s "$out" ]; then
    cp "$out" "result/models/$variant.dxnn"; verdict=ok
  elif [ $((SECONDS - started)) -ge "$limit" ]; then
    verdict="TIMED OUT"
  else
    verdict="FAILED (exit $status)"
  fi
  cp "work/$variant/config.json" "result/logs/$variant.json"
  cp "work/$variant/convert.log" "result/logs/$variant.log" 2> /dev/null
  echo "::endgroup::"
  echo "$variant: $verdict, $((SECONDS - started)) s" | tee -a result/variants.txt
done
free -m; df -h /
exit 0

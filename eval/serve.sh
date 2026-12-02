#!/bin/bash
# serve.sh MODEL [vllm args...]: vLLM in container $NAME (shotsift-vlm) on :$PORT (8001); waits until ready or dead.
# DOCKER="sudo -n docker" on machines where the user is not in the docker group; IMG overrides the image.
D=${DOCKER:-docker}
IMG=${IMG:-eugr/spark-vllm-b12x:nightly-20261015}
NAME=${NAME:-shotsift-vlm} PORT=${PORT:-8001}
$D rm -f $NAME >/dev/null 2>&1
$D run -d --name $NAME --gpus all --ipc host --network host --shm-size=16g \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" -v "$HOME/.cache/vllm:/root/.cache/vllm" \
  -v "$HOME/.cache/flashinfer:/root/.cache/flashinfer" -v "$HOME/.triton:/root/.triton" -e HF_HUB_OFFLINE=1 -e B12X_AUTOTUNE="${B12X_AUTOTUNE:-1}" \
  --entrypoint vllm "$IMG" serve "$@" --host 0.0.0.0 --port "$PORT" >/dev/null || exit 1
until curl -sf localhost:"$PORT"/v1/models >/dev/null; do
  $D ps -q --filter name=$NAME | grep -q . || { echo DEAD; $D logs $NAME 2>&1 | grep -E "Error|error" | tail -5 | cut -c1-400; exit 1; }
  sleep 10
done
echo READY

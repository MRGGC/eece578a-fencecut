# Generic Runpod serverless worker for TMA-Litmus, which fencecut's GPU jobs also run on.
# Copied from the CPSC 521 tma-litmus tree (docker/worker.Dockerfile, runpod/handler.py); the image
# docker.io/mrggc/tma-litmus-worker:v1 is public, so rebuilding it is optional.
# Contains no test code: each job ships its cubins + runner + config (see runpod/handler.py).
# The runner talks to libcuda via ctypes, so no CUDA toolkit or cuda-python is needed;
# libcuda.so and nvidia-smi are injected by the NVIDIA container runtime.
#
# Build (from the fencecut repo root):
#   docker build -f runpod/worker/Dockerfile -t <your registry>/tma-litmus-worker:v1 .
FROM nvidia/cuda:13.0.3-base-ubuntu24.04

# The base image would refuse to start on drivers older than CUDA 13.0; host selection is
# done by the endpoint's minimum-CUDA setting instead, so cubins decide what they need.
ENV NVIDIA_DISABLE_REQUIRE=1 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-venv ca-certificates \
 && rm -rf /var/lib/apt/lists/* \
 && python3 -m venv /opt/venv \
 && /opt/venv/bin/pip install --no-cache-dir runpod==2.4.0

ENV PATH=/opt/venv/bin:$PATH
COPY runpod/worker/handler.py /handler.py
CMD ["python3", "-u", "/handler.py"]

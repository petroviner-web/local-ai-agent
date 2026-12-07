# GPU playground: CUDA and HIP (on the NVIDIA backend) in one image.
#
# Base: NVIDIA's CUDA 12.6 development image (nvcc compiler, CUDA runtime, Ubuntu 24.04).
# CUDA 12.6 is older than the Windows driver (CUDA 13.1), so the driver can run it.
FROM nvidia/cuda:12.6.3-devel-ubuntu24.04

# HIP version must match the CUDA version: HIP's NVIDIA headers wrap CUDA functions, and
# HIP 7.2 wraps some that only exist from CUDA 12.8 on (cudaMemcpyBatchAsync), so with
# CUDA 12.6 it fails to compile. HIP from ROCm 6.4 matches CUDA 12.6.
ARG ROCM_VERSION=6.4
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl gnupg make perl python3 \
 && rm -rf /var/lib/apt/lists/*

# AMD's ROCm apt repository, pinned to one release (HIP on NVIDIA is documented up to 7.2;
# the newest HIP docs describe the AMD platform only).
RUN mkdir -p /etc/apt/keyrings \
 && curl -fsSL https://repo.radeon.com/rocm/rocm.gpg.key | gpg --dearmor -o /etc/apt/keyrings/rocm.gpg \
 && echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.gpg] https://repo.radeon.com/rocm/apt/${ROCM_VERSION} noble main" \
      > /etc/apt/sources.list.d/rocm.list

# The official way is `apt-get install hip-runtime-nvidia hip-dev`, but those packages depend on
# the full "cuda" meta-package (with 7.2: CUDA 13.5 toolkit, ~4.5 GB, newer than our driver) and on the AMD
# runtime and compiler, which a NVIDIA-only machine never uses. HIP on NVIDIA is a thin layer of
# headers over CUDA, so we download just the pieces we need and unpack them (dpkg -x), without
# letting apt pull in their dependencies:
#   hip-dev        HIP headers, incl. include/hip/nvidia_detail (HIP API -> CUDA API)   ~0.4 MB
#   hipcc-nvidia   hipcc + hipconfig: the HIP compiler driver, calls nvcc on NVIDIA      ~0.2 MB
#   hipify-clang   ships hipify-perl, the CUDA -> HIP source translator                  ~23 MB
#   rocm-core      ROCm version info                                                     ~0.03 MB
RUN apt-get update \
 && cd /tmp \
 && apt-get download hip-dev hipcc-nvidia hipify-clang rocm-core \
 && for deb in *.deb; do dpkg -x "$deb" /; done \
 && ln -s /opt/rocm-${ROCM_VERSION}.0 /opt/rocm \
 && rm -rf /tmp/*.deb /var/lib/apt/lists/*

ENV HIP_PLATFORM=nvidia \
    ROCM_PATH=/opt/rocm \
    HIP_PATH=/opt/rocm \
    CUDA_PATH=/usr/local/cuda \
    PATH=/opt/rocm/bin:${PATH}

WORKDIR /work
CMD ["bash"]

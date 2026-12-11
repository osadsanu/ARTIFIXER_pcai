# ArtiFixer job API for HPE MLIS (custom packaged model).
#
# Base: NVIDIA's prebuilt ArtiFixer environment. It contains PyTorch, flash-attention,
# 3DGRUT-ArtiFixer (/workspace/thirdparty) and all Python dependencies, but neither the
# ArtiFixer source code nor FFmpeg. This file adds both, plus a small FastAPI job server.
#
# The base image and the source must come from the same commit; the tag ends with it.
#   CUDA 12, x86_64 (H100, A100, L40S): cuda12-ffmpeg-free-20261021-5b1bb939
#   CUDA 13, x86_64 (Blackwell):        cuda13-ffmpeg-free-20261021-5b1bb939
#   CUDA 13, arm64  (GB200, GB300):     cuda13-aarch64-ffmpeg-free-20261021-5b1bb939
ARG ARTIFIXER_IMAGE=ghcr.io/nv-tlabs/artifixer:cuda12-ffmpeg-free-20261021-5b1bb939
FROM ${ARTIFIXER_IMAGE}

ARG ARTIFIXER_REPO=https://github.com/nv-tlabs/ArtiFixer.git
ARG ARTIFIXER_REF=5b1bb939

# FFmpeg is left out of the upstream image on purpose; ArtiFixer's docs say to install it.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg git ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# ArtiFixer source. Its 3DGRUT submodule is already built and installed in the base image,
# so link that copy instead of fetching and building it again.
RUN git clone "${ARTIFIXER_REPO}" /workspace/artifixer \
 && cd /workspace/artifixer \
 && git checkout "${ARTIFIXER_REF}" \
 && rm -rf .git thirdparty \
 && ln -s /workspace/thirdparty thirdparty

COPY api/requirements.txt /opt/artifixer-api/requirements.txt
RUN pip install --no-cache-dir -r /opt/artifixer-api/requirements.txt \
 && python -m pip check
COPY api/server.py /opt/artifixer-api/server.py

# Fail the build, not the deployment, if a piece is missing.
RUN python /opt/artifixer-api/server.py --help > /dev/null \
 && test -d /workspace/artifixer/model_eval \
 && test -d /workspace/artifixer/thirdparty/3DGRUT-ArtiFixer \
 && ffmpeg -version > /dev/null

ENV PYTHONUNBUFFERED=1 \
    ARTIFIXER_REPO_DIR=/workspace/artifixer \
    ARTIFIXER_DATA_ROOT=/data

WORKDIR /workspace/artifixer
EXPOSE 8080
# MLIS passes the packaged model's --arg values as container args, appended to this.
ENTRYPOINT ["python", "/opt/artifixer-api/server.py"]

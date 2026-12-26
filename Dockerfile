# 3D-OAE (ICRA 2024): evaluation of the released checkpoints, no network training.
#
# Build:
#   docker build -t 3d-oae:demo .
#
# Fetch the data and the checkpoints (about 3.2 GB) into <data>:
#   mkdir -p <data>
#   docker run --rm --init --user "$(id -u):$(id -g)" -v <data>:/data \
#     3d-oae:demo python3 docker/eval/fetch_data.py /data
#
# Run (NVIDIA GPU with 6 GB or more; Pascal to Ampere):
#   mkdir -p <out>
#   docker run --rm --init --gpus all --shm-size=1g --user "$(id -u):$(id -g)" \
#     -v <data>:/data -v <out>:/out 3d-oae:demo
#
# The last line is "[demo] RESULT: PASS" or "FAIL". With the limits used here it ends with FAIL
# (exit code 1): see docker/REPLICATION_LOG.md. One part only:
#   ... 3d-oae:demo bash docker/run_demo.sh cls|svm|seg|summary
# -e TF32=1 keeps the PyTorch default for matrix products on RTX 30 and later (see run_authors.py).

FROM ubuntu:20.04 AS base
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates libgl1 libglib2.0-0 libgomp1 libx11-6 python3 python3-pip \
 && rm -rf /var/lib/apt/lists/*
# PyTorch 1.10 is the last release that still ships THC/THC.h, which extensions/emd includes.
RUN python3 -m pip install --no-cache-dir "pip==23.3.2" "setuptools==59.5.0" "wheel==0.42.0" \
 && python3 -m pip install --no-cache-dir "torch==1.10.2+cu113" "torchvision==0.11.3+cu113" \
    -f https://download.pytorch.org/whl/cu113/torch_stable.html

FROM base AS build
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl g++ git gnupg make ninja-build python3-dev python3-pip \
 && curl -fsSL https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/3bf863cc.pub \
    | gpg --dearmor -o /usr/share/keyrings/cuda.gpg \
 && echo "deb [signed-by=/usr/share/keyrings/cuda.gpg] https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/ /" \
    > /etc/apt/sources.list.d/cuda.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends cuda-nvcc-11-3 cuda-cudart-dev-11-3 cuda-driver-dev-11-3 cuda-thrust-11-3 libcublas-dev-11-3 libcusparse-dev-11-3 \
 && rm -rf /var/lib/apt/lists/*
RUN apt-get update \
 && apt-get install -y --no-install-recommends libcusolver-dev-11-3 \
 && rm -rf /var/lib/apt/lists/*
ENV CUDA_HOME=/usr/local/cuda-11.3 TORCH_CUDA_ARCH_LIST="6.0;6.1;7.0;7.5;8.0;8.6" MAX_JOBS=2
COPY extensions /src/extensions
RUN cd /src/extensions/chamfer_dist && python3 setup.py bdist_wheel -d /wheels \
 && cd /src/extensions/emd && python3 setup.py bdist_wheel -d /wheels
# pointnet2_ops overwrites the architecture list with one that starts at Kepler and ends at Turing.
RUN git clone https://github.com/erikwijmans/Pointnet2_PyTorch.git /src/pointnet2 \
 && cd /src/pointnet2 && git checkout b5ceb6d9ca0467ea34beb81023f96ee82228f626 \
 && cd pointnet2_ops_lib \
 && sed -i '/TORCH_CUDA_ARCH_LIST/d' setup.py \
 && python3 setup.py bdist_wheel -d /wheels
RUN mkdir /cudart && cp -L /usr/local/cuda-11.3/lib64/libcudart.so.11.0 /cudart/

FROM base
RUN python3 -m pip install --no-cache-dir "easydict==1.10" "h5py==3.7.0" "matplotlib==3.5.3" "numpy==1.21.6" \
    "open3d==0.10.0.0" "protobuf==3.20.1" "pyyaml==6.0.1" "scikit-learn==1.0.2" "scipy==1.7.3" \
    "tensorboardX==2.5.1" "termcolor==1.1.0" "timm==0.4.5" "tqdm==4.64.1" "transforms3d==0.4.1"
COPY --from=build /cudart/ /usr/local/lib/
COPY --from=build /wheels /wheels
RUN ldconfig && python3 -m pip install --no-cache-dir --no-deps /wheels/*.whl && rm -rf /wheels
WORKDIR /opt/3D-OAE
COPY . .
# The KNN_CUDA wheel of the README is gone (its GitHub account was deleted): exact search in PyTorch instead.
RUN cp -r docker/knn_cuda "$(python3 -c 'import site; print(site.getsitepackages()[0])')/" \
 && useradd --create-home --uid 1000 oae \
 && mkdir /data /out && chown oae:oae /data /out
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
USER oae
CMD ["bash", "docker/run_demo.sh"]

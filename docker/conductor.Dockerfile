# syntax=docker/dockerfile:1.7

###############################################################################
# Stage 1: download dependencies
###############################################################################
ARG UBUNTU_VERSION=22.04
ARG MOONCAKE_WORK_DIR=/workspace
ARG MOONCAKE_DEPS_DIR=/opt/mooncake-deps
ARG PYBIND11_SUBMODULE_PATH=extern/pybind11

FROM ubuntu:${UBUNTU_VERSION} AS system-deps

ENV DEBIAN_FRONTEND=noninteractive

# Conductor serves the control plane only, so the CUDA devel image is not needed.
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        git \
        ninja-build \
        pkg-config \
        python3 \
    && rm -rf /var/lib/apt/lists/*

ARG MOONCAKE_WORK_DIR
WORKDIR ${MOONCAKE_WORK_DIR}
# Install system dependencies independently of the source and submodule.
COPY dependencies.sh ./
# Only run the package installation. The gitlink is fetched separately below.
RUN sed -n '1,/^# Initialize and update git submodules/p' dependencies.sh > packages.sh && bash packages.sh -y
ARG MOONCAKE_DEPS_DIR
ENV PYBIND11_DIR=${MOONCAKE_DEPS_DIR}/pybind11

FROM system-deps AS pybind11-deps
ARG GH_MIRROR
ARG PYBIND11_COMMIT
ARG PYBIND11_SUBMODULE_PATH
COPY .gitmodules /tmp/.gitmodules
# The host passes the gitlink so Git metadata stays out of the build context.
RUN if ! printf '%s\n' "$PYBIND11_COMMIT" | grep -Exq '[0-9a-f]{40}'; then \
        echo "Pass the full ${PYBIND11_SUBMODULE_PATH} commit as PYBIND11_COMMIT." >&2; \
        exit 1; \
    fi && \
    pybind11_url=$(git config -f /tmp/.gitmodules --get "submodule.${PYBIND11_SUBMODULE_PATH}.url") && \
    git init -q "$PYBIND11_DIR" && \
    cd "$PYBIND11_DIR" && \
    git remote add origin "${GH_MIRROR}${pybind11_url}" && \
    git fetch --depth=1 origin "$PYBIND11_COMMIT" && \
    git checkout --detach FETCH_HEAD && \
    git submodule update --init --recursive

FROM system-deps AS source
ARG PYBIND11_SUBMODULE_PATH
COPY --from=pybind11-deps ${PYBIND11_DIR} ./${PYBIND11_SUBMODULE_PATH}
COPY . .

FROM source AS builder
ARG BUILD_JOBS=3
RUN cmake -S . -B build -G Ninja \
        -DWITH_TE=ON -DWITH_STORE=ON -DENABLE_KV_EVENTS=ON \
        -DWITH_STORE_RUST=OFF -DWITH_EP=OFF -DUSE_CUDA=OFF \
        -DUSE_TENT=OFF -DUSE_ETCD=OFF -DUSE_REDIS=OFF \
        -DBUILD_UNIT_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARK=OFF \
        -DCMAKE_CXX_FLAGS_RELEASE="-O1 -DNDEBUG" -DCMAKE_BUILD_TYPE=Release \
        -DENABLE_DEBUG_SYMBOLS=OFF && \
    cmake --build build --target mooncake_master --parallel "${BUILD_JOBS}"

# Test the Master with the exact client release. Package only the runtime.
RUN mkdir -p /out/lib && \
    bin=build/mooncake-store/src/mooncake_master && \
    cp "$bin" /out/ && \
    ldd "$bin" | awk '$2=="=>" && $3 ~ /^\// { print $3 }' | xargs -I% cp -L % /out/lib/ && \
    cp -L /lib64/ld-linux-x86-64.so.2 /out/lib/ld-linux-x86-64.so.2 && \
    /out/lib/ld-linux-x86-64.so.2 --library-path /out/lib /out/mooncake_master --version

FROM ubuntu:${UBUNTU_VERSION} AS runtime
COPY --from=builder /out /opt/master
WORKDIR /tmp
USER 65532:65532
ENTRYPOINT ["/opt/master/lib/ld-linux-x86-64.so.2","--library-path","/opt/master/lib","/opt/master/mooncake_master"]

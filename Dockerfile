# syntax=docker/dockerfile:1
#
# CPU image for local/self-hosted use.
#
# Build:
#   docker build -t rembg .
#
# Run the server (default command):
#   docker run --rm -p 7000:7000 -v rembg_models:/data/rembg rembg
#
# Run a CLI command:
#   docker run --rm -v "$PWD:/data" -v rembg_models:/data/rembg rembg \
#     i /data/input.png /data/output.png

# ONNX Runtime 1.31 prebuilt binaries need glibc >= 2.38 and matching libstdc++.
FROM rust:1.100.1-slim-trixie AS builder

# Use the toolchain baked into the image instead of rustup syncing `stable`.
ENV RUSTUP_TOOLCHAIN=1.100.1 \
    CARGO_TERM_COLOR=always

# `ort-sys` downloads the prebuilt ONNX Runtime archive at build time using
# ureq/native-tls, which needs OpenSSL headers and pkg-config on Linux.
RUN apt-get update \
    && apt-get install -y --no-install-recommends cmake pkg-config libssl-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

# Copy only the manifests and crate sources needed to build the CLI so that
# documentation, fixtures, and other unrelated files do not invalidate the
# Cargo cache.
COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY crates ./crates

# The builder image already ships the pinned Rust toolchain. Removing the repo's
# toolchain file avoids rustup trying to download a second toolchain or the
# optional rustfmt/clippy components during the image build.
RUN rm -f rust-toolchain.toml

# BuildKit cache mounts keep the Cargo registry and compiled dependencies
# across rebuilds. The artifacts are copied to /out in the same RUN because
# cache mounts are not persisted in the image layer.
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/build/target \
    cargo build --release -p rembg-cli --bin rembg --locked \
    && mkdir -p /out/lib \
    && find target/release -maxdepth 1 -name '*onnxruntime*.so*' \
        -exec cp -Lv {} /out/lib/ \; \
    && install -m 0755 target/release/rembg /out/rembg

FROM debian:trixie-slim AS runtime

ENV REMBG_HOME=/data/rembg \
    LD_LIBRARY_PATH=/usr/local/lib

# The rembg binary does not link OpenSSL: reqwest is built with rustls, and the
# OpenSSL headers above are only for ort-sys's build-time downloader.
# libssl3t64 is not listed explicitly (ca-certificates may still pull OpenSSL
# transitively on Debian). The ldd check below fails the build if the binary or
# ONNX Runtime libraries need a missing shared library.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        libgomp1 \
        libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --system --gid 10001 rembg \
    && useradd --system --uid 10001 --gid rembg \
        --home-dir /data/rembg --shell /usr/sbin/nologin --create-home rembg

COPY --from=builder /out/rembg /usr/local/bin/rembg
COPY --from=builder /out/lib/ /usr/local/lib/
RUN ldconfig \
    && if ldd /usr/local/bin/rembg /usr/local/lib/*onnxruntime*.so* 2>&1 | grep 'not found'; then \
        echo "error: runtime shared libraries are missing" >&2; \
        exit 1; \
    fi

WORKDIR /data/rembg

VOLUME ["/data/rembg"]
EXPOSE 7000

USER rembg

# No container HEALTHCHECK is defined because the slim runtime image has no
# curl or wget. Probe GET /healthz from the host or orchestrator instead.
ENTRYPOINT ["rembg"]
CMD ["s", "--host", "0.0.0.0", "--port", "7000", "--log_level", "info"]

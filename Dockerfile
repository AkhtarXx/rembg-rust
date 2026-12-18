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
ENV RUSTUP_TOOLCHAIN=1.100.1

ENV CARGO_TERM_COLOR=always

# `ort-sys` downloads the prebuilt ONNX Runtime archive at build time using
# ureq/native-tls, which needs OpenSSL headers and pkg-config on Linux.
RUN apt-get update \
    && apt-get install -y --no-install-recommends cmake pkg-config libssl-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

COPY . .

# The builder image already ships a recent stable Rust. Removing the repo's
# toolchain file avoids rustup trying to download a second toolchain or the
# optional rustfmt/clippy components during the image build.
RUN rm -f rust-toolchain.toml

RUN cargo build --release -p rembg-cli --bin rembg --locked

# ort's copy-dylibs feature places ONNX Runtime shared libraries in
# target/release (as symlinks into the cargo cache on Unix). Dereference and
# copy any that were produced so the runtime image can load them.
RUN mkdir -p /out/lib \
    && find target/release -maxdepth 1 -name '*onnxruntime*.so*' \
        -exec cp -Lv {} /out/lib/ \; \
    && install -m 0755 target/release/rembg /out/rembg

FROM debian:trixie-slim AS runtime

ENV REMBG_HOME=/data/rembg \
    LD_LIBRARY_PATH=/usr/local/lib

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        libgomp1 \
        libssl3t64 \
        libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --system --gid 10001 rembg \
    && useradd --system --uid 10001 --gid rembg \
        --home-dir /data/rembg --shell /usr/sbin/nologin --create-home rembg

COPY --from=builder /out/rembg /usr/local/bin/rembg
COPY --from=builder /out/lib/ /usr/local/lib/
RUN ldconfig

WORKDIR /data/rembg

VOLUME ["/data/rembg"]
EXPOSE 7000

USER rembg

ENTRYPOINT ["rembg"]
CMD ["s", "--host", "0.0.0.0", "--port", "7000", "--log_level", "info"]

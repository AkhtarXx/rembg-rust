#![allow(clippy::expect_used)]

fn main() {
    println!("cargo:rerun-if-changed=proto/onnx.proto");
    let protoc = protoc_bin_vendored::protoc_bin_path().expect("vendored protoc");
    let mut config = prost_build::Config::new();
    config.protoc_executable(protoc);
    config
        .compile_protos(&["proto/onnx.proto"], &["proto"])
        .expect("compile ONNX protobuf definitions");
}

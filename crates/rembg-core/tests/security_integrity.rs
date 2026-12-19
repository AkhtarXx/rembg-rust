#![allow(clippy::unwrap_used, clippy::expect_used)]

use rembg_core::sam::{download_models, sidecar_checksum_path, verify_sidecar_checksum};
use rembg_core::session::SessionOptions;

#[test]
fn vit_h_sidecar_is_reassembled_from_present_parts_when_missing() {
    let temp = tempfile::tempdir().expect("create temp dir");
    let model_dir = temp.path().join("models").join("sam");
    std::fs::create_dir_all(&model_dir).expect("create model dir");
    let encoder = model_dir.join("sam_vit_h_4b8939.encoder.onnx");
    let decoder = model_dir.join("sam_vit_h_4b8939.decoder.onnx");
    std::fs::write(&encoder, b"fake encoder").expect("write encoder");
    std::fs::write(&decoder, b"fake decoder").expect("write decoder");

    let mut expected = Vec::new();
    for part in 1..=3u32 {
        let fname = format!("sam_vit_h_4b8939.encoder_data.{part}.bin");
        let data = vec![part as u8; 10 + part as usize];
        expected.extend_from_slice(&data);
        std::fs::write(model_dir.join(fname), data).expect("write part");
    }

    let rembg_home = temp.path().to_str().expect("utf-8 temp path").to_owned();
    temp_env::with_vars(
        [
            ("MODEL_CHECKSUM_DISABLED", Some("1")),
            ("REMBG_HOME", Some(rembg_home.as_str())),
            ("U2NET_HOME", None),
            ("XDG_DATA_HOME", None),
        ],
        || {
            let options = SessionOptions {
                sam_model: Some("sam_vit_h_4b8939".to_owned()),
                ..SessionOptions::default()
            };
            let (got_encoder, got_decoder) = download_models(&options).expect("download_models");
            assert_eq!(got_encoder, encoder);
            assert_eq!(got_decoder, decoder);

            let sidecar = model_dir.join("sam_vit_h_4b8939.encoder_data.bin");
            assert_eq!(std::fs::read(&sidecar).expect("read sidecar"), expected);
            let checksum = sidecar_checksum_path(&sidecar);
            assert!(checksum.is_file());
            assert!(verify_sidecar_checksum(&sidecar, &checksum));
            for part in 1..=3u32 {
                let part_path = model_dir.join(format!("sam_vit_h_4b8939.encoder_data.{part}.bin"));
                assert!(!part_path.exists());
            }
        },
    );
}

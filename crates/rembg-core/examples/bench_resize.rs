//! Reproducible resize microbenchmark matching the numbers in BENCHMARKS.md.
//!
//! Run with: `cargo run --release -p rembg-core --example bench_resize`

use std::hint::black_box;
use std::time::Instant;

use image::{GrayImage, Luma, Rgb, RgbImage};
use rembg_core::image_ops::{resize_mask_lanczos, resize_rgb};

const ITERATIONS: usize = 5;

fn rgb_input(width: u32, height: u32) -> RgbImage {
    RgbImage::from_fn(width, height, |x, y| {
        Rgb([
            ((x * 37 + y * 17) % 256) as u8,
            ((x * 11 + y * 53) % 256) as u8,
            ((x * 97 + y * 29) % 256) as u8,
        ])
    })
}

fn gray_input(width: u32, height: u32) -> GrayImage {
    GrayImage::from_fn(width, height, |x, y| {
        Luma([((x * 73 + y * 41) % 256) as u8])
    })
}

fn bench_rgb_lanczos(src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) {
    let image = rgb_input(src_w, src_h);
    let _ = black_box(resize_rgb(&image, dst_w, dst_h));
    let mut best = f64::INFINITY;
    let mut total = 0.0;
    for _ in 0..ITERATIONS {
        let started = Instant::now();
        let resized = resize_rgb(&image, dst_w, dst_h);
        let elapsed = started.elapsed().as_secs_f64() * 1000.0;
        let _ = black_box(resized);
        best = best.min(elapsed);
        total += elapsed;
    }
    println!(
        "RGB Lanczos {src_w}x{src_h} -> {dst_w}x{dst_h}: best {best:.1} ms, mean {:.1} ms ({ITERATIONS} runs)",
        total / ITERATIONS as f64
    );
}

fn bench_gray_lanczos(src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) {
    let image = gray_input(src_w, src_h);
    let _ = black_box(resize_mask_lanczos(&image, dst_w, dst_h));
    let mut best = f64::INFINITY;
    let mut total = 0.0;
    for _ in 0..ITERATIONS {
        let started = Instant::now();
        let resized = resize_mask_lanczos(&image, dst_w, dst_h);
        let elapsed = started.elapsed().as_secs_f64() * 1000.0;
        let _ = black_box(resized);
        best = best.min(elapsed);
        total += elapsed;
    }
    println!(
        "Gray Lanczos {src_w}x{src_h} -> {dst_w}x{dst_h}: best {best:.1} ms, mean {:.1} ms ({ITERATIONS} runs)",
        total / ITERATIONS as f64
    );
}

fn main() {
    bench_rgb_lanczos(4000, 3000, 1024, 1024);
    bench_rgb_lanczos(850, 601, 320, 320);
    bench_gray_lanczos(320, 320, 850, 601);
}

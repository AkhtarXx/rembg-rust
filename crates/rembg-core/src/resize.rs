//! Pillow-compatible 8-bit image resampling.
//!
//! Pillow resizes 8-bit images in two passes with fixed-point coefficients
//! (`PRECISION_BITS = 22`), converting each pass back to 8-bit before the
//! next. It chooses the pass order to minimise work and uses a specific
//! nearest-neighbour mapping. This module mirrors Pillow 13's `Resample.c`
//! and `Geometry.c` so Rust preprocessing and mask upscaling produce the same
//! bytes as Python `rembg`.

use image::{GrayImage, RgbImage};
use rayon::prelude::*;

/// Resize both source and destination must have at least this many pixels
/// before rows are parallelized; smaller images (including the tiny-model load
/// test) stay sequential to avoid Rayon scheduling overhead.
const PARALLEL_PIXEL_THRESHOLD: usize = 65_536;

/// Fixed-point fractional bits used by Pillow's 8-bit resampler.
const PRECISION_BITS: u32 = 22;
const PRECISION_SCALE: i64 = 1 << PRECISION_BITS;
const PRECISION_HALF: i64 = 1 << (PRECISION_BITS - 1);

#[derive(Clone, Copy)]
enum Filter {
    Lanczos,
    Bilinear,
}

impl Filter {
    fn support(self) -> f64 {
        match self {
            Self::Lanczos => 3.0,
            Self::Bilinear => 1.0,
        }
    }

    fn eval(self, x: f64) -> f64 {
        match self {
            Self::Lanczos => lanczos_filter(x),
            Self::Bilinear => bilinear_filter(x),
        }
    }
}

fn sinc_filter(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let x = x * std::f64::consts::PI;
        x.sin() / x
    }
}

fn lanczos_filter(x: f64) -> f64 {
    if (-3.0..3.0).contains(&x) {
        sinc_filter(x) * sinc_filter(x / 3.0)
    } else {
        0.0
    }
}

fn bilinear_filter(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 { 1.0 - x } else { 0.0 }
}

/// Precomputed fixed-point filter taps for one axis.
struct Taps {
    ksize: usize,
    kk: Vec<i64>,
    /// `(first_input_index, tap_count)` for each output coordinate.
    bounds: Vec<(usize, usize)>,
}

fn precompute_coeffs(in_size: usize, out_size: usize, filter: Filter) -> Taps {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = if scale < 1.0 { 1.0 } else { scale };
    let support = filter.support() * filterscale;
    let ksize = (support.ceil() as usize) * 2 + 1;
    let inv_filterscale = 1.0 / filterscale;

    let mut pre = vec![0.0f64; out_size * ksize];
    let mut bounds = Vec::with_capacity(out_size);
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let mut xmin = (center - support + 0.5) as i64;
        if xmin < 0 {
            xmin = 0;
        }
        let mut xmax = (center + support + 0.5) as i64;
        if xmax > in_size as i64 {
            xmax = in_size as i64;
        }
        if xmin > in_size as i64 {
            xmin = in_size as i64;
        }
        let count = if xmax > xmin {
            (xmax - xmin) as usize
        } else {
            0
        };
        let k = &mut pre[xx * ksize..(xx + 1) * ksize];
        let mut ww = 0.0f64;
        for (x, slot) in k.iter_mut().enumerate().take(count) {
            let w = filter.eval((x as f64 + xmin as f64 - center + 0.5) * inv_filterscale);
            *slot = w;
            ww += w;
        }
        if ww != 0.0 {
            for slot in k.iter_mut().take(count) {
                *slot /= ww;
            }
        }
        bounds.push((xmin as usize, count));
    }

    // Pillow's normalize_coeffs_8bpc converts the normalized double
    // coefficients to 22-bit fixed point, rounding half away from zero.
    let mut kk = vec![0i64; pre.len()];
    for (dst, &value) in kk.iter_mut().zip(&pre) {
        let scaled = value * PRECISION_SCALE as f64;
        *dst = if value < 0.0 {
            (-0.5 + scaled) as i64
        } else {
            (0.5 + scaled) as i64
        };
    }

    Taps { ksize, kk, bounds }
}

#[inline]
fn clip8(acc: i64) -> u8 {
    let value = acc >> PRECISION_BITS;
    if value <= 0 {
        0
    } else if value >= 255 {
        255
    } else {
        value as u8
    }
}

#[inline]
fn horizontal_row<const C: usize>(in_row: &[u8], out_row: &mut [u8], out_w: usize, taps: &Taps) {
    let ksize = taps.ksize;
    for xx in 0..out_w {
        let (xmin, count) = taps.bounds[xx];
        let k = &taps.kk[xx * ksize..xx * ksize + count];
        let mut sums = [PRECISION_HALF; C];
        for (x, &coeff) in k.iter().enumerate() {
            let offset = (xmin + x) * C;
            let pixel = &in_row[offset..offset + C];
            for c in 0..C {
                sums[c] += i64::from(pixel[c]) * coeff;
            }
        }
        let out_offset = xx * C;
        for c in 0..C {
            out_row[out_offset + c] = clip8(sums[c]);
        }
    }
}

fn horizontal_pass<const C: usize>(
    src: &[u8],
    in_w: usize,
    row_start: usize,
    row_count: usize,
    out_w: usize,
    taps: &Taps,
) -> Vec<u8> {
    let mut out = vec![0u8; row_count * out_w * C];
    let stride = in_w * C;
    let parallel = in_w * row_count >= PARALLEL_PIXEL_THRESHOLD
        && out_w * row_count >= PARALLEL_PIXEL_THRESHOLD;
    if parallel {
        out.par_chunks_mut(out_w * C)
            .enumerate()
            .for_each(|(yy, out_row)| {
                let row_index = row_start + yy;
                let in_row = &src[row_index * stride..(row_index + 1) * stride];
                horizontal_row::<C>(in_row, out_row, out_w, taps);
            });
    } else {
        for yy in 0..row_count {
            let row_index = row_start + yy;
            let in_row = &src[row_index * stride..(row_index + 1) * stride];
            let out_row = &mut out[yy * out_w * C..(yy + 1) * out_w * C];
            horizontal_row::<C>(in_row, out_row, out_w, taps);
        }
    }
    out
}

#[inline]
fn vertical_row<const C: usize>(
    src: &[u8],
    width: usize,
    in_h: usize,
    yy: usize,
    taps: &Taps,
    y_offset: usize,
    out_row: &mut [u8],
) {
    let stride = width * C;
    let ksize = taps.ksize;
    let (ymin, count) = taps.bounds[yy];
    let ymin = ymin.saturating_sub(y_offset);
    let k = &taps.kk[yy * ksize..yy * ksize + count];
    for xx in 0..width {
        let mut sums = [PRECISION_HALF; C];
        let column = xx * C;
        for (y, &coeff) in k.iter().enumerate() {
            let row_index = ymin + y;
            if row_index >= in_h {
                break;
            }
            let offset = row_index * stride + column;
            let pixel = &src[offset..offset + C];
            for c in 0..C {
                sums[c] += i64::from(pixel[c]) * coeff;
            }
        }
        for c in 0..C {
            out_row[column + c] = clip8(sums[c]);
        }
    }
}

fn vertical_pass<const C: usize>(
    src: &[u8],
    width: usize,
    in_h: usize,
    out_h: usize,
    taps: &Taps,
    y_offset: usize,
) -> Vec<u8> {
    let stride = width * C;
    let mut out = vec![0u8; out_h * stride];
    let parallel =
        width * in_h >= PARALLEL_PIXEL_THRESHOLD && width * out_h >= PARALLEL_PIXEL_THRESHOLD;
    if parallel {
        out.par_chunks_mut(stride)
            .enumerate()
            .for_each(|(yy, out_row)| {
                vertical_row::<C>(src, width, in_h, yy, taps, y_offset, out_row);
            });
    } else {
        for yy in 0..out_h {
            let out_row = &mut out[yy * stride..(yy + 1) * stride];
            vertical_row::<C>(src, width, in_h, yy, taps, y_offset, out_row);
        }
    }
    out
}

fn resample<const C: usize>(
    src: &[u8],
    in_w: usize,
    in_h: usize,
    out_w: usize,
    out_h: usize,
    filter: Filter,
) -> Vec<u8> {
    if in_w == out_w && in_h == out_h {
        return src.to_vec();
    }
    if in_w == 0 || in_h == 0 || out_w == 0 || out_h == 0 {
        return vec![0u8; out_w * out_h * C];
    }

    let need_horizontal = in_w != out_w;
    let need_vertical = in_h != out_h;
    let horizontal_first = !((in_h as i64 - out_h as i64) > 0
        && (in_h as i64 - out_h as i64) > (in_w as i64 - out_w as i64) * 2);

    let taps_h = need_horizontal.then(|| precompute_coeffs(in_w, out_w, filter));
    let taps_v = need_vertical.then(|| precompute_coeffs(in_h, out_h, filter));

    if horizontal_first {
        if let Some(taps_h) = &taps_h {
            let (ybox_first, ybox_last) = if let Some(taps_v) = &taps_v {
                let first = taps_v.bounds[0].0;
                let last = taps_v.bounds[out_h - 1];
                (first, last.0 + last.1)
            } else {
                (0, in_h)
            };
            let row_count = ybox_last.saturating_sub(ybox_first);
            let temp = horizontal_pass::<C>(src, in_w, ybox_first, row_count, out_w, taps_h);
            if let Some(taps_v) = &taps_v {
                vertical_pass::<C>(&temp, out_w, row_count, out_h, taps_v, ybox_first)
            } else {
                temp
            }
        } else if let Some(taps_v) = &taps_v {
            vertical_pass::<C>(src, in_w, in_h, out_h, taps_v, 0)
        } else {
            src.to_vec()
        }
    } else {
        let temp = if let Some(taps_v) = &taps_v {
            vertical_pass::<C>(src, in_w, in_h, out_h, taps_v, 0)
        } else {
            src.to_vec()
        };
        if let Some(taps_h) = &taps_h {
            horizontal_pass::<C>(&temp, in_w, 0, out_h, out_w, taps_h)
        } else {
            temp
        }
    }
}

fn to_gray_image(data: Vec<u8>, width: u32, height: u32) -> GrayImage {
    GrayImage::from_raw(width, height, data).unwrap_or_else(|| GrayImage::new(width, height))
}

fn to_rgb_image(data: Vec<u8>, width: u32, height: u32) -> RgbImage {
    RgbImage::from_raw(width, height, data).unwrap_or_else(|| RgbImage::new(width, height))
}

/// Resize an RGB image with Pillow's `LANCZOS` filter.
pub fn resize_rgb_lanczos(image: &RgbImage, width: u32, height: u32) -> RgbImage {
    if image.dimensions() == (width, height) {
        return image.clone();
    }
    let data = resample::<3>(
        image.as_raw(),
        image.width() as usize,
        image.height() as usize,
        width as usize,
        height as usize,
        Filter::Lanczos,
    );
    to_rgb_image(data, width, height)
}

/// Resize an RGB image with Pillow's `BILINEAR` filter.
pub fn resize_rgb_bilinear(image: &RgbImage, width: u32, height: u32) -> RgbImage {
    if image.dimensions() == (width, height) {
        return image.clone();
    }
    let data = resample::<3>(
        image.as_raw(),
        image.width() as usize,
        image.height() as usize,
        width as usize,
        height as usize,
        Filter::Bilinear,
    );
    to_rgb_image(data, width, height)
}

/// Resize an 8-bit grayscale image with Pillow's `LANCZOS` filter.
pub fn resize_gray_lanczos(image: &GrayImage, width: u32, height: u32) -> GrayImage {
    if image.dimensions() == (width, height) {
        return image.clone();
    }
    let data = resample::<1>(
        image.as_raw(),
        image.width() as usize,
        image.height() as usize,
        width as usize,
        height as usize,
        Filter::Lanczos,
    );
    to_gray_image(data, width, height)
}

/// Resize an 8-bit grayscale image with Pillow's `BILINEAR` filter.
pub fn resize_gray_bilinear(image: &GrayImage, width: u32, height: u32) -> GrayImage {
    if image.dimensions() == (width, height) {
        return image.clone();
    }
    let data = resample::<1>(
        image.as_raw(),
        image.width() as usize,
        image.height() as usize,
        width as usize,
        height as usize,
        Filter::Bilinear,
    );
    to_gray_image(data, width, height)
}

#[inline]
fn coord(value: f64) -> i64 {
    if value < 0.0 { -1 } else { value as i64 }
}

/// Resize an 8-bit grayscale image with Pillow's `NEAREST` mapping.
///
/// Pillow routes nearest-neighbour resize through its affine scaler, which
/// accumulates the source coordinate per output pixel in `f64`.
pub fn resize_gray_nearest(image: &GrayImage, width: u32, height: u32) -> GrayImage {
    let in_w = image.width() as usize;
    let in_h = image.height() as usize;
    let out_w = width as usize;
    let out_h = height as usize;
    if in_w == out_w && in_h == out_h {
        return image.clone();
    }
    if in_w == 0 || in_h == 0 || out_w == 0 || out_h == 0 {
        return GrayImage::new(width, height);
    }

    let a0 = in_w as f64 / out_w as f64;
    let a4 = in_h as f64 / out_h as f64;
    let mut xmap = vec![None; out_w];
    let mut xo = a0 * 0.5;
    for slot in &mut xmap {
        let xi = coord(xo);
        if xi >= 0 && xi < in_w as i64 {
            *slot = Some(xi as usize);
        }
        xo += a0;
    }

    let src = image.as_raw();
    let mut out = vec![0u8; out_w * out_h];
    let mut ymap = vec![None; out_h];
    let mut yo = a4 * 0.5;
    for slot in &mut ymap {
        let yi = coord(yo);
        if yi >= 0 && yi < in_h as i64 {
            *slot = Some(yi as usize);
        }
        yo += a4;
    }
    let compute_row = |y: usize, out_row: &mut [u8]| {
        if let Some(yi) = ymap[y] {
            let in_row = &src[yi * in_w..(yi + 1) * in_w];
            for (x, &maybe_xi) in xmap.iter().enumerate() {
                if let Some(xi) = maybe_xi {
                    out_row[x] = in_row[xi];
                }
            }
        }
    };
    let parallel =
        in_w * in_h >= PARALLEL_PIXEL_THRESHOLD && out_w * out_h >= PARALLEL_PIXEL_THRESHOLD;
    if parallel {
        out.par_chunks_mut(out_w)
            .enumerate()
            .for_each(|(y, out_row)| compute_row(y, out_row));
    } else {
        for (y, out_row) in out.chunks_mut(out_w).enumerate() {
            compute_row(y, out_row);
        }
    }
    to_gray_image(out, width, height)
}

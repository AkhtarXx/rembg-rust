//! Closed-form alpha matting and multilevel foreground estimation.

use image::{GrayImage, RgbImage};

use crate::error::{RembgError, Result};

pub use crate::postprocess::trimap_from_mask;

/// Trimap foreground threshold (`0.9 * 255`).
const FG_TRIMAP_THRESHOLD: u8 = 230;
/// Trimap background threshold (`0.1 * 255`).
const BG_TRIMAP_THRESHOLD: u8 = 25;
/// Regularization of the local color covariance (pymatting default).
const LAPLACIAN_EPSILON: f64 = 1e-7;
/// Relative residual tolerance of the conjugate gradient solver.
const CG_RTOL: f64 = 1e-7;
/// Absolute residual tolerance of the conjugate gradient solver (pymatting default).
const CG_ATOL: f64 = 0.0;
/// Hard iteration bound for the conjugate gradient solver.
const CG_MAX_ITERATIONS: usize = 10_000;

const ML_REGULARIZATION: f32 = 1e-5;
const ML_GRADIENT_WEIGHT: f32 = 1.0;
const ML_SMALL_SIZE: usize = 32;
const ML_SMALL_ITERATIONS: usize = 10;
const ML_BIG_ITERATIONS: usize = 2;

const ML_DX: [isize; 4] = [-1, 1, 0, 0];
const ML_DY: [isize; 4] = [0, 0, -1, 1];

/// One 3x3 matting window: center coordinates, the inverse local color
/// covariance packed as `[m00, m01, m02, m11, m12, m22]`, and the centered
/// colors computed once when the window is built.
struct Window {
    x: u32,
    y: u32,
    m: [f64; 6],
    centered: [[f64; 3]; 9],
}

/// Compute centered window colors for the 3x3 window centered at `(cx, cy)`.
fn centered_window_colors(image: &[[f64; 3]], width: usize, cx: usize, cy: usize) -> [[f64; 3]; 9] {
    let mut mean = [0.0_f64; 3];
    for dy in 0..3 {
        let row = (cy + dy - 1) * width;
        for dx in 0..3 {
            let pixel = image[row + cx + dx - 1];
            mean[0] += pixel[0];
            mean[1] += pixel[1];
            mean[2] += pixel[2];
        }
    }
    mean[0] /= 9.0;
    mean[1] /= 9.0;
    mean[2] /= 9.0;

    let mut centered = [[0.0_f64; 3]; 9];
    let mut k = 0;
    for dy in 0..3 {
        let row = (cy + dy - 1) * width;
        for dx in 0..3 {
            let pixel = image[row + cx + dx - 1];
            centered[k] = [pixel[0] - mean[0], pixel[1] - mean[1], pixel[2] - mean[2]];
            k += 1;
        }
    }
    centered
}

/// Apply the matting Laplacian (sum of all non-skipped 3x3 window
/// contributions) to `v`, writing the result into `out`.
fn apply_laplacian(v: &[f64], out: &mut [f64], width: usize, windows: &[Window]) {
    out.fill(0.0);
    let inv_area = 1.0 / 9.0;

    for window in windows {
        let cx = window.x as usize;
        let cy = window.y as usize;
        let centered = &window.centered;
        let m = window.m;

        let mut sum_v = 0.0_f64;
        let mut sum_cv = [0.0_f64; 3];
        let mut k = 0;
        for dy in 0..3 {
            let row = (cy + dy - 1) * width;
            for dx in 0..3 {
                let vk = v[row + cx + dx - 1];
                sum_v += vk;
                sum_cv[0] += centered[k][0] * vk;
                sum_cv[1] += centered[k][1] * vk;
                sum_cv[2] += centered[k][2] * vk;
                k += 1;
            }
        }

        let q0 = m[0] * sum_cv[0] + m[1] * sum_cv[1] + m[2] * sum_cv[2];
        let q1 = m[1] * sum_cv[0] + m[3] * sum_cv[1] + m[4] * sum_cv[2];
        let q2 = m[2] * sum_cv[0] + m[4] * sum_cv[1] + m[5] * sum_cv[2];

        let mut k = 0;
        for dy in 0..3 {
            let row = (cy + dy - 1) * width;
            for dx in 0..3 {
                let idx = row + cx + dx - 1;
                let c = centered[k];
                let temp = c[0] * q0 + c[1] * q1 + c[2] * q2;
                out[idx] += v[idx] - inv_area * (sum_v + temp);
                k += 1;
            }
        }
    }
}

/// Dot product of two equal-length vectors.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    for (x, y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

/// Solve `L_U x = b` for the unknown pixels with Jacobi-preconditioned
/// conjugate gradient.
fn solve_unknowns(
    unknown_pixels: &[usize],
    inv_diag: &[f64],
    b: &[f64],
    width: usize,
    n: usize,
    windows: &[Window],
) -> Result<Vec<f64>> {
    let m = unknown_pixels.len();
    let mut x = vec![0.0_f64; m];
    let mut r = b.to_vec();
    let norm_b = dot(&r, &r).sqrt();
    if !norm_b.is_finite() {
        return Err(RembgError::Matting(
            "non-finite right-hand side in alpha solve".into(),
        ));
    }
    if norm_b == 0.0 {
        return Ok(x);
    }

    let mut z = vec![0.0_f64; m];
    for k in 0..m {
        z[k] = inv_diag[k] * r[k];
    }
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    if !rz.is_finite() || rz <= 0.0 {
        return Err(RembgError::Matting(
            "preconditioned residual is not positive".into(),
        ));
    }

    let mut full_v = vec![0.0_f64; n];
    let mut full_out = vec![0.0_f64; n];
    let mut ap = vec![0.0_f64; m];
    let mut converged = false;

    for _ in 0..CG_MAX_ITERATIONS {
        full_v.fill(0.0);
        for (k, &pixel) in unknown_pixels.iter().enumerate() {
            full_v[pixel] = p[k];
        }
        apply_laplacian(&full_v, &mut full_out, width, windows);
        for (k, &pixel) in unknown_pixels.iter().enumerate() {
            ap[k] = full_out[pixel];
        }

        let pap = dot(&p, &ap);
        if !pap.is_finite() || pap <= 0.0 {
            return Err(RembgError::Matting(
                "conjugate gradient breakdown (non-positive curvature)".into(),
            ));
        }
        let step = rz / pap;
        if !step.is_finite() {
            return Err(RembgError::Matting(
                "conjugate gradient produced a non-finite step".into(),
            ));
        }
        for k in 0..m {
            x[k] += step * p[k];
            r[k] -= step * ap[k];
        }

        let norm_r = dot(&r, &r).sqrt();
        if !norm_r.is_finite() {
            return Err(RembgError::Matting(
                "conjugate gradient produced a non-finite residual".into(),
            ));
        }
        if norm_r < CG_ATOL || norm_r < CG_RTOL * norm_b {
            converged = true;
            break;
        }

        for k in 0..m {
            z[k] = inv_diag[k] * r[k];
        }
        let rz_new = dot(&r, &z);
        if !rz_new.is_finite() || rz_new <= 0.0 {
            return Err(RembgError::Matting(
                "conjugate gradient breakdown (preconditioned residual)".into(),
            ));
        }
        let beta = rz_new / rz;
        if !beta.is_finite() {
            return Err(RembgError::Matting(
                "conjugate gradient produced a non-finite direction".into(),
            ));
        }
        for k in 0..m {
            p[k] = z[k] + beta * p[k];
        }
        rz = rz_new;
    }

    if !converged {
        return Err(RembgError::Matting(format!(
            "conjugate gradient did not converge within {CG_MAX_ITERATIONS} iterations"
        )));
    }
    if x.iter().any(|value| !value.is_finite()) {
        return Err(RembgError::Matting(
            "solver produced non-finite alpha values".into(),
        ));
    }
    Ok(x)
}

/// Build all non-skipped matting windows and accumulate the Laplacian diagonal.
fn build_windows(
    image: &[[f64; 3]],
    width: usize,
    height: usize,
    is_known: &[bool],
) -> Result<(Vec<Window>, Vec<f64>)> {
    let mut windows: Vec<Window> = Vec::new();
    let mut diagonal = vec![0.0_f64; width * height];

    if height >= 3 && width >= 3 {
        for cy in 1..height - 1 {
            for cx in 1..width - 1 {
                let mut all_known = true;
                for dy in 0..3 {
                    let row = (cy + dy - 1) * width;
                    for dx in 0..3 {
                        if !is_known[row + cx + dx - 1] {
                            all_known = false;
                        }
                    }
                }
                if all_known {
                    continue;
                }

                let centered = centered_window_colors(image, width, cx, cy);

                let mut a00 = LAPLACIAN_EPSILON;
                let mut a01 = 0.0_f64;
                let mut a02 = 0.0_f64;
                let mut a11 = LAPLACIAN_EPSILON;
                let mut a12 = 0.0_f64;
                let mut a22 = LAPLACIAN_EPSILON;
                for c in &centered {
                    a00 += c[0] * c[0];
                    a01 += c[0] * c[1];
                    a02 += c[0] * c[2];
                    a11 += c[1] * c[1];
                    a12 += c[1] * c[2];
                    a22 += c[2] * c[2];
                }
                a00 /= 9.0;
                a01 /= 9.0;
                a02 /= 9.0;
                a11 /= 9.0;
                a12 /= 9.0;
                a22 /= 9.0;

                let det = a00 * (a11 * a22 - a12 * a12) - a01 * (a01 * a22 - a12 * a02)
                    + a02 * (a01 * a12 - a11 * a02);
                if !det.is_finite() || det <= 0.0 {
                    return Err(RembgError::Matting(
                        "singular local color covariance".into(),
                    ));
                }
                let inv_det = 1.0 / det;
                let m00 = (a11 * a22 - a12 * a12) * inv_det;
                let m01 = (a02 * a12 - a01 * a22) * inv_det;
                let m02 = (a01 * a12 - a02 * a11) * inv_det;
                let m11 = (a00 * a22 - a02 * a02) * inv_det;
                let m12 = (a01 * a02 - a00 * a12) * inv_det;
                let m22 = (a00 * a11 - a01 * a01) * inv_det;

                if !(m00.is_finite()
                    && m01.is_finite()
                    && m02.is_finite()
                    && m11.is_finite()
                    && m12.is_finite()
                    && m22.is_finite())
                {
                    return Err(RembgError::Matting(
                        "non-finite inverse color covariance".into(),
                    ));
                }

                for (k, c) in centered.iter().enumerate() {
                    let p0 = m00 * c[0] + m01 * c[1] + m02 * c[2];
                    let p1 = m01 * c[0] + m11 * c[1] + m12 * c[2];
                    let p2 = m02 * c[0] + m12 * c[1] + m22 * c[2];
                    let temp = c[0] * p0 + c[1] * p1 + c[2] * p2;
                    let dy = k / 3;
                    let dx = k % 3;
                    let idx = (cy + dy - 1) * width + cx + dx - 1;
                    diagonal[idx] += 1.0 - (1.0 + temp) / 9.0;
                }

                windows.push(Window {
                    x: cx as u32,
                    y: cy as u32,
                    m: [m00, m01, m02, m11, m12, m22],
                    centered,
                });
            }
        }
    }

    Ok((windows, diagonal))
}

/// Estimate alpha from an RGB image and trimap using closed-form matting.
///
/// `image` is 8-bit RGB and `trimap` uses 0 (background), 128 (unknown) and
/// 255 (foreground). Returns `width * height` alpha values in `[0, 1]`.
pub fn estimate_alpha_cf(image: &RgbImage, trimap: &GrayImage) -> Result<Vec<f32>> {
    let (width_u32, height_u32) = image.dimensions();
    let (trimap_width, trimap_height) = trimap.dimensions();
    if width_u32 != trimap_width || height_u32 != trimap_height {
        return Err(RembgError::Matting(format!(
            "trimap dimensions {trimap_width}x{trimap_height} do not match image dimensions {width_u32}x{height_u32}"
        )));
    }

    let width = width_u32 as usize;
    let height = height_u32 as usize;
    let n = width * height;
    if n == 0 {
        return Ok(Vec::new());
    }

    let image_f: Vec<[f64; 3]> = image
        .pixels()
        .map(|pixel| {
            [
                f64::from(pixel[0]) / 255.0,
                f64::from(pixel[1]) / 255.0,
                f64::from(pixel[2]) / 255.0,
            ]
        })
        .collect();

    let mut is_fg = vec![false; n];
    let mut is_known = vec![false; n];
    let mut unknown_pixels = Vec::new();
    let mut alpha = vec![0.0_f32; n];
    let mut foreground_count = 0usize;
    let mut background_count = 0usize;

    for (index, pixel) in trimap.pixels().enumerate() {
        let value = pixel[0];
        if value >= FG_TRIMAP_THRESHOLD {
            is_fg[index] = true;
            is_known[index] = true;
            alpha[index] = 1.0;
            foreground_count += 1;
        } else if value <= BG_TRIMAP_THRESHOLD {
            is_known[index] = true;
            background_count += 1;
        } else {
            unknown_pixels.push(index);
        }
    }

    // pymatting's `trimap_split` refuses trimaps missing either certain region.
    // rembg relies on that ValueError to fall back to decontaminated cutouts.
    if background_count == 0 {
        return Err(RembgError::Matting(
            "Trimap did not contain background values (values <= 0.1)".into(),
        ));
    }
    if foreground_count == 0 {
        return Err(RembgError::Matting(
            "Trimap did not contain foreground values (values >= 0.9)".into(),
        ));
    }

    // Nothing to solve when every pixel is fixed by the trimap.
    if unknown_pixels.is_empty() {
        return Ok(alpha);
    }

    let (windows, diagonal) = build_windows(&image_f, width, height, &is_known)?;

    // Without any full 3x3 window the Laplacian is zero; the unknown system
    // has a zero right-hand side and its minimum-norm solution is zero.
    if windows.is_empty() {
        return Ok(alpha);
    }

    let mut foreground_indicator = vec![0.0_f64; n];
    for index in 0..n {
        if is_fg[index] {
            foreground_indicator[index] = 1.0;
        }
    }
    let mut laplacian_fg = vec![0.0_f64; n];
    apply_laplacian(&foreground_indicator, &mut laplacian_fg, width, &windows);

    let m = unknown_pixels.len();
    let mut b = vec![0.0_f64; m];
    let mut inv_diag = vec![1.0_f64; m];
    for (k, &pixel) in unknown_pixels.iter().enumerate() {
        b[k] = -laplacian_fg[pixel];
        if !b[k].is_finite() {
            return Err(RembgError::Matting(
                "non-finite right-hand side in alpha solve".into(),
            ));
        }
        let d = diagonal[pixel];
        if !d.is_finite() || d < 0.0 {
            return Err(RembgError::Matting(
                "invalid matting Laplacian diagonal".into(),
            ));
        }
        if d > 0.0 {
            inv_diag[k] = 1.0 / d;
        }
    }

    let solution = solve_unknowns(&unknown_pixels, &inv_diag, &b, width, n, &windows)?;

    for (k, &pixel) in unknown_pixels.iter().enumerate() {
        let value = solution[k];
        if !value.is_finite() {
            return Err(RembgError::Matting(
                "solver produced non-finite alpha values".into(),
            ));
        }
        alpha[pixel] = value.clamp(0.0, 1.0) as f32;
    }

    Ok(alpha)
}

fn nearest_index_map(src_len: usize, dst_len: usize) -> Vec<usize> {
    (0..dst_len)
        .map(|dst| (dst * src_len / dst_len).min(src_len - 1))
        .collect()
}

/// Nearest-neighbor resize of a multichannel image, matching pymatting's
/// integer mapping `src = dst * src_size / dst_size`.
fn resize_nearest_rgb(
    src: &[[f32; 3]],
    src_width: usize,
    src_height: usize,
    dst_width: usize,
    dst_height: usize,
) -> Vec<[f32; 3]> {
    let mut dst = vec![[0.0_f32; 3]; dst_width * dst_height];
    let src_xs = nearest_index_map(src_width, dst_width);
    let src_ys = nearest_index_map(src_height, dst_height);
    for (y, &src_y) in src_ys.iter().enumerate() {
        let src_row = src_y * src_width;
        let dst_row = y * dst_width;
        for x in 0..dst_width {
            dst[dst_row + x] = src[src_row + src_xs[x]];
        }
    }
    dst
}

/// Nearest-neighbor resize of a scalar image.
fn resize_nearest_scalar(
    src: &[f32],
    src_width: usize,
    src_height: usize,
    dst_width: usize,
    dst_height: usize,
) -> Vec<f32> {
    let mut dst = vec![0.0_f32; dst_width * dst_height];
    let src_xs = nearest_index_map(src_width, dst_width);
    let src_ys = nearest_index_map(src_height, dst_height);
    for (y, &src_y) in src_ys.iter().enumerate() {
        let src_row = src_y * src_width;
        let dst_row = y * dst_width;
        for x in 0..dst_width {
            dst[dst_row + x] = src[src_row + src_xs[x]];
        }
    }
    dst
}

/// Estimate the foreground color for each pixel using multilevel propagation.
///
/// `image` is 8-bit RGB and `alpha` holds normalized coverage values in
/// `[0, 1]`. Returns normalized RGB foreground colors in `[0, 1]`.
pub fn estimate_foreground_ml(image: &RgbImage, alpha: &[f32]) -> Vec<[f32; 3]> {
    let (width_u32, height_u32) = image.dimensions();
    let width0 = width_u32 as usize;
    let height0 = height_u32 as usize;
    let n = width0 * height0;
    if n == 0 {
        return Vec::new();
    }
    if alpha.len() != n {
        return vec![[0.0_f32; 3]; n];
    }

    let input_image: Vec<[f32; 3]> = image
        .pixels()
        .map(|pixel| {
            [
                f32::from(pixel[0]) / 255.0,
                f32::from(pixel[1]) / 255.0,
                f32::from(pixel[2]) / 255.0,
            ]
        })
        .collect();
    let input_alpha: Vec<f32> = alpha
        .iter()
        .map(|&value| {
            if value.is_finite() {
                value.clamp(0.0, 1.0)
            } else {
                0.0
            }
        })
        .collect();

    // Mean foreground/background colors initialize the 1x1 coarsest level.
    let mut f_mean = [0.0_f32; 3];
    let mut b_mean = [0.0_f32; 3];
    let mut f_count = 0_u64;
    let mut b_count = 0_u64;
    for index in 0..n {
        let a = input_alpha[index];
        if a > 0.9 {
            for c in 0..3 {
                f_mean[c] += input_image[index][c];
            }
            f_count += 1;
        }
        if a < 0.1 {
            for c in 0..3 {
                b_mean[c] += input_image[index][c];
            }
            b_count += 1;
        }
    }
    let f_denom = f_count as f32 + 1e-5;
    let b_denom = b_count as f32 + 1e-5;
    for c in 0..3 {
        f_mean[c] /= f_denom;
        b_mean[c] /= b_denom;
    }

    let mut f_prev = vec![f_mean];
    let mut b_prev = vec![b_mean];
    let mut w_prev = 1_usize;
    let mut h_prev = 1_usize;

    let max_dim = width0.max(height0);
    let n_levels = if max_dim <= 1 {
        1_usize
    } else {
        ((max_dim - 1).ilog2() + 1) as usize
    };

    for i_level in 0..=n_levels {
        let fraction = i_level as f64 / n_levels as f64;
        let w = ((width0 as f64).powf(fraction).round_ties_even() as usize).max(1);
        let h = ((height0 as f64).powf(fraction).round_ties_even() as usize).max(1);

        let level_image = resize_nearest_rgb(&input_image, width0, height0, w, h);
        let level_alpha = resize_nearest_scalar(&input_alpha, width0, height0, w, h);
        let mut f = resize_nearest_rgb(&f_prev, w_prev, h_prev, w, h);
        let mut b = resize_nearest_rgb(&b_prev, w_prev, h_prev, w, h);

        let n_iter = if w <= ML_SMALL_SIZE && h <= ML_SMALL_SIZE {
            ML_SMALL_ITERATIONS
        } else {
            ML_BIG_ITERATIONS
        };

        for _ in 0..n_iter {
            for y in 0..h {
                for x in 0..w {
                    let index = y * w + x;
                    let a0 = level_alpha[index];
                    let a1 = 1.0 - a0;

                    let mut a00 = a0 * a0;
                    let a01 = a0 * a1;
                    let mut a11 = a1 * a1;

                    let mut rhs_f = [0.0_f32; 3];
                    let mut rhs_b = [0.0_f32; 3];
                    for c in 0..3 {
                        rhs_f[c] = a0 * level_image[index][c];
                        rhs_b[c] = a1 * level_image[index][c];
                    }

                    for d in 0..4 {
                        let x2 = (x as isize + ML_DX[d]).clamp(0, w as isize - 1) as usize;
                        let y2 = (y as isize + ML_DY[d]).clamp(0, h as isize - 1) as usize;
                        let neighbor = y2 * w + x2;

                        let gradient = (a0 - level_alpha[neighbor]).abs();
                        let da = ML_REGULARIZATION + ML_GRADIENT_WEIGHT * gradient;

                        a00 += da;
                        a11 += da;
                        for c in 0..3 {
                            rhs_f[c] += da * f[neighbor][c];
                            rhs_b[c] += da * b[neighbor][c];
                        }
                    }

                    let determinant = a00 * a11 - a01 * a01;
                    let inv_det = 1.0 / determinant;
                    let b00 = inv_det * a11;
                    let b01 = inv_det * (-a01);
                    let b11 = inv_det * a00;

                    for c in 0..3 {
                        let f_c = (b00 * rhs_f[c] + b01 * rhs_b[c]).clamp(0.0, 1.0);
                        let b_c = (b01 * rhs_f[c] + b11 * rhs_b[c]).clamp(0.0, 1.0);
                        f[index][c] = f_c;
                        b[index][c] = b_c;
                    }
                }
            }
        }

        f_prev = f;
        b_prev = b;
        w_prev = w;
        h_prev = h;
    }

    f_prev
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestRng {
        state: u64,
    }

    impl TestRng {
        fn new(seed: u64) -> Self {
            Self { state: seed }
        }

        fn next_u64(&mut self) -> u64 {
            self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn next_f64(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)
        }
    }

    fn reference_apply_laplacian(
        v: &[f64],
        out: &mut [f64],
        image: &[[f64; 3]],
        width: usize,
        windows: &[Window],
    ) {
        out.fill(0.0);
        let inv_area = 1.0 / 9.0;
        for window in windows {
            let cx = window.x as usize;
            let cy = window.y as usize;
            let centered = centered_window_colors(image, width, cx, cy);
            let m = window.m;

            let mut sum_v = 0.0_f64;
            let mut sum_cv = [0.0_f64; 3];
            let mut k = 0;
            for dy in 0..3 {
                let row = (cy + dy - 1) * width;
                for dx in 0..3 {
                    let vk = v[row + cx + dx - 1];
                    sum_v += vk;
                    sum_cv[0] += centered[k][0] * vk;
                    sum_cv[1] += centered[k][1] * vk;
                    sum_cv[2] += centered[k][2] * vk;
                    k += 1;
                }
            }

            let q0 = m[0] * sum_cv[0] + m[1] * sum_cv[1] + m[2] * sum_cv[2];
            let q1 = m[1] * sum_cv[0] + m[3] * sum_cv[1] + m[4] * sum_cv[2];
            let q2 = m[2] * sum_cv[0] + m[4] * sum_cv[1] + m[5] * sum_cv[2];

            let mut k = 0;
            for dy in 0..3 {
                let row = (cy + dy - 1) * width;
                for dx in 0..3 {
                    let idx = row + cx + dx - 1;
                    let c = centered[k];
                    let temp = c[0] * q0 + c[1] * q1 + c[2] * q2;
                    out[idx] += v[idx] - inv_area * (sum_v + temp);
                    k += 1;
                }
            }
        }
    }

    fn reference_solve_unknowns(
        unknown_pixels: &[usize],
        inv_diag: &[f64],
        b: &[f64],
        image: &[[f64; 3]],
        width: usize,
        n: usize,
        windows: &[Window],
    ) -> Result<Vec<f64>> {
        let m = unknown_pixels.len();
        let mut x = vec![0.0_f64; m];
        let mut r = b.to_vec();
        let norm_b = dot(&r, &r).sqrt();
        if !norm_b.is_finite() {
            return Err(RembgError::Matting(
                "non-finite right-hand side in alpha solve".into(),
            ));
        }
        if norm_b == 0.0 {
            return Ok(x);
        }

        let mut z = vec![0.0_f64; m];
        for k in 0..m {
            z[k] = inv_diag[k] * r[k];
        }
        let mut p = z.clone();
        let mut rz = dot(&r, &z);
        if !rz.is_finite() || rz <= 0.0 {
            return Err(RembgError::Matting(
                "preconditioned residual is not positive".into(),
            ));
        }

        let mut full_v = vec![0.0_f64; n];
        let mut full_out = vec![0.0_f64; n];
        let mut ap = vec![0.0_f64; m];
        let mut converged = false;

        for _ in 0..CG_MAX_ITERATIONS {
            full_v.fill(0.0);
            for (k, &pixel) in unknown_pixels.iter().enumerate() {
                full_v[pixel] = p[k];
            }
            reference_apply_laplacian(&full_v, &mut full_out, image, width, windows);
            for (k, &pixel) in unknown_pixels.iter().enumerate() {
                ap[k] = full_out[pixel];
            }

            let pap = dot(&p, &ap);
            if !pap.is_finite() || pap <= 0.0 {
                return Err(RembgError::Matting(
                    "conjugate gradient breakdown (non-positive curvature)".into(),
                ));
            }
            let step = rz / pap;
            if !step.is_finite() {
                return Err(RembgError::Matting(
                    "conjugate gradient produced a non-finite step".into(),
                ));
            }
            for k in 0..m {
                x[k] += step * p[k];
                r[k] -= step * ap[k];
            }

            let norm_r = dot(&r, &r).sqrt();
            if !norm_r.is_finite() {
                return Err(RembgError::Matting(
                    "conjugate gradient produced a non-finite residual".into(),
                ));
            }
            if norm_r < CG_ATOL || norm_r < CG_RTOL * norm_b {
                converged = true;
                break;
            }

            for k in 0..m {
                z[k] = inv_diag[k] * r[k];
            }
            let rz_new = dot(&r, &z);
            if !rz_new.is_finite() || rz_new <= 0.0 {
                return Err(RembgError::Matting(
                    "conjugate gradient breakdown (preconditioned residual)".into(),
                ));
            }
            let beta = rz_new / rz;
            if !beta.is_finite() {
                return Err(RembgError::Matting(
                    "conjugate gradient produced a non-finite direction".into(),
                ));
            }
            for k in 0..m {
                p[k] = z[k] + beta * p[k];
            }
            rz = rz_new;
        }

        if !converged {
            return Err(RembgError::Matting(format!(
                "conjugate gradient did not converge within {CG_MAX_ITERATIONS} iterations"
            )));
        }
        Ok(x)
    }

    fn test_image(width: usize, height: usize) -> Vec<[f64; 3]> {
        let mut rng = TestRng::new(0xCAFE);
        (0..width * height)
            .map(|_| [rng.next_f64(), rng.next_f64(), rng.next_f64()])
            .collect()
    }

    #[test]
    fn window_cache_apply_laplacian_is_bit_exact() {
        let width = 11;
        let height = 9;
        let image = test_image(width, height);
        let is_known: Vec<bool> = (0..width * height).map(|i| i % 5 == 0).collect();
        let (windows, _diagonal) = build_windows(&image, width, height, &is_known).unwrap();
        assert!(!windows.is_empty());

        let mut rng = TestRng::new(0xA11CE);
        let v: Vec<f64> = (0..width * height)
            .map(|_| rng.next_f64() * 2.0 - 1.0)
            .collect();
        let mut actual = vec![0.0; width * height];
        let mut expected = vec![0.0; width * height];
        apply_laplacian(&v, &mut actual, width, &windows);
        reference_apply_laplacian(&v, &mut expected, &image, width, &windows);

        let actual_bits: Vec<u64> = actual.iter().map(|value| value.to_bits()).collect();
        let expected_bits: Vec<u64> = expected.iter().map(|value| value.to_bits()).collect();
        assert_eq!(actual_bits, expected_bits);
    }

    #[test]
    fn cached_window_solver_matches_reference_alpha_vector() {
        let width = 12;
        let height = 10;
        let image = test_image(width, height);
        let n = width * height;
        let is_known: Vec<bool> = (0..n)
            .map(|index| {
                let x = index % width;
                x < 2 || x >= width - 2
            })
            .collect();
        let (windows, diagonal) = build_windows(&image, width, height, &is_known).unwrap();
        assert!(!windows.is_empty());

        let mut foreground_indicator = vec![0.0_f64; n];
        for index in 0..n {
            if is_known[index] && index % width < 2 {
                foreground_indicator[index] = 1.0;
            }
        }
        let mut laplacian_fg = vec![0.0_f64; n];
        apply_laplacian(&foreground_indicator, &mut laplacian_fg, width, &windows);

        let unknown_pixels: Vec<usize> = (0..n).filter(|&index| !is_known[index]).collect();
        let m = unknown_pixels.len();
        let mut b = vec![0.0_f64; m];
        let mut inv_diag = vec![1.0_f64; m];
        for (k, &pixel) in unknown_pixels.iter().enumerate() {
            b[k] = -laplacian_fg[pixel];
            if diagonal[pixel] > 0.0 {
                inv_diag[k] = 1.0 / diagonal[pixel];
            }
        }

        let actual = solve_unknowns(&unknown_pixels, &inv_diag, &b, width, n, &windows).unwrap();
        let expected =
            reference_solve_unknowns(&unknown_pixels, &inv_diag, &b, &image, width, n, &windows)
                .unwrap();
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(expected.iter()) {
            assert_eq!(a.to_bits(), e.to_bits());
        }
    }

    fn reference_resize_rgb(
        src: &[[f32; 3]],
        src_width: usize,
        src_height: usize,
        dst_width: usize,
        dst_height: usize,
    ) -> Vec<[f32; 3]> {
        let mut dst = vec![[0.0_f32; 3]; dst_width * dst_height];
        for y in 0..dst_height {
            let src_y = (y * src_height / dst_height).min(src_height - 1);
            for x in 0..dst_width {
                let src_x = (x * src_width / dst_width).min(src_width - 1);
                dst[y * dst_width + x] = src[src_y * src_width + src_x];
            }
        }
        dst
    }

    fn reference_resize_scalar(
        src: &[f32],
        src_width: usize,
        src_height: usize,
        dst_width: usize,
        dst_height: usize,
    ) -> Vec<f32> {
        let mut dst = vec![0.0_f32; dst_width * dst_height];
        for y in 0..dst_height {
            let src_y = (y * src_height / dst_height).min(src_height - 1);
            for x in 0..dst_width {
                let src_x = (x * src_width / dst_width).min(src_width - 1);
                dst[y * dst_width + x] = src[src_y * src_width + src_x];
            }
        }
        dst
    }

    #[test]
    fn nearest_resize_maps_match_reference_bit_exact() {
        let mut rng = TestRng::new(0x5EED);
        let cases = [
            (1, 1, 3, 5),
            (7, 5, 2, 3),
            (4, 4, 4, 4),
            (13, 7, 5, 11),
            (5, 11, 13, 7),
        ];
        for (src_width, src_height, dst_width, dst_height) in cases {
            let src_rgb: Vec<[f32; 3]> = (0..src_width * src_height)
                .map(|_| {
                    [
                        rng.next_f64() as f32,
                        rng.next_f64() as f32,
                        rng.next_f64() as f32,
                    ]
                })
                .collect();
            let src_scalar: Vec<f32> = (0..src_width * src_height)
                .map(|_| rng.next_f64() as f32)
                .collect();

            let actual_rgb =
                resize_nearest_rgb(&src_rgb, src_width, src_height, dst_width, dst_height);
            let expected_rgb =
                reference_resize_rgb(&src_rgb, src_width, src_height, dst_width, dst_height);
            for (a, e) in actual_rgb.iter().zip(expected_rgb.iter()) {
                for c in 0..3 {
                    assert_eq!(a[c].to_bits(), e[c].to_bits());
                }
            }

            let actual_scalar =
                resize_nearest_scalar(&src_scalar, src_width, src_height, dst_width, dst_height);
            let expected_scalar =
                reference_resize_scalar(&src_scalar, src_width, src_height, dst_width, dst_height);
            let actual_bits: Vec<u32> = actual_scalar.iter().map(|v| v.to_bits()).collect();
            let expected_bits: Vec<u32> = expected_scalar.iter().map(|v| v.to_bits()).collect();
            assert_eq!(actual_bits, expected_bits);
        }
    }

    #[test]
    fn cg_constants_match_pymatting_defaults() {
        assert_eq!(CG_RTOL, 1e-7);
        assert_eq!(CG_ATOL, 0.0);
    }
}

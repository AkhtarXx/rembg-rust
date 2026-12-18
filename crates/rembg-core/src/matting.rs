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
/// Absolute discard threshold of the incomplete Cholesky factorization.
const ICHOL_DISCARD_THRESHOLD: f64 = 1e-4;
/// Relative discard threshold of the incomplete Cholesky factorization.
const ICHOL_RELATIVE_DISCARD_THRESHOLD: f64 = 0.0;
/// Maximum number of non-zero entries allowed in the incomplete Cholesky factor.
const ICHOL_MAX_NNZ: usize = 250_000_000;
/// Diagonal shifts tried in order when the incomplete Cholesky factorization
/// is not positive definite (pymatting defaults).
const ICHOL_SHIFTS: [f64; 12] = [
    0.0, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5,
];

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

/// Invert the regularized local color covariance of a 3x3 window, matching
/// pymatting's `cf_laplacian` arithmetic exactly. The returned entries are
/// `[m00, m01, m02, m11, m12, m22]`.
fn window_inverse_covariance(centered: &[[f64; 3]; 9]) -> Result<[f64; 6]> {
    let mut a00 = LAPLACIAN_EPSILON;
    let mut a01 = 0.0_f64;
    let mut a02 = 0.0_f64;
    let mut a11 = LAPLACIAN_EPSILON;
    let mut a12 = 0.0_f64;
    let mut a22 = LAPLACIAN_EPSILON;
    for c in centered {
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

    // This determinant expression matches pymatting's sign convention.
    let det = a00 * a12 * a12 + a01 * a01 * a22 + a02 * a02 * a11
        - a00 * a11 * a22
        - 2.0 * a01 * a02 * a12;
    if !det.is_finite() || det >= 0.0 {
        return Err(RembgError::Matting(
            "singular local color covariance".into(),
        ));
    }
    let inv_det = 1.0 / det;
    let m00 = (a12 * a12 - a11 * a22) * inv_det;
    let m01 = (a01 * a22 - a02 * a12) * inv_det;
    let m02 = (a02 * a11 - a01 * a12) * inv_det;
    let m11 = (a02 * a02 - a00 * a22) * inv_det;
    let m12 = (a00 * a12 - a01 * a02) * inv_det;
    let m22 = (a01 * a01 - a00 * a11) * inv_det;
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
    Ok([m00, m01, m02, m11, m12, m22])
}

/// Check whether every pixel of the 3x3 window centered at `(cx, cy)` is known.
fn window_is_all_known(is_known: &[bool], width: usize, cx: usize, cy: usize) -> bool {
    for dy in 0..3 {
        let row = (cy + dy - 1) * width;
        for dx in 0..3 {
            if !is_known[row + cx + dx - 1] {
                return false;
            }
        }
    }
    true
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

/// Sparse matrix in compressed sparse row format.
struct CsrMatrix {
    n: usize,
    indptr: Vec<usize>,
    indices: Vec<usize>,
    values: Vec<f64>,
}

impl CsrMatrix {
    /// Sparse matrix-vector product `out = self * x`, accumulating each row
    /// in stored column order.
    fn matvec(&self, x: &[f64], out: &mut [f64]) {
        for (row, out_row) in out.iter_mut().enumerate().take(self.n) {
            let mut sum = 0.0_f64;
            for k in self.indptr[row]..self.indptr[row + 1] {
                sum += self.values[k] * x[self.indices[k]];
            }
            *out_row = sum;
        }
    }
}

/// Sparse unknown-pixel system `L_U x = b`.
struct SparseSystem {
    matrix: CsrMatrix,
    b: Vec<f64>,
}

enum IcholFailure {
    NotPositiveDefinite,
    TooManyNonzeros,
}

/// Incomplete Cholesky factor `L` in compressed sparse column format.
struct IcholFactor {
    n: usize,
    values: Vec<f64>,
    indices: Vec<usize>,
    indptr: Vec<usize>,
}

impl IcholFactor {
    /// Apply the preconditioner `M^-1 r = L^-T L^-1 r` in place into `out`.
    fn apply(&self, rhs: &[f64], out: &mut [f64]) {
        out.copy_from_slice(rhs);
        let n = self.n;
        for j in 0..n {
            let start = self.indptr[j];
            let end = self.indptr[j + 1];
            let l_jj = self.values[start];
            let temp = out[j] / l_jj;
            out[j] = temp;
            for k in start + 1..end {
                let i = self.indices[k];
                let l_ij = self.values[k];
                out[i] -= l_ij * temp;
            }
        }
        for i in (0..n).rev() {
            let start = self.indptr[i];
            let end = self.indptr[i + 1];
            let mut sum = out[i];
            for k in start + 1..end {
                let j = self.indices[k];
                let l_ji = self.values[k];
                sum -= l_ji * out[j];
            }
            let l_ii = self.values[start];
            out[i] = sum / l_ii;
        }
    }
}

/// One attempt at pymatting's thresholded incomplete Cholesky factorization
/// with the given diagonal shift. `matrix` is the CSR representation of
/// `L_U`; its rows are also the CSC columns of `L_U^T`, matching pymatting's
/// `ichol` input conversion.
fn ichol_attempt(matrix: &CsrMatrix, shift: f64) -> std::result::Result<IcholFactor, IcholFailure> {
    let n = matrix.n;
    let mut s = vec![0usize; n];
    let mut t = vec![0usize; n];
    let mut l = vec![-1isize; n];
    let mut a = vec![0.0_f64; n];
    let mut r = vec![0.0_f64; n];
    let mut b = vec![false; n];
    let mut c: Vec<usize> = Vec::with_capacity(n);
    let mut d = vec![shift; n];
    let mut lv: Vec<f64> = Vec::with_capacity(matrix.values.len().saturating_add(n));
    let mut lr: Vec<usize> = Vec::with_capacity(matrix.indices.len().saturating_add(n));
    let mut lp = vec![0usize; n + 1];

    for j in 0..n {
        for idx in matrix.indptr[j]..matrix.indptr[j + 1] {
            let i = matrix.indices[idx];
            let value = matrix.values[idx];
            if i == j {
                d[j] += value;
                t[j] = idx + 1;
            }
            if i >= j {
                r[j] += value.abs();
            }
        }
    }

    for j in 0..n {
        for idx in t[j]..matrix.indptr[j + 1] {
            let i = matrix.indices[idx];
            let l_ij = matrix.values[idx];
            if l_ij != 0.0 && i > j {
                a[i] += l_ij;
                if !b[i] {
                    b[i] = true;
                    c.push(i);
                }
            }
        }

        let mut k = l[j];
        while k != -1 {
            let k_usize = k as usize;
            let mut k0 = s[k_usize];
            let k1 = lp[k_usize + 1];
            let k2 = l[k_usize];
            let l_jk = lv[k0];
            k0 += 1;
            if k0 < k1 {
                s[k_usize] = k0;
                let i = lr[k0];
                l[k_usize] = l[i];
                l[i] = k;
                for idx in k0..k1 {
                    let row = lr[idx];
                    let l_ik = lv[idx];
                    a[row] -= l_ik * l_jk;
                    if !b[row] {
                        b[row] = true;
                        c.push(row);
                    }
                }
            }
            k = k2;
        }

        if d[j] <= 0.0 {
            return Err(IcholFailure::NotPositiveDefinite);
        }
        if lv.len() + 1 + c.len() > ICHOL_MAX_NNZ {
            return Err(IcholFailure::TooManyNonzeros);
        }

        d[j] = d[j].sqrt();
        lv.push(d[j]);
        lr.push(j);
        s[j] = lv.len();

        c.sort_unstable();
        for &i in &c {
            let l_ij = a[i] / d[j];
            // `diag_keep_discarded` defaults to true in pymatting.
            d[i] -= l_ij * l_ij;
            let rel = ICHOL_RELATIVE_DISCARD_THRESHOLD * r[j];
            if l_ij.abs() > ICHOL_DISCARD_THRESHOLD && a[i].abs() > rel {
                lv.push(l_ij);
                lr.push(i);
            }
            a[i] = 0.0;
            b[i] = false;
        }
        c.clear();
        lp[j + 1] = lv.len();

        if lp[j] + 1 < lp[j + 1] {
            let i = lr[lp[j] + 1];
            l[j] = l[i];
            l[i] = j as isize;
        }
    }

    Ok(IcholFactor {
        n,
        values: lv,
        indices: lr,
        indptr: lp,
    })
}

/// Compute pymatting-compatible ICHOL preconditioner, trying the configured
/// diagonal shifts in order. Returns `None` when all shifts fail.
fn ichol_factor(matrix: &CsrMatrix) -> Option<IcholFactor> {
    for shift in ICHOL_SHIFTS {
        match ichol_attempt(matrix, shift) {
            Ok(factor) => return Some(factor),
            Err(IcholFailure::NotPositiveDefinite) => {}
            Err(IcholFailure::TooManyNonzeros) => return None,
        }
    }
    None
}

/// Solve `L_U x = b` for the unknown pixels with ICHOL-preconditioned
/// conjugate gradient using the sparse Laplacian matrix.
fn solve_sparse_unknowns(matrix: &CsrMatrix, factor: &IcholFactor, b: &[f64]) -> Result<Vec<f64>> {
    let m = b.len();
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
    factor.apply(&r, &mut z);
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    if !rz.is_finite() || rz <= 0.0 {
        return Err(RembgError::Matting(
            "preconditioned residual is not positive".into(),
        ));
    }

    let mut ap = vec![0.0_f64; m];
    let mut converged = false;

    for _ in 0..CG_MAX_ITERATIONS {
        matrix.matvec(&p, &mut ap);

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

        factor.apply(&r, &mut z);
        let rz_new = dot(&r, &z);
        if !rz_new.is_finite() || rz_new <= 0.0 {
            return Err(RembgError::Matting(
                "conjugate gradient breakdown (preconditioned residual)".into(),
            ));
        }
        let beta = (1.0 / rz) * rz_new;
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
                if window_is_all_known(is_known, width, cx, cy) {
                    continue;
                }

                let centered = centered_window_colors(image, width, cx, cy);
                let m = window_inverse_covariance(&centered)?;
                let m00 = m[0];
                let m01 = m[1];
                let m02 = m[2];
                let m11 = m[3];
                let m12 = m[4];
                let m22 = m[5];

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
                    m,
                    centered,
                });
            }
        }
    }

    Ok((windows, diagonal))
}

/// Number of offset slots in a 5x5 Laplacian stencil (`dy, dx` in `-2..=2`).
const STENCIL_STRIDE: usize = 25;
/// Slot index of the center `(dy, dx) = (0, 0)` in a 5x5 stencil.
const STENCIL_DIAGONAL: usize = 12;

/// Build the sparse unknown-pixel Laplacian `L_U` and right-hand side `b`.
///
/// Only rows belonging to unknown pixels are assembled. Entries are
/// accumulated in pymatting's window/pair order so the resulting matrix
/// matches `cf_laplacian` closely.
fn build_sparse_system(
    image: &[[f64; 3]],
    width: usize,
    height: usize,
    is_known: &[bool],
    is_fg: &[bool],
    unknown_pixels: &[usize],
    unknown_index: &[usize],
) -> Result<Option<SparseSystem>> {
    let unknown_count = unknown_pixels.len();
    let mut stencils = vec![0.0_f64; unknown_count * STENCIL_STRIDE];
    let mut any_window = false;

    if height >= 3 && width >= 3 {
        for cy in 1..height - 1 {
            for cx in 1..width - 1 {
                if window_is_all_known(is_known, width, cx, cy) {
                    continue;
                }
                any_window = true;

                let centered = centered_window_colors(image, width, cx, cy);
                let m = window_inverse_covariance(&centered)?;

                for dyi in 0..3 {
                    let yi = cy + dyi - 1;
                    for dxi in 0..3 {
                        let xi = cx + dxi - 1;
                        let pixel_i = yi * width + xi;
                        let ui = unknown_index[pixel_i];
                        if ui == usize::MAX {
                            continue;
                        }
                        let ci = centered[dyi * 3 + dxi];
                        let c0 = m[0] * ci[0] + m[1] * ci[1] + m[2] * ci[2];
                        let c1 = m[1] * ci[0] + m[3] * ci[1] + m[4] * ci[2];
                        let c2 = m[2] * ci[0] + m[4] * ci[1] + m[5] * ci[2];
                        let base = ui * STENCIL_STRIDE;

                        for dyj in 0..3 {
                            for dxj in 0..3 {
                                let cj = centered[dyj * 3 + dxj];
                                let temp = c0 * cj[0] + c1 * cj[1] + c2 * cj[2];
                                let diagonal_term =
                                    if dyi == dyj && dxi == dxj { 1.0 } else { 0.0 };
                                let value = diagonal_term - (1.0 + temp) / 9.0;
                                let slot = (dyj + 2 - dyi) * 5 + (dxj + 2 - dxi);
                                stencils[base + slot] += value;
                            }
                        }
                    }
                }
            }
        }
    }

    if !any_window {
        return Ok(None);
    }

    let mut indptr = Vec::with_capacity(unknown_count + 1);
    let mut indices = Vec::new();
    let mut values = Vec::new();
    let mut b = vec![0.0_f64; unknown_count];
    indptr.push(0);

    let height_i = height as isize;
    let width_i = width as isize;
    for (row, &pixel) in unknown_pixels.iter().enumerate() {
        let base = row * STENCIL_STRIDE;
        let diag = stencils[base + STENCIL_DIAGONAL];
        if !diag.is_finite() || diag < 0.0 {
            return Err(RembgError::Matting(
                "invalid matting Laplacian diagonal".into(),
            ));
        }

        let x = (pixel % width) as isize;
        let y = (pixel / width) as isize;
        let mut rhs_sum = 0.0_f64;
        for dy_off in -2isize..=2 {
            let ny = y + dy_off;
            if ny < 0 || ny >= height_i {
                continue;
            }
            for dx_off in -2isize..=2 {
                let nx = x + dx_off;
                if nx < 0 || nx >= width_i {
                    continue;
                }
                let slot = ((dy_off + 2) as usize) * 5 + (dx_off + 2) as usize;
                let value = stencils[base + slot];
                let j = (ny as usize) * width + nx as usize;
                if is_known[j] {
                    if is_fg[j] {
                        rhs_sum += value;
                    }
                } else {
                    indices.push(unknown_index[j]);
                    values.push(value);
                }
            }
        }
        indptr.push(indices.len());

        let rhs = -rhs_sum;
        if !rhs.is_finite() {
            return Err(RembgError::Matting(
                "non-finite right-hand side in alpha solve".into(),
            ));
        }
        b[row] = rhs;
    }

    Ok(Some(SparseSystem {
        matrix: CsrMatrix {
            n: unknown_count,
            indptr,
            indices,
            values,
        },
        b,
    }))
}

/// Write the solved unknown-pixel alpha values into the output matte.
fn write_alpha_solution(
    alpha: &mut [f32],
    unknown_pixels: &[usize],
    solution: &[f64],
) -> Result<()> {
    for (k, &pixel) in unknown_pixels.iter().enumerate() {
        let value = solution[k];
        if !value.is_finite() {
            return Err(RembgError::Matting(
                "solver produced non-finite alpha values".into(),
            ));
        }
        alpha[pixel] = value.clamp(0.0, 1.0) as f32;
    }
    Ok(())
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
    let mut unknown_index = vec![usize::MAX; n];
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
            unknown_index[index] = unknown_pixels.len();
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

    let Some(system) = build_sparse_system(
        &image_f,
        width,
        height,
        &is_known,
        &is_fg,
        &unknown_pixels,
        &unknown_index,
    )?
    else {
        // Without any non-skipped 3x3 window the Laplacian is zero; the
        // unknown system has a zero right-hand side and its minimum-norm
        // solution is zero.
        return Ok(alpha);
    };

    if let Some(factor) = ichol_factor(&system.matrix) {
        let solution = solve_sparse_unknowns(&system.matrix, &factor, &system.b)?;
        write_alpha_solution(&mut alpha, &unknown_pixels, &solution)?;
        return Ok(alpha);
    }

    // Fallback to the matrix-free Jacobi-preconditioned solver when the
    // incomplete Cholesky factorization cannot be built.
    let (windows, diagonal) = build_windows(&image_f, width, height, &is_known)?;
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
    write_alpha_solution(&mut alpha, &unknown_pixels, &solution)?;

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

    fn unknown_split(is_known: &[bool]) -> (Vec<usize>, Vec<usize>) {
        let mut unknown_pixels = Vec::new();
        let mut unknown_index = vec![usize::MAX; is_known.len()];
        for (index, &known) in is_known.iter().enumerate() {
            if !known {
                unknown_index[index] = unknown_pixels.len();
                unknown_pixels.push(index);
            }
        }
        (unknown_pixels, unknown_index)
    }

    #[test]
    fn sparse_laplacian_matches_window_reference() {
        let width = 12;
        let height = 10;
        let n = width * height;
        let image = test_image(width, height);
        // Leave pixel 0 unknown to cover pymatting's dummy-index-0 edge case.
        let is_known: Vec<bool> = (0..n).map(|i| i % 7 == 3 || i % 11 == 5).collect();
        let is_fg: Vec<bool> = (0..n)
            .map(|i| is_known[i] && i % width < width / 3)
            .collect();
        let (unknown_pixels, unknown_index) = unknown_split(&is_known);
        assert!(!unknown_pixels.is_empty());
        assert_eq!(unknown_index[0], 0);

        let (windows, _diagonal) = build_windows(&image, width, height, &is_known).unwrap();
        assert!(!windows.is_empty());
        let system = build_sparse_system(
            &image,
            width,
            height,
            &is_known,
            &is_fg,
            &unknown_pixels,
            &unknown_index,
        )
        .unwrap()
        .unwrap();
        assert_eq!(system.matrix.n, unknown_pixels.len());

        let mut rng = TestRng::new(0xBEEF);
        let x: Vec<f64> = (0..unknown_pixels.len())
            .map(|_| rng.next_f64() * 2.0 - 1.0)
            .collect();
        let mut full_v = vec![0.0; n];
        for (k, &pixel) in unknown_pixels.iter().enumerate() {
            full_v[pixel] = x[k];
        }
        let mut expected_full = vec![0.0; n];
        apply_laplacian(&full_v, &mut expected_full, width, &windows);
        let mut actual = vec![0.0; unknown_pixels.len()];
        system.matrix.matvec(&x, &mut actual);
        for (k, &pixel) in unknown_pixels.iter().enumerate() {
            let diff = (actual[k] - expected_full[pixel]).abs();
            assert!(diff <= 1e-12, "matvec diff {diff} at row {k} pixel {pixel}");
        }

        let mut fg_indicator = vec![0.0; n];
        for index in 0..n {
            if is_fg[index] {
                fg_indicator[index] = 1.0;
            }
        }
        let mut laplacian_fg = vec![0.0; n];
        apply_laplacian(&fg_indicator, &mut laplacian_fg, width, &windows);
        for (k, &pixel) in unknown_pixels.iter().enumerate() {
            let expected_b = -laplacian_fg[pixel];
            let diff = (system.b[k] - expected_b).abs();
            assert!(diff <= 1e-12, "rhs diff {diff} at row {k}");
        }
    }

    #[test]
    fn sparse_solver_matches_jacobi_reference() {
        let width = 12;
        let height = 10;
        let n = width * height;
        let image = test_image(width, height);
        let is_known: Vec<bool> = (0..n)
            .map(|index| {
                let x = index % width;
                x < 2 || x >= width - 2
            })
            .collect();
        let is_fg: Vec<bool> = (0..n)
            .map(|index| is_known[index] && index % width < 2)
            .collect();
        let (unknown_pixels, unknown_index) = unknown_split(&is_known);
        let m = unknown_pixels.len();
        let (windows, diagonal) = build_windows(&image, width, height, &is_known).unwrap();
        let system = build_sparse_system(
            &image,
            width,
            height,
            &is_known,
            &is_fg,
            &unknown_pixels,
            &unknown_index,
        )
        .unwrap()
        .unwrap();

        let mut foreground_indicator = vec![0.0_f64; n];
        for index in 0..n {
            if is_fg[index] {
                foreground_indicator[index] = 1.0;
            }
        }
        let mut laplacian_fg = vec![0.0_f64; n];
        apply_laplacian(&foreground_indicator, &mut laplacian_fg, width, &windows);
        let mut b = vec![0.0_f64; m];
        let mut inv_diag = vec![1.0_f64; m];
        for (k, &pixel) in unknown_pixels.iter().enumerate() {
            b[k] = -laplacian_fg[pixel];
            if diagonal[pixel] > 0.0 {
                inv_diag[k] = 1.0 / diagonal[pixel];
            }
        }

        let factor = ichol_factor(&system.matrix).unwrap();
        let actual = solve_sparse_unknowns(&system.matrix, &factor, &system.b).unwrap();
        let expected = solve_unknowns(&unknown_pixels, &inv_diag, &b, width, n, &windows).unwrap();
        assert_eq!(actual.len(), expected.len());
        let mut max_diff = 0.0_f64;
        for (a, e) in actual.iter().zip(expected.iter()) {
            let diff = (a - e).abs();
            if diff > max_diff {
                max_diff = diff;
            }
        }
        assert!(max_diff <= 1e-6, "sparse vs jacobi max diff = {max_diff}");

        let mut residual = vec![0.0_f64; m];
        system.matrix.matvec(&actual, &mut residual);
        for k in 0..m {
            residual[k] -= system.b[k];
        }
        let norm_b = dot(&system.b, &system.b).sqrt();
        let norm_r = dot(&residual, &residual).sqrt();
        assert!(
            norm_r < 1e-7 * norm_b * (1.0 + 1e-9),
            "relative residual {}",
            norm_r / norm_b
        );

        let mut probe = vec![0.0_f64; m];
        for (k, value) in probe.iter_mut().enumerate() {
            *value = 1.0 + (k % 5) as f64;
        }
        let mut pre = vec![0.0_f64; m];
        factor.apply(&probe, &mut pre);
        assert!(dot(&probe, &pre) > 0.0);
    }
}

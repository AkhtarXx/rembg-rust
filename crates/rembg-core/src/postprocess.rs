//! Morphological operations, trimap creation and mask post-processing.

use image::GrayImage;
use rayon::prelude::*;

use crate::error::Result;
use crate::image_ops::ensure_pixel_budget;

/// Images with at least this many pixels parallelize row processing. Smaller
/// images stay sequential to avoid Rayon scheduling overhead.
const PARALLEL_PIXEL_THRESHOLD: usize = 65_536;
/// Maximum mask pixel count accepted by mask post-processing.
///
/// At 16M pixels the Gaussian vertical buffer is about 128 MiB of `f64`; the
/// other buffers are `u8` masks. Larger requests fail before allocating.
pub(crate) const MAX_POSTPROCESS_PIXELS: u64 = 16_000_000;

/// Erosion footprint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErodeStructure {
    /// 3x3 cross (`SciPy`'s default connectivity-1 structure).
    Cross,
    /// `n x n` square of ones.
    Square(usize),
}

const CROSS_OFFSETS: [(isize, isize); 5] = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)];

fn gray_from_buffer(width: u32, height: u32, buffer: Vec<u8>) -> GrayImage {
    GrayImage::from_raw(width, height, buffer).unwrap_or_else(|| GrayImage::new(width, height))
}

/// Write `true_value` into `destination` for every pixel where `source`
/// (interpreted through `is_foreground`) survives erosion under `structure`.
///
/// Pixels that do not survive erosion are left untouched so callers can build
/// layered outputs such as trimaps without allocating intermediate masks.
/// `SciPy` places the origin of an `n x n` square structure at index `n / 2`,
/// so an even-sized square spans offsets `-(n / 2)..=n - 1 - (n / 2)`.
#[allow(clippy::too_many_arguments)]
fn erode_with_predicate<F>(
    source: &[u8],
    width: usize,
    height: usize,
    structure: ErodeStructure,
    border_value: bool,
    is_foreground: F,
    destination: &mut [u8],
    true_value: u8,
) where
    F: Fn(u8) -> bool,
{
    if width == 0 || height == 0 {
        return;
    }

    match structure {
        ErodeStructure::Cross => {
            for y in 0..height {
                let row = y * width;
                for x in 0..width {
                    let idx = row + x;
                    if !is_foreground(source[idx]) {
                        continue;
                    }
                    let up = if y == 0 {
                        border_value
                    } else {
                        is_foreground(source[idx - width])
                    };
                    if !up {
                        continue;
                    }
                    let down = if y + 1 == height {
                        border_value
                    } else {
                        is_foreground(source[idx + width])
                    };
                    if !down {
                        continue;
                    }
                    let left = if x == 0 {
                        border_value
                    } else {
                        is_foreground(source[idx - 1])
                    };
                    if !left {
                        continue;
                    }
                    let right = if x + 1 == width {
                        border_value
                    } else {
                        is_foreground(source[idx + 1])
                    };
                    if right {
                        destination[idx] = true_value;
                    }
                }
            }
        }
        ErodeStructure::Square(size) => {
            if size == 0 {
                // An empty footprint is the identity (every position survives).
                destination.fill(true_value);
                return;
            }

            // Use i128 so even absurd structure sizes cannot overflow signed
            // coordinate arithmetic or allocate `size * size` offsets.
            let half = (size / 2) as i128;
            let lo = -half;
            let hi = size as i128 - 1 - half;
            let width_i = width as i128;
            let height_i = height as i128;

            // Horizontal pass: a separable square footprint reduces to two
            // one-dimensional window erosions. `horizontal` is 1 where the
            // horizontal part of the footprint is entirely foreground.
            let mut horizontal = vec![0u8; width * height];
            let mut prefix = vec![0usize; width + 1];
            for y in 0..height {
                let row = y * width;
                prefix[0] = 0;
                for x in 0..width {
                    prefix[x + 1] = prefix[x] + usize::from(!is_foreground(source[row + x]));
                }
                for x in 0..width {
                    let start = x as i128 + lo;
                    let end = x as i128 + hi;
                    let all_foreground = if border_value {
                        let clipped_start = start.max(0);
                        let clipped_end = end.min(width_i - 1);
                        if clipped_start > clipped_end {
                            true
                        } else {
                            let s = clipped_start as usize;
                            let e = clipped_end as usize;
                            prefix[e + 1] == prefix[s]
                        }
                    } else if start < 0 || end >= width_i {
                        false
                    } else {
                        let s = start as usize;
                        let e = end as usize;
                        prefix[e + 1] == prefix[s]
                    };
                    horizontal[row + x] = u8::from(all_foreground);
                }
            }

            // Vertical pass with sliding counts of failed horizontal windows.
            let mut failed_counts = vec![0usize; width];
            let mut prev_start = lo.max(0) as usize;
            let mut prev_end = hi.min(height_i - 1) as usize;
            for y in prev_start..=prev_end {
                let row = y * width;
                for (x, count) in failed_counts.iter_mut().enumerate() {
                    *count += usize::from(horizontal[row + x] == 0);
                }
            }

            for y in 0..height {
                let start = y as i128 + lo;
                let end = y as i128 + hi;
                let clipped_start = start.max(0) as usize;
                let clipped_end = end.min(height_i - 1) as usize;
                while prev_start < clipped_start {
                    let row = prev_start * width;
                    for (x, count) in failed_counts.iter_mut().enumerate() {
                        *count -= usize::from(horizontal[row + x] == 0);
                    }
                    prev_start += 1;
                }
                while prev_end < clipped_end {
                    prev_end += 1;
                    let row = prev_end * width;
                    for (x, count) in failed_counts.iter_mut().enumerate() {
                        *count += usize::from(horizontal[row + x] == 0);
                    }
                }

                let in_bounds = start >= 0 && end < height_i;
                let row = y * width;
                if border_value || in_bounds {
                    for (x, &count) in failed_counts.iter().enumerate() {
                        if count == 0 {
                            destination[row + x] = true_value;
                        }
                    }
                }
            }
        }
    }
}

/// Binary erosion of a mask. Foreground is `true` where the pixel is non-zero.
///
/// `border_value` is the value assumed outside the image, matching
/// `scipy.ndimage.binary_erosion`.
pub fn binary_erosion(
    mask: &GrayImage,
    structure: ErodeStructure,
    border_value: bool,
) -> GrayImage {
    let (width, height) = mask.dimensions();
    let width_usize = width as usize;
    let height_usize = height as usize;
    let mut output = vec![0u8; width_usize * height_usize];

    if width_usize == 0 || height_usize == 0 {
        return gray_from_buffer(width, height, output);
    }

    erode_with_predicate(
        mask.as_raw(),
        width_usize,
        height_usize,
        structure,
        border_value,
        |value| value != 0,
        &mut output,
        255,
    );

    gray_from_buffer(width, height, output)
}

/// Build the three-valued trimap `ViTMatte` and closed-form matting expect.
///
/// 255 is definite foreground, 0 definite background, 128 unknown. Both known
/// regions are eroded by `erode_size` (or a 3x3 cross when `erode_size <= 0`).
pub fn trimap_from_mask(
    mask: &GrayImage,
    foreground_threshold: i32,
    background_threshold: i32,
    erode_size: i32,
) -> GrayImage {
    let (width, height) = mask.dimensions();
    if width == 0 || height == 0 {
        return GrayImage::new(width, height);
    }

    let structure = if erode_size > 0 {
        ErodeStructure::Square(erode_size as usize)
    } else {
        ErodeStructure::Cross
    };
    let width_usize = width as usize;
    let height_usize = height as usize;
    let mut trimap = vec![128u8; width_usize * height_usize];

    // Erode directly from threshold predicates instead of materialising two
    // extra full-size masks. Match the Python reference: foreground is written
    // first, then background overwrites it if both eroded masks are true.
    erode_with_predicate(
        mask.as_raw(),
        width_usize,
        height_usize,
        structure,
        false,
        |value| i32::from(value) > foreground_threshold,
        &mut trimap,
        255,
    );
    erode_with_predicate(
        mask.as_raw(),
        width_usize,
        height_usize,
        structure,
        true,
        |value| i32::from(value) < background_threshold,
        &mut trimap,
        0,
    );

    gray_from_buffer(width, height, trimap)
}

/// Map an index outside `[0, len)` back inside using `SciPy`'s `reflect` mode
/// (half-sample symmetric, equivalent to `numpy.pad(..., mode="symmetric")`).
fn reflect_index(index: isize, len: usize) -> usize {
    debug_assert!(len > 0);
    let len_i = len as isize;
    let period = 2 * len_i;
    let mut reflected = index.rem_euclid(period);
    if reflected >= len_i {
        reflected = period - 1 - reflected;
    }
    reflected as usize
}

/// Precompute reflected row bases and column indices for every offset.
///
/// Layout is `[y * offsets.len() + offset_index]` and
/// `[x * offsets.len() + offset_index]` so inner pixel loops read contiguous
/// tables without recomputing reflection.
fn reflected_offset_maps(
    width: usize,
    height: usize,
    offsets: &[(isize, isize)],
) -> (Vec<usize>, Vec<usize>) {
    let count = offsets.len();
    let mut rows = vec![0usize; height * count];
    let mut columns = vec![0usize; width * count];
    for y in 0..height {
        for (j, &(dy, _)) in offsets.iter().enumerate() {
            rows[y * count + j] = reflect_index(y as isize + dy, height) * width;
        }
    }
    for x in 0..width {
        for (j, &(_, dx)) in offsets.iter().enumerate() {
            columns[x * count + j] = reflect_index(x as isize + dx, width);
        }
    }
    (rows, columns)
}

fn grey_erosion(source: &[u8], width: usize, height: usize, offsets: &[(isize, isize)]) -> Vec<u8> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let mut output = vec![0u8; width * height];
    let count = offsets.len();
    let (rows, columns) = reflected_offset_maps(width, height, offsets);
    let compute_row = |y: usize, out_row: &mut [u8]| {
        let row_bases = &rows[y * count..(y + 1) * count];
        for (x, out) in out_row.iter_mut().enumerate() {
            let xs = &columns[x * count..(x + 1) * count];
            let mut value = u8::MAX;
            for j in 0..count {
                value = value.min(source[row_bases[j] + xs[j]]);
            }
            *out = value;
        }
    };
    if width * height >= PARALLEL_PIXEL_THRESHOLD {
        output
            .par_chunks_mut(width)
            .enumerate()
            .for_each(|(y, out_row)| compute_row(y, out_row));
    } else {
        for (y, out_row) in output.chunks_mut(width).enumerate() {
            compute_row(y, out_row);
        }
    }
    output
}

fn grey_dilation(
    source: &[u8],
    width: usize,
    height: usize,
    offsets: &[(isize, isize)],
) -> Vec<u8> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let mut output = vec![0u8; width * height];
    let count = offsets.len();
    let (rows, columns) = reflected_offset_maps(width, height, offsets);
    let compute_row = |y: usize, out_row: &mut [u8]| {
        let row_bases = &rows[y * count..(y + 1) * count];
        for (x, out) in out_row.iter_mut().enumerate() {
            let xs = &columns[x * count..(x + 1) * count];
            let mut value = 0u8;
            for j in 0..count {
                value = value.max(source[row_bases[j] + xs[j]]);
            }
            *out = value;
        }
    };
    if width * height >= PARALLEL_PIXEL_THRESHOLD {
        output
            .par_chunks_mut(width)
            .enumerate()
            .for_each(|(y, out_row)| compute_row(y, out_row));
    } else {
        for (y, out_row) in output.chunks_mut(width).enumerate() {
            compute_row(y, out_row);
        }
    }
    output
}

fn gaussian_kernel(sigma: f64, radius: usize) -> Vec<f64> {
    let sigma_squared = sigma * sigma;
    let mut weights = Vec::with_capacity(radius * 2 + 1);
    for offset in -(radius as isize)..=(radius as isize) {
        let x = offset as f64;
        weights.push((-0.5 / sigma_squared * x * x).exp());
    }
    let sum: f64 = weights.iter().sum();
    for weight in &mut weights {
        *weight /= sum;
    }
    weights
}

struct GaussianPlan {
    kernel: Vec<f64>,
    y_rows: Vec<usize>,
    x_indices: Vec<usize>,
}

impl GaussianPlan {
    fn new(width: usize, height: usize) -> Self {
        // SciPy defaults: sigma = 2, truncate = 4.0, radius = int(4 * 2 + 0.5) = 8.
        let kernel = gaussian_kernel(2.0, 8);
        let radius = kernel.len() / 2;
        let kernel_len = kernel.len();
        let mut y_rows = vec![0usize; height * kernel_len];
        for y in 0..height {
            for k in 0..kernel_len {
                let sy = reflect_index(y as isize + k as isize - radius as isize, height);
                y_rows[y * kernel_len + k] = sy * width;
            }
        }
        let mut x_indices = vec![0usize; width * kernel_len];
        for x in 0..width {
            for k in 0..kernel_len {
                let sx = reflect_index(x as isize + k as isize - radius as isize, width);
                x_indices[x * kernel_len + k] = sx;
            }
        }
        Self {
            kernel,
            y_rows,
            x_indices,
        }
    }

    fn vertical(&self, source: &[u8], width: usize, height: usize) -> Vec<f64> {
        let kernel_len = self.kernel.len();
        let mut vertical = vec![0.0f64; width * height];
        let compute_row = |y: usize, out_row: &mut [f64]| {
            let row_bases = &self.y_rows[y * kernel_len..(y + 1) * kernel_len];
            for (x, out) in out_row.iter_mut().enumerate() {
                let mut sum = 0.0;
                for (k, &weight) in self.kernel.iter().enumerate() {
                    sum += weight * f64::from(source[row_bases[k] + x]);
                }
                *out = sum;
            }
        };
        if width * height >= PARALLEL_PIXEL_THRESHOLD {
            vertical
                .par_chunks_mut(width)
                .enumerate()
                .for_each(|(y, out_row)| compute_row(y, out_row));
        } else {
            for (y, out_row) in vertical.chunks_mut(width).enumerate() {
                compute_row(y, out_row);
            }
        }
        vertical
    }

    fn horizontal_into<T: Send>(
        &self,
        vertical: &[f64],
        width: usize,
        height: usize,
        output: &mut [T],
        map: impl Fn(f64) -> T + Sync,
    ) {
        let kernel_len = self.kernel.len();
        let map = &map;
        let compute_row = |y: usize, out_row: &mut [T]| {
            let row = y * width;
            for (x, slot) in out_row.iter_mut().enumerate() {
                let xs = &self.x_indices[x * kernel_len..(x + 1) * kernel_len];
                let mut sum = 0.0;
                for (k, &weight) in self.kernel.iter().enumerate() {
                    sum += weight * vertical[row + xs[k]];
                }
                *slot = map(sum);
            }
        };
        if width * height >= PARALLEL_PIXEL_THRESHOLD {
            output
                .par_chunks_mut(width)
                .enumerate()
                .for_each(|(y, out_row)| compute_row(y, out_row));
        } else {
            for (y, out_row) in output.chunks_mut(width).enumerate() {
                compute_row(y, out_row);
            }
        }
    }
}

#[cfg(test)]
fn gaussian_blur(source: &[u8], width: usize, height: usize) -> Vec<f64> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let plan = GaussianPlan::new(width, height);
    let vertical = plan.vertical(source, width, height);
    let mut horizontal = vec![0.0f64; width * height];
    plan.horizontal_into(&vertical, width, height, &mut horizontal, |value| value);
    horizontal
}

/// Gaussian blur followed by the `< 127 -> 0 else 255` threshold, without
/// materializing the horizontal float buffer.
fn gaussian_blur_thresholded(source: &[u8], width: usize, height: usize) -> Vec<u8> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let plan = GaussianPlan::new(width, height);
    let vertical = plan.vertical(source, width, height);
    let mut output = vec![0u8; width * height];
    plan.horizontal_into(&vertical, width, height, &mut output, |value| {
        if value < 127.0 { 0 } else { 255 }
    });
    output
}

/// Post-process a mask: grey opening, Gaussian blur (sigma 2), threshold at 127.
pub fn post_process_mask(mask: &GrayImage) -> GrayImage {
    let (width, height) = mask.dimensions();
    let width_usize = width as usize;
    let height_usize = height as usize;
    if width_usize == 0 || height_usize == 0 {
        return GrayImage::new(width, height);
    }

    let eroded = grey_erosion(mask.as_raw(), width_usize, height_usize, &CROSS_OFFSETS);
    let opened = grey_dilation(&eroded, width_usize, height_usize, &CROSS_OFFSETS);
    let output = gaussian_blur_thresholded(&opened, width_usize, height_usize);

    gray_from_buffer(width, height, output)
}

/// Checked mask post-processing with the pixel budget enforced before any
/// full-frame Gaussian working buffer is allocated.
pub(crate) fn try_post_process_mask(mask: &GrayImage) -> Result<GrayImage> {
    let (width, height) = mask.dimensions();
    ensure_pixel_budget(
        width,
        height,
        MAX_POSTPROCESS_PIXELS,
        "mask post-processing input",
    )?;
    Ok(post_process_mask(mask))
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

        fn next_u8(&mut self) -> u8 {
            (self.next_u64() >> 56) as u8
        }
    }

    fn reference_grey_erosion(
        source: &[u8],
        width: usize,
        height: usize,
        offsets: &[(isize, isize)],
    ) -> Vec<u8> {
        let mut output = vec![0u8; width * height];
        for y in 0..height {
            for x in 0..width {
                let mut value = u8::MAX;
                for &(dy, dx) in offsets {
                    let ny = reflect_index(y as isize + dy, height);
                    let nx = reflect_index(x as isize + dx, width);
                    value = value.min(source[ny * width + nx]);
                }
                output[y * width + x] = value;
            }
        }
        output
    }

    fn reference_grey_dilation(
        source: &[u8],
        width: usize,
        height: usize,
        offsets: &[(isize, isize)],
    ) -> Vec<u8> {
        let mut output = vec![0u8; width * height];
        for y in 0..height {
            for x in 0..width {
                let mut value = 0u8;
                for &(dy, dx) in offsets {
                    let ny = reflect_index(y as isize + dy, height);
                    let nx = reflect_index(x as isize + dx, width);
                    value = value.max(source[ny * width + nx]);
                }
                output[y * width + x] = value;
            }
        }
        output
    }

    fn reference_gaussian_blur(source: &[u8], width: usize, height: usize) -> Vec<f64> {
        let kernel = gaussian_kernel(2.0, 8);
        let radius = kernel.len() / 2;
        let input: Vec<f64> = source.iter().map(|&value| f64::from(value)).collect();
        let mut vertical = vec![0.0f64; width * height];
        let mut horizontal = vec![0.0f64; width * height];
        for y in 0..height {
            for x in 0..width {
                let mut sum = 0.0;
                for (k, &weight) in kernel.iter().enumerate() {
                    let sy = reflect_index(y as isize + k as isize - radius as isize, height);
                    sum += weight * input[sy * width + x];
                }
                vertical[y * width + x] = sum;
            }
        }
        for y in 0..height {
            for x in 0..width {
                let mut sum = 0.0;
                for (k, &weight) in kernel.iter().enumerate() {
                    let sx = reflect_index(x as isize + k as isize - radius as isize, width);
                    sum += weight * vertical[y * width + sx];
                }
                horizontal[y * width + x] = sum;
            }
        }
        horizontal
    }

    #[test]
    fn grey_erosion_and_dilation_match_reference_bit_exact() {
        let mut rng = TestRng::new(0x6A33);
        for &(width, height) in &[(1usize, 1usize), (1, 9), (9, 1), (4, 5), (12, 12), (17, 9)] {
            let source: Vec<u8> = (0..width * height).map(|_| rng.next_u8()).collect();
            let eroded = grey_erosion(&source, width, height, &CROSS_OFFSETS);
            let expected_eroded = reference_grey_erosion(&source, width, height, &CROSS_OFFSETS);
            assert_eq!(eroded, expected_eroded);
            let dilated = grey_dilation(&source, width, height, &CROSS_OFFSETS);
            let expected_dilated = reference_grey_dilation(&source, width, height, &CROSS_OFFSETS);
            assert_eq!(dilated, expected_dilated);
        }
    }

    #[test]
    fn gaussian_blur_matches_reference_bit_exact() {
        let mut rng = TestRng::new(0xB1A2);
        for &(width, height) in &[(1usize, 1usize), (1, 9), (9, 1), (4, 5), (12, 12), (17, 9)] {
            let source: Vec<u8> = (0..width * height).map(|_| rng.next_u8()).collect();
            let actual = gaussian_blur(&source, width, height);
            let expected = reference_gaussian_blur(&source, width, height);
            let actual_bits: Vec<u64> = actual.iter().map(|value| value.to_bits()).collect();
            let expected_bits: Vec<u64> = expected.iter().map(|value| value.to_bits()).collect();
            assert_eq!(actual_bits, expected_bits);
        }
    }

    #[test]
    fn parallel_paths_match_sequential_reference_on_512x512() {
        let (width, height) = (512usize, 512usize);
        let mut rng = TestRng::new(0x51A2);
        let source: Vec<u8> = (0..width * height).map(|_| rng.next_u8()).collect();

        let eroded = grey_erosion(&source, width, height, &CROSS_OFFSETS);
        let expected_eroded = reference_grey_erosion(&source, width, height, &CROSS_OFFSETS);
        assert_eq!(eroded, expected_eroded);

        let dilated = grey_dilation(&source, width, height, &CROSS_OFFSETS);
        let expected_dilated = reference_grey_dilation(&source, width, height, &CROSS_OFFSETS);
        assert_eq!(dilated, expected_dilated);

        let actual = gaussian_blur(&source, width, height);
        let expected = reference_gaussian_blur(&source, width, height);
        let actual_bits: Vec<u64> = actual.iter().map(|value| value.to_bits()).collect();
        let expected_bits: Vec<u64> = expected.iter().map(|value| value.to_bits()).collect();
        assert_eq!(actual_bits, expected_bits);

        let thresholded = gaussian_blur_thresholded(&source, width, height);
        let expected_thresholded: Vec<u8> = expected
            .iter()
            .map(|&value| if value < 127.0 { 0 } else { 255 })
            .collect();
        assert_eq!(thresholded, expected_thresholded);
    }

    #[test]
    fn postprocess_pixel_budget_accepts_16m_and_rejects_larger() {
        assert!(ensure_pixel_budget(4000, 4000, MAX_POSTPROCESS_PIXELS, "mask").is_ok());
        assert!(ensure_pixel_budget(3840, 2160, MAX_POSTPROCESS_PIXELS, "mask").is_ok());
        let err = ensure_pixel_budget(4000, 4001, MAX_POSTPROCESS_PIXELS, "mask")
            .expect_err("over postprocess budget");
        assert!(matches!(err, crate::error::RembgError::InvalidInput(_)));
        assert!(err.to_string().contains("exceeding the limit"), "{err}");
        assert!(ensure_pixel_budget(8000, 8000, MAX_POSTPROCESS_PIXELS, "mask").is_err());
    }
}

//! Morphological operations, trimap creation and mask post-processing.

use image::GrayImage;

/// Erosion footprint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErodeStructure {
    /// 3x3 cross (SciPy's default connectivity-1 structure).
    Cross,
    /// `n x n` square of ones.
    Square(usize),
}

/// Build the `(dy, dx)` offsets of an erosion footprint relative to its origin.
///
/// SciPy places the origin of an `n x n` structure at index `n / 2`, so an
/// even-sized square spans offsets `-(n / 2)..=n - 1 - (n / 2)`.
fn erosion_offsets(structure: ErodeStructure) -> Vec<(isize, isize)> {
    match structure {
        ErodeStructure::Cross => vec![(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)],
        ErodeStructure::Square(size) => {
            let origin = (size / 2) as isize;
            let mut offsets = Vec::with_capacity(size * size);
            for sy in 0..size {
                for sx in 0..size {
                    offsets.push((sy as isize - origin, sx as isize - origin));
                }
            }
            offsets
        }
    }
}

fn gray_from_buffer(width: u32, height: u32, buffer: Vec<u8>) -> GrayImage {
    GrayImage::from_raw(width, height, buffer)
        .unwrap_or_else(|| GrayImage::new(width, height))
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
    let offsets = erosion_offsets(structure);
    let source = mask.as_raw();
    let mut output = vec![0u8; width_usize * height_usize];

    if width_usize == 0 || height_usize == 0 {
        return gray_from_buffer(width, height, output);
    }

    let width_i = width as isize;
    let height_i = height as isize;

    for y in 0..height_usize {
        for x in 0..width_usize {
            let mut keep = true;
            for &(dy, dx) in &offsets {
                let ny = y as isize + dy;
                let nx = x as isize + dx;
                let foreground = if ny >= 0 && ny < height_i && nx >= 0 && nx < width_i {
                    source[ny as usize * width_usize + nx as usize] != 0
                } else {
                    border_value
                };
                if !foreground {
                    keep = false;
                    break;
                }
            }
            if keep {
                output[y * width_usize + x] = 255;
            }
        }
    }

    gray_from_buffer(width, height, output)
}

/// Build the three-valued trimap ViTMatte and closed-form matting expect.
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

    let foreground: Vec<u8> = mask
        .as_raw()
        .iter()
        .map(|&value| {
            if i32::from(value) > foreground_threshold {
                255
            } else {
                0
            }
        })
        .collect();
    let background: Vec<u8> = mask
        .as_raw()
        .iter()
        .map(|&value| {
            if i32::from(value) < background_threshold {
                255
            } else {
                0
            }
        })
        .collect();

    let foreground_mask = gray_from_buffer(width, height, foreground);
    let background_mask = gray_from_buffer(width, height, background);
    let structure = if erode_size > 0 {
        ErodeStructure::Square(erode_size as usize)
    } else {
        ErodeStructure::Cross
    };

    let eroded_foreground = binary_erosion(&foreground_mask, structure, false);
    let eroded_background = binary_erosion(&background_mask, structure, true);

    let mut trimap = vec![128u8; width as usize * height as usize];
    let fg = eroded_foreground.as_raw();
    let bg = eroded_background.as_raw();
    for (index, value) in trimap.iter_mut().enumerate() {
        // Match the Python reference: foreground is written first, then
        // background overwrites it if both eroded masks are true.
        if fg[index] != 0 {
            *value = 255;
        }
        if bg[index] != 0 {
            *value = 0;
        }
    }

    gray_from_buffer(width, height, trimap)
}

/// Map an index outside `[0, len)` back inside using SciPy's `reflect` mode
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

fn grey_erosion(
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

fn grey_dilation(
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

fn gaussian_blur(source: &[u8], width: usize, height: usize) -> Vec<f64> {
    // SciPy defaults: sigma = 2, truncate = 4.0, radius = int(4 * 2 + 0.5) = 8.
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

/// Post-process a mask: grey opening, Gaussian blur (sigma 2), threshold at 127.
pub fn post_process_mask(mask: &GrayImage) -> GrayImage {
    let (width, height) = mask.dimensions();
    let width_usize = width as usize;
    let height_usize = height as usize;
    if width_usize == 0 || height_usize == 0 {
        return GrayImage::new(width, height);
    }

    let cross_offsets = erosion_offsets(ErodeStructure::Cross);
    let eroded = grey_erosion(mask.as_raw(), width_usize, height_usize, &cross_offsets);
    let opened = grey_dilation(&eroded, width_usize, height_usize, &cross_offsets);
    let blurred = gaussian_blur(&opened, width_usize, height_usize);
    let output: Vec<u8> = blurred
        .iter()
        .map(|&value| if value < 127.0 { 0 } else { 255 })
        .collect();

    gray_from_buffer(width, height, output)
}

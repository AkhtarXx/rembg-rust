//! End-to-end background removal pipeline.

use image::DynamicImage;
use tracing::warn;

use crate::cutout;
use crate::error::{RembgError, Result};
use crate::image_ops;
use crate::postprocess;
use crate::session::{RemoveOptions, Session};
use crate::vitmatte;

/// Remove the background from a decoded image and return the processed image.
pub fn remove_image(
    image: &DynamicImage,
    session: &dyn Session,
    options: &RemoveOptions,
) -> Result<DynamicImage> {
    if image.width() == 0 || image.height() == 0 {
        return Err(RembgError::InvalidInput("image has zero size".into()));
    }
    let model_img = image_ops::prepare_model_image_cow(image);
    let model_img: &DynamicImage = &model_img;
    let masks = session.predict(model_img, &options.predict)?;

    let mut cutouts: Vec<DynamicImage> = Vec::with_capacity(masks.len());
    let (model_w, model_h) = (model_img.width(), model_img.height());
    for mask in masks {
        if mask.width() == 0 || mask.height() == 0 {
            return Err(RembgError::InvalidInput(
                "session returned an empty mask".into(),
            ));
        }
        let mask = if mask.width() == model_w && mask.height() == model_h {
            mask
        } else {
            image_ops::resize_mask_lanczos(&mask, model_w, model_h)
        };
        let mask = if options.post_process_mask {
            postprocess::try_post_process_mask(&mask)?
        } else {
            mask
        };

        let cutout = if options.only_mask {
            DynamicImage::ImageLuma8(mask)
        } else if options.vitmatte {
            let refined = vitmatte::vitmatte_alpha(
                model_img,
                &mask,
                options.vitmatte_model.as_deref(),
                options.alpha_matting_foreground_threshold,
                options.alpha_matting_background_threshold,
                options.alpha_matting_erode_size,
            )?;
            if options.putalpha {
                DynamicImage::ImageRgba8(cutout::putalpha_cutout(model_img, &refined))
            } else {
                match cutout::decontaminate_cutout(model_img, &refined) {
                    Ok(cutout_img) => DynamicImage::ImageRgba8(cutout_img),
                    Err(fallback_error) => {
                        warn!(
                            %fallback_error,
                            "decontaminate failed; using naive cutout"
                        );
                        DynamicImage::ImageRgba8(cutout::naive_cutout(model_img, &refined))
                    }
                }
            }
        } else if options.alpha_matting {
            match cutout::alpha_matting_cutout(
                model_img,
                &mask,
                options.alpha_matting_foreground_threshold,
                options.alpha_matting_background_threshold,
                options.alpha_matting_erode_size,
            ) {
                Ok(cutout_img) => DynamicImage::ImageRgba8(cutout_img),
                Err(error) => {
                    warn!(
                        %error,
                        "alpha matting failed; falling back to standard cutout"
                    );
                    if options.putalpha {
                        DynamicImage::ImageRgba8(cutout::putalpha_cutout(model_img, &mask))
                    } else {
                        match cutout::decontaminate_cutout(model_img, &mask) {
                            Ok(cutout_img) => DynamicImage::ImageRgba8(cutout_img),
                            Err(fallback_error) => {
                                warn!(
                                    %fallback_error,
                                    "decontaminate fallback failed; using naive cutout"
                                );
                                DynamicImage::ImageRgba8(cutout::naive_cutout(model_img, &mask))
                            }
                        }
                    }
                }
            }
        } else if options.putalpha {
            DynamicImage::ImageRgba8(cutout::putalpha_cutout(model_img, &mask))
        } else if options.decontaminate {
            match cutout::decontaminate_cutout(model_img, &mask) {
                Ok(cutout_img) => DynamicImage::ImageRgba8(cutout_img),
                Err(fallback_error) => {
                    warn!(
                        %fallback_error,
                        "decontaminate failed; using naive cutout"
                    );
                    DynamicImage::ImageRgba8(cutout::naive_cutout(model_img, &mask))
                }
            }
        } else {
            DynamicImage::ImageRgba8(cutout::naive_cutout(model_img, &mask))
        };

        cutouts.push(cutout);
    }

    let mut cutout = if cutouts.is_empty() {
        image.clone()
    } else {
        image_ops::concat_v_multi(cutouts)
    };

    if let Some(color) = options.bgcolor
        && !options.only_mask
    {
        cutout = match cutout {
            DynamicImage::ImageRgba8(mut rgba) => {
                cutout::apply_background_color_in_place(&mut rgba, color);
                DynamicImage::ImageRgba8(rgba)
            }
            other => {
                let mut rgba = image_ops::to_rgba8(&other);
                cutout::apply_background_color_in_place(&mut rgba, color);
                DynamicImage::ImageRgba8(rgba)
            }
        };
    }

    Ok(cutout)
}

/// Remove the background from encoded image bytes and return PNG bytes.
pub fn remove_bytes(
    data: &[u8],
    session: &dyn Session,
    options: &RemoveOptions,
) -> Result<Vec<u8>> {
    let image = image_ops::load_image(data)?;
    let output = remove_image(&image, session, options)?;
    image_ops::encode_png(&output)
}

/// Convenience: process decoded bytes and force PNG output even for image input.
pub fn remove_to_png(
    image: &DynamicImage,
    session: &dyn Session,
    options: &RemoveOptions,
) -> Result<Vec<u8>> {
    let output = remove_image(image, session, options)?;
    crate::image_ops::encode_png(&output)
}

use image::{DynamicImage, imageops::FilterType};
use serde::Deserialize;

use crate::InferenceError;

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputLayout {
    Nchw,
    Nhwc,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChannelOrder {
    Rgb,
    Bgr,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreprocessingConfig {
    pub input_width: u32,
    pub input_height: u32,
    #[serde(default)]
    pub resize_shorter_side: Option<u32>,
    pub input_layout: InputLayout,
    pub channel_order: ChannelOrder,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl PreprocessingConfig {
    pub fn validate(&self) -> Result<(), InferenceError> {
        if self.input_width == 0 || self.input_height == 0 {
            return Err(InferenceError::InvalidConfig(
                "Input width and height must be greater than zero".to_owned(),
            ));
        }
        if self.input_width > 8192 || self.input_height > 8192 {
            return Err(InferenceError::InvalidConfig(
                "Input width and height must not exceed 8192".to_owned(),
            ));
        }
        if let Some(shorter_side) = self.resize_shorter_side {
            if shorter_side < self.input_width.min(self.input_height) || shorter_side > 8192 {
                return Err(InferenceError::InvalidConfig(
                    "Resize shorter side must be between the smaller input dimension and 8192"
                        .to_owned(),
                ));
            }
            let resized_longer_side = if self.input_width <= self.input_height {
                u64::from(shorter_side) * u64::from(self.input_height) / u64::from(self.input_width)
            } else {
                u64::from(shorter_side) * u64::from(self.input_width) / u64::from(self.input_height)
            };
            if resized_longer_side > 8192 {
                return Err(InferenceError::InvalidConfig(
                    "Resized input dimensions must not exceed 8192".to_owned(),
                ));
            }
        }
        if self
            .mean
            .iter()
            .chain(self.std.iter())
            .any(|value| !value.is_finite())
        {
            return Err(InferenceError::InvalidConfig(
                "Normalization values must be finite".to_owned(),
            ));
        }
        if self.std.iter().any(|value| *value <= 0.0) {
            return Err(InferenceError::InvalidConfig(
                "Normalization standard deviations must be greater than zero".to_owned(),
            ));
        }
        Ok(())
    }

    pub fn tensor(&self, image: &DynamicImage) -> Vec<f32> {
        let resized = if let Some(shorter_side) = self.resize_shorter_side {
            let image_ratio = u64::from(image.width()) * u64::from(self.input_height);
            let target_ratio = u64::from(image.height()) * u64::from(self.input_width);
            let cropped = if image_ratio > target_ratio {
                let width = (u64::from(image.height()) * u64::from(self.input_width)
                    / u64::from(self.input_height)) as u32;
                let left = (image.width() - width) / 2;
                image.crop_imm(left, 0, width.max(1), image.height())
            } else if image_ratio < target_ratio {
                let height = (u64::from(image.width()) * u64::from(self.input_height)
                    / u64::from(self.input_width)) as u32;
                let top = (image.height() - height) / 2;
                image.crop_imm(0, top, image.width(), height.max(1))
            } else {
                image.clone()
            };

            let (resized_width, resized_height) = if self.input_width <= self.input_height {
                (
                    shorter_side,
                    (u64::from(shorter_side) * u64::from(self.input_height)
                        / u64::from(self.input_width)) as u32,
                )
            } else {
                (
                    (u64::from(shorter_side) * u64::from(self.input_width)
                        / u64::from(self.input_height)) as u32,
                    shorter_side,
                )
            };
            let scaled = cropped.resize_exact(resized_width, resized_height, FilterType::Triangle);
            let left = (resized_width - self.input_width) / 2;
            let top = (resized_height - self.input_height) / 2;
            scaled
                .crop_imm(left, top, self.input_width, self.input_height)
                .to_rgb8()
        } else {
            image
                .resize_exact(self.input_width, self.input_height, FilterType::Triangle)
                .to_rgb8()
        };
        let pixel_count = (self.input_width * self.input_height) as usize;
        let mut channels = [
            Vec::with_capacity(pixel_count),
            Vec::with_capacity(pixel_count),
            Vec::with_capacity(pixel_count),
        ];
        let order = match self.channel_order {
            ChannelOrder::Rgb => [0, 1, 2],
            ChannelOrder::Bgr => [2, 1, 0],
        };

        for pixel in resized.pixels() {
            for output_channel in 0..3 {
                let source_channel = order[output_channel];
                let value = f32::from(pixel[source_channel]) / 255.0;
                channels[output_channel]
                    .push((value - self.mean[output_channel]) / self.std[output_channel]);
            }
        }

        match self.input_layout {
            InputLayout::Nchw => channels.into_iter().flatten().collect(),
            InputLayout::Nhwc => {
                let mut values = Vec::with_capacity(pixel_count * 3);
                for pixel_index in 0..pixel_count {
                    for channel in &channels {
                        values.push(channel[pixel_index]);
                    }
                }
                values
            }
        }
    }

    pub fn tensor_shape(&self) -> Vec<usize> {
        match self.input_layout {
            InputLayout::Nchw => vec![1, 3, self.input_height as usize, self.input_width as usize],
            InputLayout::Nhwc => vec![1, self.input_height as usize, self.input_width as usize, 3],
        }
    }
}

#[cfg(test)]
mod tests {
    use image::{DynamicImage, Rgb, RgbImage};

    use super::{ChannelOrder, InputLayout, PreprocessingConfig};

    #[test]
    fn creates_normalized_nchw_tensor_with_rgb_channels() {
        let config = PreprocessingConfig {
            input_width: 1,
            input_height: 1,
            resize_shorter_side: None,
            input_layout: InputLayout::Nchw,
            channel_order: ChannelOrder::Rgb,
            mean: [0.0, 0.0, 0.0],
            std: [1.0, 1.0, 1.0],
        };
        let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(1, 1, Rgb([255, 128, 0])));

        assert_eq!(config.tensor(&image), vec![1.0, 128.0 / 255.0, 0.0]);
        assert_eq!(config.tensor_shape(), vec![1, 3, 1, 1]);
    }

    #[test]
    fn creates_nhwc_tensor_in_configured_bgr_order() {
        let config = PreprocessingConfig {
            input_width: 1,
            input_height: 1,
            resize_shorter_side: None,
            input_layout: InputLayout::Nhwc,
            channel_order: ChannelOrder::Bgr,
            mean: [0.0; 3],
            std: [1.0; 3],
        };
        let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(1, 1, Rgb([255, 128, 0])));

        assert_eq!(config.tensor(&image), vec![0.0, 128.0 / 255.0, 1.0]);
        assert_eq!(config.tensor_shape(), vec![1, 1, 1, 3]);
    }

    #[test]
    fn resizes_and_center_crops_when_a_shorter_side_is_configured() {
        let config = PreprocessingConfig {
            input_width: 2,
            input_height: 2,
            resize_shorter_side: Some(4),
            input_layout: InputLayout::Nchw,
            channel_order: ChannelOrder::Rgb,
            mean: [0.0; 3],
            std: [1.0; 3],
        };
        let mut image = RgbImage::from_pixel(4, 4, Rgb([0, 255, 0]));
        for x in 0..4 {
            image.put_pixel(x, 0, Rgb([255, 0, 0]));
            image.put_pixel(x, 3, Rgb([255, 0, 0]));
        }
        for y in 0..4 {
            image.put_pixel(0, y, Rgb([255, 0, 0]));
            image.put_pixel(3, y, Rgb([255, 0, 0]));
        }

        assert_eq!(
            config.tensor(&DynamicImage::ImageRgb8(image)),
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
        );
    }
}

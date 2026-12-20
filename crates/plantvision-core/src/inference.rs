use std::{fs, path::Path};

use image::{ImageReader, Limits};
use ort::{environment::Environment, session::Session, value::Tensor};
use serde::Deserialize;
use thiserror::Error;

use crate::{Prediction, prediction::prediction_from_scores, preprocessing::PreprocessingConfig};

const MAX_IMAGE_WIDTH: u32 = 8192;
const MAX_IMAGE_HEIGHT: u32 = 8192;

#[derive(Debug, Error)]
pub enum InferenceError {
    #[error("Unable to read model artifacts: {0}")]
    Io(#[from] std::io::Error),
    #[error("Invalid model artifact JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("ONNX Runtime error: {0}")]
    Ort(#[from] ort::Error),
    #[error("Image decoding error: {0}")]
    Image(#[from] image::ImageError),
    #[error("Invalid model configuration: {0}")]
    InvalidConfig(String),
    #[error("Invalid model output: {0}")]
    InvalidOutput(String),
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InferenceConfig {
    pub preprocessing: PreprocessingConfig,
    pub scores_are_probabilities: bool,
}

impl InferenceConfig {
    fn validate(&self, labels: &[String]) -> Result<(), InferenceError> {
        self.preprocessing.validate()?;
        if labels.is_empty() {
            return Err(InferenceError::InvalidConfig(
                "At least one class label is required".to_owned(),
            ));
        }
        if labels.iter().any(|label| label.trim().is_empty()) {
            return Err(InferenceError::InvalidConfig(
                "Class labels must not be empty".to_owned(),
            ));
        }
        Ok(())
    }
}

pub struct InferenceEngine {
    _environment: Environment,
    session: Session,
    labels: Vec<String>,
    config: InferenceConfig,
}

impl InferenceEngine {
    pub fn load(
        model_path: impl AsRef<Path>,
        labels_path: impl AsRef<Path>,
        config_path: impl AsRef<Path>,
    ) -> Result<Self, InferenceError> {
        let labels: Vec<String> = serde_json::from_slice(&fs::read(labels_path)?)?;
        let config: InferenceConfig = serde_json::from_slice(&fs::read(config_path)?)?;
        config.validate(&labels)?;
        let environment = ort::init().with_telemetry(false).build()?;
        let session = Session::builder(&environment)?.commit_from_file(model_path)?;

        if session.inputs().len() != 1 {
            return Err(InferenceError::InvalidConfig(format!(
                "The model must have exactly one input; found {}",
                session.inputs().len()
            )));
        }
        if session.outputs().len() != 1 {
            return Err(InferenceError::InvalidConfig(format!(
                "The model must have exactly one output; found {}",
                session.outputs().len()
            )));
        }

        Ok(Self {
            _environment: environment,
            session,
            labels,
            config,
        })
    }

    pub fn predict(&mut self, image_bytes: &[u8]) -> Result<Prediction, InferenceError> {
        let cursor = std::io::Cursor::new(image_bytes);
        let mut reader = ImageReader::new(cursor).with_guessed_format()?;
        let mut limits = Limits::default();
        limits.max_image_width = Some(MAX_IMAGE_WIDTH);
        limits.max_image_height = Some(MAX_IMAGE_HEIGHT);
        limits.max_alloc = Some(MAX_IMAGE_WIDTH as u64 * MAX_IMAGE_HEIGHT as u64 * 4);
        reader.limits(limits);
        let image = reader.decode()?;

        let tensor_data = self.config.preprocessing.tensor(&image);
        let tensor = Tensor::<f32>::from_array((
            self.config.preprocessing.tensor_shape(),
            tensor_data.into_boxed_slice(),
        ))?;
        let outputs = self.session.run(ort::inputs![tensor])?;
        let (_, scores) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|error| InferenceError::InvalidOutput(error.to_string()))?;
        let prediction =
            prediction_from_scores(scores, &self.labels, self.config.scores_are_probabilities)
                .map_err(InferenceError::InvalidOutput)?;
        Ok(prediction)
    }
}

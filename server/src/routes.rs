use std::sync::{Arc, Mutex};

use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Multipart, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use plantvision_core::{InferenceEngine, Prediction};
use serde::Serialize;
use tower_http::services::ServeDir;

use crate::state::AppState;

const MAX_UPLOAD_BYTES: usize = 10 * 1024 * 1024;

pub fn router(frontend: AppState, files: ServeDir) -> Router {
    Router::new()
        .route("/api/health", get(health))
        .route("/api/predict", post(predict))
        .fallback_service(files)
        .layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES))
        .with_state(frontend)
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    model_loaded: bool,
    model_error: Option<String>,
}

async fn health(State(state): State<AppState>) -> Json<HealthResponse> {
    let model_loaded = state.engine.is_some();
    Json(HealthResponse {
        status: if model_loaded { "ok" } else { "degraded" },
        model_loaded,
        model_error: state.unavailable_reason.as_deref().cloned(),
    })
}

async fn predict(
    State(state): State<AppState>,
    mut multipart: Multipart,
) -> Result<Json<Prediction>, ApiError> {
    let engine = state
        .engine
        .ok_or_else(|| ApiError::model_unavailable(state.unavailable_reason.as_deref()))?;
    let mut image_bytes = None;
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|error| ApiError::bad_request(format!("Invalid multipart request: {error}")))?
    {
        if field.name() != Some("image") {
            continue;
        }
        if image_bytes.is_some() {
            return Err(ApiError::bad_request(
                "Only one image field is allowed".to_owned(),
            ));
        }
        let bytes = field.bytes().await.map_err(|error| {
            ApiError::bad_request(format!("Unable to read image upload: {error}"))
        })?;
        if bytes.is_empty() {
            return Err(ApiError::bad_request("The image file is empty".to_owned()));
        }
        if bytes.len() > MAX_UPLOAD_BYTES {
            return Err(ApiError::payload_too_large());
        }
        image_bytes = Some(bytes.to_vec());
    }

    let image_bytes = image_bytes
        .ok_or_else(|| ApiError::bad_request("Multipart field 'image' is required".to_owned()))?;
    let prediction = run_prediction(engine, image_bytes).await?;
    Ok(Json(prediction))
}

async fn run_prediction(
    engine: Arc<Mutex<InferenceEngine>>,
    image_bytes: Vec<u8>,
) -> Result<Prediction, ApiError> {
    tokio::task::spawn_blocking(move || {
        let mut engine = engine
            .lock()
            .map_err(|_| ApiError::internal("Inference engine lock is unavailable"))?;
        engine
            .predict(&image_bytes)
            .map_err(|error| ApiError::bad_request(format!("Unable to process image: {error}")))
    })
    .await
    .map_err(|error| ApiError::internal(format!("Prediction task failed: {error}")))?
}

#[derive(Debug)]
struct ApiError {
    status: StatusCode,
    message: String,
}

impl ApiError {
    fn bad_request(message: String) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message,
        }
    }

    fn payload_too_large() -> Self {
        Self {
            status: StatusCode::PAYLOAD_TOO_LARGE,
            message: format!("Image upload exceeds the {MAX_UPLOAD_BYTES}-byte limit"),
        }
    }

    fn model_unavailable(reason: Option<&String>) -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            message: reason.map_or_else(
                || "Prediction model is unavailable".to_owned(),
                |reason| format!("Prediction model is unavailable: {reason}"),
            ),
        }
    }

    fn internal(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: message.into(),
        }
    }
}

#[derive(Serialize)]
struct ErrorResponse {
    error: String,
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = Json(ErrorResponse {
            error: self.message,
        });
        (self.status, body).into_response()
    }
}

#[cfg(test)]
mod tests {
    use axum::{
        body::{Body, to_bytes},
        http::{Request, StatusCode},
    };
    use tower::ServiceExt;
    use tower_http::services::ServeDir;

    use super::router;
    use crate::state::AppState;

    fn app() -> axum::Router {
        router(
            AppState::unavailable("model artifacts are not configured".to_owned()),
            ServeDir::new("../frontend"),
        )
    }

    #[tokio::test]
    async fn health_reports_missing_model() {
        let response = app()
            .oneshot(
                Request::builder()
                    .uri("/api/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["model_loaded"], false);
        assert_eq!(json["status"], "degraded");
    }

    #[tokio::test]
    async fn prediction_reports_model_unavailable() {
        let response = app()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/predict")
                    .header("content-type", "multipart/form-data; boundary=empty")
                    .body(Body::from(
                        "--empty\r\nContent-Disposition: form-data; name=\"image\"; filename=\"leaf.png\"\r\nContent-Type: image/png\r\n\r\nnot-an-image\r\n--empty--\r\n",
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(
            json["error"]
                .as_str()
                .unwrap()
                .contains("model artifacts are not configured")
        );
    }
}

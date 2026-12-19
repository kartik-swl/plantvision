mod routes;
mod state;

use std::{net::SocketAddr, path::PathBuf};

use plantvision_core::InferenceEngine;
use state::AppState;
use tokio::net::TcpListener;
use tower_http::services::ServeDir;
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .ok_or("server crate must be inside the workspace root")?
        .to_path_buf();
    let model_path = artifact_path(
        "PLANTVISION_MODEL",
        &workspace_root.join("models/plantvision.onnx"),
    );
    let labels_path = artifact_path(
        "PLANTVISION_LABELS",
        &workspace_root.join("models/labels.json"),
    );
    let config_path = artifact_path(
        "PLANTVISION_CONFIG",
        &workspace_root.join("models/model_config.json"),
    );
    let frontend_path = artifact_path("PLANTVISION_FRONTEND", &workspace_root.join("frontend"));

    let state = match InferenceEngine::load(&model_path, &labels_path, &config_path) {
        Ok(engine) => {
            tracing::info!("ONNX model loaded successfully");
            AppState::ready(engine)
        }
        Err(error) => {
            tracing::error!(%error, "ONNX model is unavailable; prediction requests will return 503");
            AppState::unavailable(error.to_string())
        }
    };

    let app = routes::router(
        state,
        ServeDir::new(frontend_path).append_index_html_on_directories(true),
    );
    let address: SocketAddr = std::env::var("PLANTVISION_ADDR")
        .unwrap_or_else(|_| "127.0.0.1:3000".to_owned())
        .parse()?;
    let listener = TcpListener::bind(address).await?;
    tracing::info!(address = %listener.local_addr()?, "Plant Vision server listening");
    axum::serve(listener, app).await?;
    Ok(())
}

fn artifact_path(variable: &str, default: &std::path::Path) -> PathBuf {
    std::env::var_os(variable)
        .map(PathBuf::from)
        .unwrap_or_else(|| default.to_path_buf())
}

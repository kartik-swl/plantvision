use std::sync::{Arc, Mutex};

use plantvision_core::InferenceEngine;

#[derive(Clone)]
pub struct AppState {
    pub(crate) engine: Option<Arc<Mutex<InferenceEngine>>>,
    pub(crate) unavailable_reason: Option<Arc<String>>,
}

impl AppState {
    pub fn ready(engine: InferenceEngine) -> Self {
        Self {
            engine: Some(Arc::new(Mutex::new(engine))),
            unavailable_reason: None,
        }
    }

    pub fn unavailable(reason: String) -> Self {
        Self {
            engine: None,
            unavailable_reason: Some(Arc::new(reason)),
        }
    }
}

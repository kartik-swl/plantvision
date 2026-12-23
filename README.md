# Plant Vision

Plant Vision is a local web app for predicting plant-leaf disease classes from an image. The Axum server serves the browser UI and runs inference with the ONNX Runtime. Model training and dataset preparation are separate from this inference-first app.

## Model files

The repository includes a trained ONNX model at `models/plantvision.onnx`, its ordered class list in `models/labels.json`, and matching inference settings in `models/model_config.json`.

`models/labels.json` must be a JSON array of class names in the same order as the model output, for example:

```json
["Apple___healthy", "Apple___rust", "Apple___scab"]
```

Use `models/model_config.example.json` as a format reference, not as a guaranteed match for your model. The required configuration fields are:

- `preprocessing.input_width` and `input_height`: dimensions expected by the ONNX model.
- `preprocessing.resize_shorter_side`: optional shorter-side resize size before a centered crop to the configured input dimensions. Leave it `null` to resize directly.
- `preprocessing.input_layout`: `nchw` or `nhwc`, with batch size one.
- `preprocessing.channel_order`: `rgb` or `bgr`.
- `preprocessing.mean` and `std`: three per-channel normalization values applied after scaling pixels to `[0, 1]`.
- `scores_are_probabilities`: `true` when the model emits probabilities; otherwise logits are converted with softmax.

Images are resized with triangle filtering. If `resize_shorter_side` is set, the image is center-cropped to the configured input aspect ratio before resizing and taking the centered input-size crop. The model must accept a single float32 image tensor and emit a single float32 output containing one score per configured label. Match these settings to the training pipeline; incorrect preprocessing can produce plausible-looking but inaccurate results.

## Rust server setup

Install the Rust stable toolchain (Rust 1.85 or newer, including Cargo) and a native C/C++ toolchain with the C++ standard-library development files. For example:

```sh
# Fedora
sudo dnf install gcc gcc-c++ libstdc++-devel

# Debian/Ubuntu
sudo apt install build-essential
```

The direct Rust crate dependencies are `axum`, `image`, `ort`, `serde`, `serde_json`, `thiserror`, `tokio`, `tower-http`, `tracing`, and `tracing-subscriber`. `tower` is used by the server tests. Cargo downloads these crates automatically when you build or test; the first build also downloads the ONNX Runtime binaries required by `ort`.

## Run locally

From the project root:

```sh
cargo run -p plantvision-server
```

Open <http://127.0.0.1:3000>. Set `RUST_LOG=debug` to enable more detailed server logs.

The server remains available for the UI when model artifacts are missing or invalid; `/api/health` reports a degraded state and `/api/predict` returns an explicit `503` until valid artifacts are installed.

Optional environment variables:

| Variable | Default | Description |
| --- | --- | --- |
| `PLANTVISION_ADDR` | `127.0.0.1:3000` | Address to bind |
| `PLANTVISION_MODEL` | `models/plantvision.onnx` | ONNX model path |
| `PLANTVISION_LABELS` | `models/labels.json` | Ordered JSON label list |
| `PLANTVISION_CONFIG` | `models/model_config.json` | Preprocessing/output configuration |
| `PLANTVISION_FRONTEND` | `frontend/` | Static frontend directory |

The prediction endpoint accepts a multipart `image` field. Supported formats are JPEG, PNG, and WebP; uploads are limited to 10 MiB.

## Model training setup

Training requires Python packages listed in `requirements.txt`: PyTorch, Torchvision, Pillow, ONNX, and ONNX Runtime. The requirements file also configures the PyTorch XPU package index. From the project root, create and install into a virtual environment:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Export evaluation reports

The evaluation exporter reads `outputs/mld24_test_metrics.json`, which is generated when training and test evaluation finish. From the project root, run:

```sh
python training/train_mango.py
python training/export_evaluation.py
```

If the metrics JSON already exists at another path, pass it with `--metrics`.

## Test

```sh
cargo test --workspace
```

Tests for inference preprocessing and HTTP behavior can run without a trained model. A real prediction check requires the model, labels, and configuration described above.

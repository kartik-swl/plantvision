const form = document.querySelector("#prediction-form");
const imageInput = document.querySelector("#image-input");
const dropZone = document.querySelector("#drop-zone");
const previewWrap = document.querySelector("#preview-wrap");
const imagePreview = document.querySelector("#image-preview");
const fileName = document.querySelector("#file-name");
const removeButton = document.querySelector("#remove-image");
const submitButton = document.querySelector("#submit-button");
const message = document.querySelector("#message");
const result = document.querySelector("#result");
const diseaseName = document.querySelector("#disease-name");
const confidence = document.querySelector("#confidence");
const serverStatus = document.querySelector("#server-status");

const maxBytes = 10 * 1024 * 1024;
const allowedTypes = new Set(["image/jpeg", "image/png", "image/webp"]);
let previewUrl = null;

function showMessage(text, kind = "info") {
  message.textContent = text;
  message.dataset.kind = kind;
  message.hidden = false;
}

function clearMessage() {
  message.textContent = "";
  message.hidden = true;
  delete message.dataset.kind;
}

function resetResult() {
  result.hidden = true;
  diseaseName.textContent = "";
  confidence.textContent = "";
}

function releasePreview() {
  if (previewUrl) {
    URL.revokeObjectURL(previewUrl);
    previewUrl = null;
  }
}

function selectImage(file) {
  clearMessage();
  resetResult();
  document.querySelector(".analysis-card").classList.toggle("has-preview", Boolean(file));

  if (!file) {
    releasePreview();
    previewWrap.hidden = true;
    submitButton.disabled = true;
    return;
  }
  if (!allowedTypes.has(file.type)) {
    imageInput.value = "";
    releasePreview();
    previewWrap.hidden = true;
    submitButton.disabled = true;
    showMessage("Choose a JPG, PNG, or WebP image.", "error");
    return;
  }
  if (file.size > maxBytes) {
    imageInput.value = "";
    releasePreview();
    previewWrap.hidden = true;
    submitButton.disabled = true;
    showMessage("That image is larger than 10 MB. Choose a smaller file.", "error");
    return;
  }

  releasePreview();
  previewUrl = URL.createObjectURL(file);
  imagePreview.src = previewUrl;
  fileName.textContent = file.name;
  previewWrap.hidden = false;
  submitButton.disabled = false;
}

imageInput.addEventListener("change", () => selectImage(imageInput.files[0]));

removeButton.addEventListener("click", () => {
  imageInput.value = "";
  selectImage(null);
});

for (const eventName of ["dragenter", "dragover"]) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.add("is-dragging");
  });
}

for (const eventName of ["dragleave", "drop"]) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.remove("is-dragging");
  });
}

dropZone.addEventListener("drop", (event) => {
  const [file] = event.dataTransfer.files;
  if (!file) return;
  const transfer = new DataTransfer();
  transfer.items.add(file);
  imageInput.files = transfer.files;
  selectImage(file);
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = imageInput.files[0];
  if (!file) return;

  clearMessage();
  resetResult();
  submitButton.disabled = true;
  submitButton.classList.add("is-loading");
  submitButton.querySelector(".button-label").textContent = "Analyzing…";

  try {
    const body = new FormData();
    body.append("image", file);
    const response = await fetch("/api/predict", { method: "POST", body });
    const payload = await response.json().catch(() => null);
    if (!response.ok) {
      throw new Error(payload?.error || "The image could not be analyzed.");
    }

    diseaseName.textContent = payload.disease;
    confidence.textContent = `${(payload.confidence * 100).toFixed(1)}% confidence`;
    result.hidden = false;
  } catch (error) {
    showMessage(error.message || "Unable to reach the prediction server.", "error");
  } finally {
    submitButton.disabled = !imageInput.files.length;
    submitButton.classList.remove("is-loading");
    submitButton.querySelector(".button-label").textContent = "Analyze leaf";
  }
});

async function checkServer() {
  try {
    const response = await fetch("/api/health");
    const health = await response.json();
    serverStatus.textContent = health.model_loaded ? "Model ready" : "Model not configured";
    serverStatus.dataset.ready = health.model_loaded ? "true" : "false";
    if (!health.model_loaded) {
      showMessage(
        "The app is running, but a valid ONNX model, labels, and model_config.json are needed before predictions can be made.",
        "warning",
      );
    }
  } catch {
    serverStatus.textContent = "Server unavailable";
    serverStatus.dataset.ready = "false";
  }
}

window.addEventListener("beforeunload", releasePreview);
checkServer();
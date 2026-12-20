(() => {
  "use strict";

  const MAX_UPLOAD_BYTES = 5 * 1024 * 1024;
  const ALLOWED_TYPES = new Set(["image/jpeg", "image/jpg", "image/png", "image/webp"]);
  const LOW_CONFIDENCE = 0.6;
  const predictEndpoint = document.querySelector(".workspace")?.dataset.predictEndpoint || "/predict";

  const elements = {
    modelStatus: document.getElementById("model-status"),
    statusText: document.getElementById("status-text"),
    dropZone: document.getElementById("drop-zone"),
    fileInput: document.getElementById("file-input"),
    dropEmpty: document.getElementById("drop-empty"),
    previewWrap: document.getElementById("preview-wrap"),
    preview: document.getElementById("preview"),
    bbox: document.getElementById("bbox"),
    bboxLabel: document.getElementById("bbox-label"),
    fileName: document.getElementById("file-name"),
    fileSize: document.getElementById("file-size"),
    clearButton: document.getElementById("clear-button"),
    predictButton: document.getElementById("predict-button"),
    buttonLabel: document.querySelector(".button-label"),
    fieldError: document.getElementById("field-error"),
    resultStatus: document.getElementById("result-status"),
    resultEmpty: document.getElementById("result-empty"),
    resultContent: document.getElementById("result-content"),
    resultError: document.getElementById("result-error"),
    predictionLabel: document.getElementById("prediction-label"),
    confidenceValue: document.getElementById("confidence-value"),
    confidenceFill: document.getElementById("confidence-fill"),
    probabilityList: document.getElementById("probability-list"),
    reviewCallout: document.getElementById("review-callout"),
    modelName: document.getElementById("model-name"),
    focusNote: document.getElementById("focus-note"),
  };

  let selectedFile = null;
  let previewUrl = null;
  let isBusy = false;
  let modelReady = null;
  let modelName = "Model";

  function clamp(value, min = 0, max = 1) {
    return Math.max(min, Math.min(max, value));
  }

  function formatBytes(bytes) {
    if (!bytes) {
      return "0 B";
    }
    const units = ["B", "KB", "MB"];
    const index = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
    const value = bytes / 1024 ** index;
    return `${value.toFixed(index === 0 ? 0 : 1)} ${units[index]}`;
  }

  function formatPercent(value, digits = 0) {
    return `${(value * 100).toFixed(digits)}%`;
  }

  function formatModelName(name) {
    if (name === "resnet18") {
      return "ResNet-18";
    }
    if (name === "smallcnn") {
      return "SmallCNN";
    }
    return name;
  }

  function setModelStatus(state, text) {
    elements.modelStatus.dataset.state = state;
    elements.statusText.textContent = text;
  }

  function showFieldError(message) {
    elements.fieldError.textContent = message;
    elements.fieldError.hidden = false;
  }

  function clearFieldError() {
    elements.fieldError.textContent = "";
    elements.fieldError.hidden = true;
  }

  function syncButtons() {
    elements.predictButton.disabled = !selectedFile || isBusy || modelReady === false;
    elements.clearButton.disabled = !selectedFile || isBusy;
    elements.predictButton.classList.toggle("is-loading", isBusy);
    elements.predictButton.setAttribute("aria-busy", String(isBusy));
    elements.buttonLabel.textContent = isBusy ? "Classifying…" : "Classify";
  }

  function resetResult() {
    elements.resultEmpty.hidden = false;
    elements.resultContent.hidden = true;
    elements.resultError.hidden = true;
    elements.resultError.textContent = "";
    elements.resultStatus.textContent = "Waiting";
    elements.probabilityList.replaceChildren();
    elements.reviewCallout.hidden = true;
    elements.bbox.hidden = true;
    elements.bbox.classList.remove("is-mismatch");
    elements.bboxLabel.textContent = "focus";
    elements.focusNote.textContent = "Box: —";
    elements.confidenceFill.style.width = "0%";
    elements.confidenceValue.textContent = "—";
    elements.predictionLabel.textContent = "—";
    elements.modelName.textContent = `Model: ${modelName}`;
  }

  function clearSelection() {
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
      previewUrl = null;
    }
    selectedFile = null;
    elements.fileInput.value = "";
    elements.preview.removeAttribute("src");
    elements.previewWrap.hidden = true;
    elements.dropEmpty.hidden = false;
    elements.fileName.textContent = "";
    elements.fileSize.textContent = "";
    clearFieldError();
    resetResult();
    syncButtons();
  }

  function validateFile(file) {
    if (!file) {
      return "Choose a photo first.";
    }
    if (!ALLOWED_TYPES.has(file.type)) {
      return "Use JPEG, PNG or WebP.";
    }
    if (file.size === 0) {
      return "That file is empty.";
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      return "Max file size is 5 MB.";
    }
    return null;
  }

  function selectFile(file) {
    if (isBusy) {
      return;
    }
    const error = validateFile(file);
    if (error) {
      clearSelection();
      showFieldError(error);
      return;
    }
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }
    selectedFile = file;
    previewUrl = URL.createObjectURL(file);
    elements.preview.src = previewUrl;
    elements.preview.alt = `Selected photo: ${file.name}`;
    elements.previewWrap.hidden = false;
    elements.dropEmpty.hidden = true;
    elements.fileName.textContent = file.name;
    elements.fileSize.textContent = formatBytes(file.size);
    clearFieldError();
    resetResult();
    elements.resultStatus.textContent = "Ready";
    syncButtons();
  }

  function renderBoundingBox(
    bbox,
    detectedLabel = null,
    predictedLabel = null,
    detectionConfidence = null,
  ) {
    if (!bbox) {
      elements.bbox.hidden = true;
      return;
    }
    const x1 = clamp(Number(bbox.x1));
    const y1 = clamp(Number(bbox.y1));
    const x2 = clamp(Number(bbox.x2));
    const y2 = clamp(Number(bbox.y2));
    if (!(x2 > x1 && y2 > y1)) {
      elements.bbox.hidden = true;
      return;
    }
    elements.bbox.style.left = `${x1 * 100}%`;
    elements.bbox.style.top = `${y1 * 100}%`;
    elements.bbox.style.width = `${(x2 - x1) * 100}%`;
    elements.bbox.style.height = `${(y2 - y1) * 100}%`;
    const baseLabel = detectedLabel || "ResNet-18 focus";
    elements.bboxLabel.textContent =
      detectedLabel && detectionConfidence !== null
        ? `${baseLabel} · ${formatPercent(clamp(Number(detectionConfidence)))}`
        : baseLabel;
    elements.bbox.classList.toggle(
      "is-mismatch",
      Boolean(detectedLabel && predictedLabel && detectedLabel !== predictedLabel),
    );
    elements.bbox.hidden = false;
  }

  function renderResult(data) {
    const confidence = clamp(Number(data.confidence) || 0);
    elements.predictionLabel.textContent = data.label || "Unknown";
    elements.confidenceValue.textContent = formatPercent(confidence);
    elements.confidenceFill.style.width = `${confidence * 100}%`;

    const entries = Object.entries(data.probabilities || {}).sort((left, right) => right[1] - left[1]);
    elements.probabilityList.replaceChildren();
    entries.forEach(([name, rawValue], index) => {
      const value = clamp(Number(rawValue) || 0);
      const row = document.createElement("div");
      row.className = `probability-row ${index === 0 ? "is-top" : "is-other"}`;

      const header = document.createElement("div");
      header.className = "probability-header";

      const label = document.createElement("span");
      label.className = "probability-name";
      label.textContent = name;

      const amount = document.createElement("span");
      amount.className = "probability-value";
      amount.textContent = formatPercent(value, 1);

      header.append(label, amount);

      const track = document.createElement("div");
      track.className = "probability-track";

      const fill = document.createElement("div");
      fill.className = "probability-fill";
      fill.style.width = `${value * 100}%`;

      track.append(fill);
      row.append(header, track);
      elements.probabilityList.append(row);
    });

    const detectedLabel = data.detected_label || null;
    const detectionConfidence =
      data.detection_confidence != null ? clamp(Number(data.detection_confidence)) : null;
    const isMismatch = Boolean(detectedLabel && data.label && detectedLabel !== data.label);
    if (isMismatch) {
      elements.reviewCallout.textContent = `Check this photo — detector saw ${detectedLabel}, classifier predicted ${data.label}.`;
      elements.reviewCallout.hidden = false;
    } else if (confidence < LOW_CONFIDENCE) {
      elements.reviewCallout.textContent = "Low confidence — check this photo.";
      elements.reviewCallout.hidden = false;
    } else {
      elements.reviewCallout.hidden = true;
    }
    elements.modelName.textContent = `Model: ${modelName}`;
    renderBoundingBox(data.bbox, detectedLabel, data.label, detectionConfidence);
    if (detectedLabel) {
      const scoreText =
        detectionConfidence !== null ? ` (${formatPercent(detectionConfidence)})` : "";
      elements.focusNote.textContent = `Box: ${detectedLabel} detector${scoreText}`;
    } else {
      elements.focusNote.textContent = "Box: ResNet-18 focus (Grad-CAM)";
    }
    elements.resultStatus.textContent = "Done";
    elements.resultEmpty.hidden = true;
    elements.resultContent.hidden = false;
    elements.resultError.hidden = true;
    elements.resultError.textContent = "";
  }

  async function predict() {
    if (!selectedFile || isBusy) {
      return;
    }
    isBusy = true;
    clearFieldError();
    syncButtons();
    elements.resultStatus.textContent = "Working…";
    elements.resultError.hidden = true;
    elements.resultError.textContent = "";
    elements.resultContent.hidden = true;
    elements.resultEmpty.hidden = false;
    elements.bbox.hidden = true;

    const body = new FormData();
    body.append("file", selectedFile);

    try {
      const response = await fetch(predictEndpoint, { method: "POST", body });
      let data = null;
      try {
        data = await response.json();
      } catch {
        data = null;
      }
      if (!response.ok) {
        throw new Error(data?.detail || `Request failed (${response.status}).`);
      }
      renderResult(data || {});
    } catch (error) {
      elements.resultEmpty.hidden = true;
      elements.resultContent.hidden = true;
      elements.resultError.hidden = false;
      elements.resultError.textContent = error instanceof Error ? error.message : "Prediction failed.";
      elements.resultStatus.textContent = "Failed";
    } finally {
      isBusy = false;
      syncButtons();
    }
  }

  async function loadModelInfo() {
    try {
      const [healthResponse, infoResponse] = await Promise.all([fetch("/health"), fetch("/model-info")]);
      const health = await healthResponse.json();
      if (!healthResponse.ok || !health.model_loaded) {
        modelReady = false;
        setModelStatus("degraded", "Not loaded");
        syncButtons();
        return;
      }
      modelReady = true;
      if (infoResponse.ok) {
        const info = await infoResponse.json();
        modelName = info.model_name ? formatModelName(info.model_name) : "Model";
        elements.modelName.textContent = `Model: ${modelName}`;
        setModelStatus("ready", `${modelName} ready`);
      } else {
        setModelStatus("ready", "Model ready");
      }
    } catch {
      modelReady = null;
      setModelStatus("degraded", "Offline");
    }
    syncButtons();
  }

  elements.fileInput.addEventListener("change", () => {
    const file = elements.fileInput.files?.[0];
    if (file) {
      selectFile(file);
    }
  });

  elements.dropZone.addEventListener("click", (event) => {
    if (event.target === elements.fileInput) {
      return;
    }
    if (!isBusy) {
      elements.fileInput.click();
    }
  });

  elements.dropZone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      if (!isBusy) {
        elements.fileInput.click();
      }
    }
  });

  ["dragenter", "dragover"].forEach((eventName) => {
    elements.dropZone.addEventListener(eventName, (event) => {
      event.preventDefault();
      if (!isBusy) {
        elements.dropZone.classList.add("is-dragging");
      }
    });
  });

  elements.dropZone.addEventListener("dragleave", (event) => {
    if (!elements.dropZone.contains(event.relatedTarget)) {
      elements.dropZone.classList.remove("is-dragging");
    }
  });

  elements.dropZone.addEventListener("drop", (event) => {
    event.preventDefault();
    elements.dropZone.classList.remove("is-dragging");
    const file = event.dataTransfer?.files?.[0];
    if (file) {
      selectFile(file);
    }
  });

  window.addEventListener("dragover", (event) => event.preventDefault());
  window.addEventListener("drop", (event) => event.preventDefault());

  elements.clearButton.addEventListener("click", clearSelection);
  elements.predictButton.addEventListener("click", predict);

  resetResult();
  syncButtons();
  loadModelInfo();
})();
